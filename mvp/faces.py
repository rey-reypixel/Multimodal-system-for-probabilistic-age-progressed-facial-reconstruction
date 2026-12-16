"""Phase 2: feature extraction (patent module 410, claim 6) and the
photo-based demographic guess used by core.check_demographic_consistency.

* Face embeddings come from ArcFace (insightface buffalo_l, a ResNet-50 CNN),
  which is what claim 6 asks for and what IP-Adapter-FaceID consumes in Phase 3.
* Child and parent photos are encoded independently through the same CNN in
  one batched pass per photo set ("parallel pipelines", claim 6).
* Dataset parsers for FG-NET, TSKinFace and UTKFace live here too.

Heavy imports (cv2, insightface, sklearn) are lazy so the parsers and image
helpers can be unit-tested on a laptop without a GPU.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

EMB_DIM = 512

# ---------------------------------------------------------------------------
# Dataset parsers
# ---------------------------------------------------------------------------

FGNET_RE = re.compile(r"^(\d{3})A(\d{2})([a-z]?)\.jpg$", re.IGNORECASE)
TSK_RE = re.compile(r"^(FMD|FMS|FMSD)-(\d+)-([FMSD])\.jpg$", re.IGNORECASE)
UTK_RE = re.compile(r"^(\d{1,3})_([01])_([0-4])_\d+.*\.jpg$", re.IGNORECASE)

# UTKFace race codes -> core.ETHNICITIES vocabulary. UTKFace's "Asian" is
# mostly East Asian and "Indian" is South Asian.
UTK_RACE = {0: "white", 1: "black", 2: "east asian", 3: "south asian", 4: "other"}
UTK_GENDER = {0: "male", 1: "female"}


def _walk(root: str):
    for dirpath, _, files in os.walk(root):
        if "__MACOSX" in dirpath:
            continue
        for f in files:
            if not f.startswith("."):
                yield dirpath, f


def fgnet_index(root: str) -> dict:
    """{person_id: [(age, path), ...] sorted by age}. File 078A11.JPG means
    person 78 at age 11 (optional trailing letter = another photo at that age)."""
    out: dict = {}
    for d, f in _walk(root):
        m = FGNET_RE.match(f)
        if m:
            out.setdefault(int(m.group(1)), []).append((int(m.group(2)), os.path.join(d, f)))
    for v in out.values():
        v.sort()
    return out


def tskinface_families(root: str) -> list:
    """Father/mother/child triplets from TSKinFace_cropped. FMSD families have
    two children, so they yield two triplets (son and daughter)."""
    people: dict = {}
    for d, f in _walk(root):
        m = TSK_RE.match(f)
        if m:
            key = (m.group(1).upper(), int(m.group(2)))
            people.setdefault(key, {})[m.group(3).upper()] = os.path.join(d, f)
    fams = []
    for (grp, n), roles in sorted(people.items()):
        if "F" not in roles or "M" not in roles:
            continue
        for child_role in ("S", "D"):
            if child_role in roles:
                fams.append({
                    "family_id": f"{grp}-{n}-{child_role}",
                    "child": roles[child_role],
                    "mother": roles["M"],
                    "father": roles["F"],
                    "child_gender": "male" if child_role == "S" else "female",
                })
    return fams


def utkface_index(root: str) -> list:
    """[(path, age, gender, ethnicity)] parsed from [age]_[gender]_[race]_[date].jpg.
    Malformed names (missing a field) are skipped."""
    out = []
    for d, f in _walk(root):
        m = UTK_RE.match(f)
        if m:
            out.append((os.path.join(d, f), int(m.group(1)),
                        UTK_GENDER[int(m.group(2))], UTK_RACE[int(m.group(3))]))
    return sorted(out)


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


UPSCALE_MIN_SIDE = 320


def _upscale_factor(img: np.ndarray, min_side: int = UPSCALE_MIN_SIDE) -> float:
    """How much upscale_and_pad enlarges `img` (so face boxes map back)."""
    h, w = img.shape[:2]
    return max(1.0, min_side / min(h, w))


def upscale_and_pad(img: np.ndarray, min_side: int = UPSCALE_MIN_SIDE, pad_frac: float = 0.3) -> np.ndarray:
    """Tight, tiny crops (TSKinFace is 64x64) defeat the face detector: it needs
    resolution AND some context around the face. Upscale so the short side is
    >= min_side, then pad each side by pad_frac with replicated border.
    (Fix carried over from prior trials, Problem 8.)"""
    import cv2

    h, w = img.shape[:2]
    s = max(1.0, min_side / min(h, w))
    if s > 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    py, px = round(h * pad_frac), round(w * pad_frac)
    return cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)


def load_bgr(path_or_img) -> np.ndarray:
    import cv2

    if isinstance(path_or_img, np.ndarray):
        img = path_or_img
    else:
        img = cv2.imread(str(path_or_img), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"could not read image: {path_or_img}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ---------------------------------------------------------------------------
# 410: face encoder
# ---------------------------------------------------------------------------


# Detection retry ladder. Each step: (name, pad_frac or None for as-is, detector window).
# Tight crops (TSKinFace 64x64, UTKFace 200x200) need resolution AND context
# around the face; one padding amount wasn't enough for UTKFace (52% failed in
# the first Phase 2 run), so we escalate. Bump LADDER_VERSION whenever the
# ladder changes: cached failures from an older ladder get retried.
LADDER = (
    ("direct", None, 640),
    ("pad30", 0.3, 640),
    ("pad60", 0.6, 640),
    ("pad100", 1.0, 640),
    ("small320", 0.3, 320),
)
LADDER_VERSION = 2
# Old caches (ladder v1) called the pad-30% step "upscaled".
PATH_ALIASES = {"upscaled": "pad30"}
FIRST_LADDER_STEPS = ("direct", "pad30")  # what ladder v1 could find


@dataclass
class FaceResult:
    emb: Optional[np.ndarray]          # L2-normalised 512-d ArcFace, or None
    path_used: str                     # a LADDER step name | "precropped" | "none"
    gender: Optional[str] = None       # from insightface genderage
    age: Optional[float] = None
    det_score: Optional[float] = None
    warnings: list = field(default_factory=list)
    ladder_version: int = LADDER_VERSION
    bbox: Optional[tuple] = None       # (x1, y1, x2, y2) in the ORIGINAL image's pixels
    n_faces: Optional[int] = None      # faces the detector saw (the largest is used)
    face_px: Optional[float] = None    # short side of the used face box, in the input's own pixels


def unpad_bbox(bbox, orig_shape, pad_frac: Optional[float], min_side: int = 320) -> tuple:
    """Map a box found on upscale_and_pad(img) back to img's own pixels."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    h, w = orig_shape[:2]
    if pad_frac is not None:
        s = max(1.0, min_side / min(h, w))
        sh, sw = round(h * s), round(w * s)
        py, px = round(sh * pad_frac), round(sw * pad_frac)
        x1, x2 = (x1 - px) / s, (x2 - px) / s
        y1, y2 = (y1 - py) / s, (y2 - py) / s
    return (max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2))


def path_of(r: FaceResult) -> str:
    return PATH_ALIASES.get(r.path_used, r.path_used)


def _best(faces):
    def score(f):
        x1, y1, x2, y2 = f.bbox
        return (x2 - x1) * (y2 - y1) * float(f.det_score)
    return max(faces, key=score) if faces else None


def run_ladder(img: np.ndarray, detect, rec_feat, allow_precropped_fallback: bool = True,
               ladder=LADDER) -> FaceResult:
    """Walk the retry ladder. `detect(img, window)` returns insightface-like
    faces (bbox, det_score, normed_embedding, gender, age); `rec_feat(img112)`
    embeds a raw 112x112 crop. Split out from FaceEncoder so it's testable
    without a GPU."""
    import cv2

    for name, pad, window in ladder:
        candidate = img if pad is None else upscale_and_pad(img, pad_frac=pad)
        faces = detect(candidate, window)
        best = _best(faces)
        if best is not None:
            x1, y1, x2, y2 = (float(v) for v in best.bbox[:4])
            face_px = min(x2 - x1, y2 - y1) / (1.0 if pad is None else _upscale_factor(img))
            warnings = [f"{len(faces)} faces found; using the largest"] if len(faces) > 1 else []
            gender = None
            if getattr(best, "gender", None) is not None:
                gender = "male" if int(best.gender) == 1 else "female"
            age = float(best.age) if getattr(best, "age", None) is not None else None
            bbox = None
            if getattr(best, "bbox", None) is not None:
                bbox = unpad_bbox(best.bbox, img.shape, pad)
            return FaceResult(_l2(best.normed_embedding), name, gender, age,
                              float(best.det_score), warnings, bbox=bbox, n_faces=len(faces),
                              face_px=round(face_px, 1))

    if allow_precropped_fallback:
        crop = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
        return FaceResult(_l2(rec_feat(crop)), "precropped",
                          warnings=["no face detected; embedded whole image as a pre-aligned crop (degraded)"])
    return FaceResult(None, "none", warnings=["no face detected"])


class FaceEncoder:
    """ArcFace (buffalo_l) behind the retry ladder above, with a last-resort
    "precropped" path (degraded: no landmark alignment, no age/gender; can be
    switched off, e.g. for app uploads)."""

    def __init__(self, providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
                 det_size=(640, 640), model_name="buffalo_l"):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name=model_name, providers=list(providers),
                                allowed_modules=["detection", "recognition", "genderage"])
        self.app.prepare(ctx_id=0, det_size=det_size)
        self.rec = self.app.models["recognition"]

    def _detect(self, img, window: int):
        """Same as FaceAnalysis.get, but with a per-call detector window."""
        from insightface.app.common import Face

        bboxes, kpss = self.app.det_model.detect(img, input_size=(window, window),
                                                 max_num=0, metric="default")
        out = []
        for i in range(bboxes.shape[0]):
            face = Face(bbox=bboxes[i, 0:4], kps=None if kpss is None else kpss[i],
                        det_score=bboxes[i, 4])
            for task, model in self.app.models.items():
                if task != "detection":
                    model.get(img, face)
            out.append(face)
        return out

    def embed(self, path_or_img, allow_precropped_fallback: bool = True) -> FaceResult:
        return run_ladder(load_bgr(path_or_img), self._detect, self.rec.get_feat,
                          allow_precropped_fallback)

    def aligned_face(self, path_or_img, size: int = 224):
        """The largest face, aligned with insightface's 5-point landmarks and
        cropped to size x size, as an RGB PIL image (None if no face). This is
        the crop SDXL FaceID-PlusV2 looks at for face structure. Walks the
        same padding ladder as embed()."""
        from insightface.utils import face_align
        from PIL import Image

        img = load_bgr(path_or_img)
        for _, pad, window in LADDER:
            candidate = img if pad is None else upscale_and_pad(img, pad_frac=pad)
            best = _best(self._detect(candidate, window))
            if best is not None and getattr(best, "kps", None) is not None:
                crop = face_align.norm_crop(candidate, landmark=best.kps, image_size=size)
                return Image.fromarray(crop[:, :, ::-1].copy())
        return None

    def embed_set(self, photos: dict, allow_precropped_fallback: bool = True) -> dict:
        """Encode a set of photos {slot: path_or_img_or_None} -> {slot: FaceResult}.
        Missing slots come back as FaceResult(None, "none") so core.null_detect
        turns them into zero tensors."""
        out = {}
        for slot, src in photos.items():
            if src is None:
                out[slot] = FaceResult(None, "none", warnings=["not provided"])
            else:
                out[slot] = self.embed(src, allow_precropped_fallback)
        return out


def embed_many(encoder, paths, cache_path: Optional[str] = None, root: Optional[str] = None,
               allow_precropped_fallback: bool = True, save_every: int = 200,
               progress: bool = True) -> dict:
    """Embed many files with an on-disk cache (pickle), so a Colab disconnect
    doesn't mean re-encoding thousands of images. Cache keys are paths relative
    to `root` so the cache survives a different extraction folder.
    Returns {path: FaceResult}."""
    import pickle

    def key(p):
        return os.path.relpath(p, root) if root else p

    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as fh:
            cache = pickle.load(fh)

    def save():
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            tmp = cache_path + ".tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(cache, fh)
            os.replace(tmp, cache_path)

    def stale(r):
        # failures from an older ladder deserve another go with the new steps
        # Read the instance dict, not getattr: results pickled before the field
        # existed would otherwise silently pick up the class default (= current
        # version) and never be retried.
        return (r.path_used in ("none", "precropped")
                and r.__dict__.get("ladder_version", 1) < LADDER_VERSION)

    todo = [p for p in paths if key(p) not in cache or stale(cache[key(p)])]
    it = todo
    if progress and todo:
        try:
            from tqdm.auto import tqdm
            it = tqdm(todo, desc="embedding")
        except ImportError:
            pass
    for i, p in enumerate(it, 1):
        try:
            cache[key(p)] = encoder.embed(p, allow_precropped_fallback)
        except FileNotFoundError as e:
            cache[key(p)] = FaceResult(None, "none", warnings=[str(e)])
        if i % save_every == 0:
            save()
    if todo:
        save()
    return {p: cache[key(p)] for p in paths}


def path_stats(results) -> dict:
    """How many faces went through each detection path."""
    out: dict = {}
    for r in (results.values() if isinstance(results, dict) else results):
        k = path_of(r)
        out[k] = out.get(k, 0) + 1
    return out


def to_core_faces(results: dict) -> dict:
    """{slot: FaceResult} -> {slot: embedding or None} for core.null_detect_faces."""
    return {slot: r.emb for slot, r in results.items()}


# ---------------------------------------------------------------------------
# Photo-based demographics (feeds core.check_demographic_consistency)
# ---------------------------------------------------------------------------


# A warning must rarely be wrong when it fires. These set the bar.
MAX_WARNING_ERROR = 0.05          # confident guesses may be wrong at most 5% of the time
MIN_CONFIDENT_N = 20              # fewer confident guesses than this = not enough evidence
AGE_BANDS = ((0, 6), (6, 12), (12, 18), (18, 200))
# UTKFace "Others" is a grab-bag (Hispanic, Middle Eastern, ...): not predictable,
# so it is never trained on, never predicted, and never triggers a warning.
UNPREDICTABLE = ("other",)


def age_band(age: Optional[float]) -> Optional[tuple]:
    if age is None:
        return None
    for lo, hi in AGE_BANDS:
        if lo <= age < hi:
            return (lo, hi)
    return None


def confidence_table(probs: np.ndarray, classes, y_true, thresholds=None) -> list:
    """For each cut-off: what share of faces get a guess (coverage) and how
    often those guesses are wrong (error). That error is what a warning's
    trustworthiness depends on, not overall accuracy."""
    thresholds = thresholds if thresholds is not None else [round(t, 2) for t in np.arange(0.3, 0.96, 0.05)]
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = np.asarray(classes)[probs.argmax(axis=1)]
    rows = []
    for t in thresholds:
        m = conf >= t
        n = int(m.sum())
        err = float((pred[m] != y_true[m]).mean()) if n else None
        rows.append({"threshold": float(t), "coverage": float(m.mean()) if len(m) else 0.0,
                     "n": n, "error": err})
    return rows


def choose_threshold(table: list, max_error: float = MAX_WARNING_ERROR,
                     min_n: int = MIN_CONFIDENT_N) -> Optional[float]:
    """Lowest cut-off (= most coverage) whose confident guesses meet the error
    bar with enough evidence. None = no cut-off is trustworthy -> warning off."""
    ok = [r for r in table if r["n"] >= min_n and r["error"] is not None and r["error"] <= max_error]
    return min(r["threshold"] for r in ok) if ok else None


def choose_min_age(band_rows: dict, max_error: float = MAX_WARNING_ERROR,
                   min_n: int = MIN_CONFIDENT_N) -> Optional[float]:
    """Youngest age from which EVERY older band is trustworthy. A band with no
    confident guesses is fine (the warning just stays quiet there); a band with
    a few guesses but not enough to judge counts as not trustworthy.
    band_rows: {(lo, hi): {"n": int, "error": float|None}}. None = never warn."""
    bands = sorted(band_rows)
    for i, (lo, _) in enumerate(bands):
        good = True
        for b in bands[i:]:
            r = band_rows[b]
            if r["n"] == 0:
                continue
            if r["n"] < min_n or r["error"] is None or r["error"] > max_error:
                good = False
                break
        if good:
            return float(lo)
    return None


def band_errors(pred, y_true, ages, mask=None) -> dict:
    """{band: {"n", "error"}} over the (optionally masked) predictions."""
    pred, y_true, ages = np.asarray(pred), np.asarray(y_true), np.asarray(ages, dtype=float)
    mask = np.ones(len(pred), bool) if mask is None else np.asarray(mask)
    out = {}
    for lo, hi in AGE_BANDS:
        m = mask & (ages >= lo) & (ages < hi)
        n = int(m.sum())
        out[(lo, hi)] = {"n": n, "error": float((pred[m] != y_true[m]).mean()) if n else None}
    return out


@dataclass
class DemographicGuard:
    """Everything the 'stated vs photo' warning needs, decided from data."""
    eth_clf: object = None
    eth_threshold: Optional[float] = None     # None -> never warn on ethnicity
    eth_min_age: Optional[float] = None       # None -> never warn on ethnicity
    gender_min_age: Optional[float] = None    # None -> never warn on gender
    report: dict = field(default_factory=dict)


def fit_demographic_guard(X: np.ndarray, eth: list, ages: list, pred_gender: list,
                          true_gender: list, seed: int = 0,
                          max_error: float = MAX_WARNING_ERROR) -> DemographicGuard:
    """Train the ethnicity guesser on UTKFace (balanced, no 'other'), pick the
    confidence cut-off and minimum ages from held-out error, and decide from
    which age the insightface gender guess is trustworthy. Used to trigger a
    warning, and (from Phase 3 run 2) to infer ethnicity from BOTH parents when
    the user states none (core.resolve_ethnicity). Never from the child's
    photo, never overriding what the user stated."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split

    eth, ages = np.asarray(eth), np.asarray(ages, dtype=float)
    keep = ~np.isin(eth, UNPREDICTABLE)
    Xk, ek, ak = X[keep], eth[keep], ages[keep]
    X_tr, X_te, y_tr, y_te, a_tr, a_te = train_test_split(
        Xk, ek, ak, test_size=0.2, random_state=seed, stratify=ek)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    pred = clf.classes_[probs.argmax(axis=1)]

    table = confidence_table(probs, clf.classes_, y_te)
    thr = choose_threshold(table, max_error)
    if thr is not None:
        eb = band_errors(pred, y_te, a_te, mask=probs.max(axis=1) >= thr)
        eth_min_age = choose_min_age(eb, max_error)
    else:
        eb, eth_min_age = {}, None

    pg, tg, ag = np.asarray(pred_gender, dtype=object), np.asarray(true_gender), np.asarray(ages, dtype=float)
    has = np.array([g is not None for g in pg])
    gb = band_errors(pg, tg, ag, mask=has)
    gender_min_age = choose_min_age(gb, max_error)

    report = {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "classes": [str(c) for c in clf.classes_],
        "overall_accuracy": float((pred == y_te).mean()),
        "per_class": classification_report(y_te, pred, zero_division=0, output_dict=True),
        "confidence_table": table, "eth_threshold": thr,
        "eth_band_errors": {f"{lo}-{hi}": v for (lo, hi), v in eb.items()},
        "eth_min_age": eth_min_age,
        "gender_band_errors": {f"{lo}-{hi}": v for (lo, hi), v in gb.items()},
        "gender_min_age": gender_min_age, "max_error": max_error,
    }
    return DemographicGuard(clf, thr, eth_min_age, gender_min_age, report)


def predict_demographics(result: FaceResult, guard: Optional[DemographicGuard] = None,
                         age: Optional[float] = None) -> dict:
    """{"ethnicity": ..., "gender": ...}, "unknown" unless the guard trusts
    itself for this face. `age` should be the user-stated age; the model's own
    age guess is only a fallback (it's unreliable on small crops)."""
    out = {"ethnicity": "unknown", "gender": "unknown"}
    if guard is None or result.emb is None or result.path_used == "precropped":
        return out
    a = age if age is not None else result.age
    if a is None:
        return out
    if result.gender and guard.gender_min_age is not None and a >= guard.gender_min_age:
        out["gender"] = result.gender
    if (guard.eth_clf is not None and guard.eth_threshold is not None
            and guard.eth_min_age is not None and a >= guard.eth_min_age):
        p = guard.eth_clf.predict_proba(result.emb.reshape(1, -1))[0]
        i = int(np.argmax(p))
        label = str(guard.eth_clf.classes_[i])
        if p[i] >= guard.eth_threshold and label not in UNPREDICTABLE:
            out["ethnicity"] = label
    return out


def detection_by_group(results: dict, index: list) -> list:
    """Per UTKFace group (age band, gender, ethnicity): how many faces the old
    ladder found, how many the new steps rescued, and how many still fail.
    index: utkface_index() rows (path, age, gender, ethnicity)."""
    groups: dict = {}
    for path, age, gender, eth in index:
        r = results.get(path)
        if r is None:
            continue
        p = path_of(r)
        for gkey in (("age", "%d-%d" % age_band(age)), ("gender", gender), ("ethnicity", eth)):
            g = groups.setdefault(gkey, {"n": 0, "old_ladder": 0, "rescued": 0, "failed": 0})
            g["n"] += 1
            if p in FIRST_LADDER_STEPS:
                g["old_ladder"] += 1
            elif p in ("none", "precropped"):
                g["failed"] += 1
            else:
                g["rescued"] += 1
    rows = []
    for (kind, val), g in sorted(groups.items()):
        rows.append({"group": kind, "value": val, "n": g["n"],
                     "failed_before_%": round(100 * (g["n"] - g["old_ladder"]) / g["n"], 1),
                     "failed_after_%": round(100 * g["failed"] / g["n"], 1)})
    return rows


# ---------------------------------------------------------------------------
# Phase 2 acceptance check helpers
# ---------------------------------------------------------------------------


def same_vs_different(embs_by_person: dict, rng_seed: int = 0, n_pairs: int = 2000) -> dict:
    """Cosine similarity of same-person-different-age pairs vs different-person
    pairs. If ArcFace is working, same-person pairs score clearly higher."""
    rng = np.random.default_rng(rng_seed)
    people = [p for p, v in embs_by_person.items() if len(v) >= 2]
    if len(people) < 2:
        raise ValueError("need at least two people with two or more photos")
    same, diff = [], []
    for _ in range(n_pairs):
        p = people[rng.integers(len(people))]
        i, j = rng.choice(len(embs_by_person[p]), 2, replace=False)
        same.append(float(embs_by_person[p][i] @ embs_by_person[p][j]))
        p1, p2 = rng.choice(people, 2, replace=False)
        a = embs_by_person[p1][rng.integers(len(embs_by_person[p1]))]
        b = embs_by_person[p2][rng.integers(len(embs_by_person[p2]))]
        diff.append(float(a @ b))
    same, diff = np.array(same), np.array(diff)
    # AUC = probability a random same-pair beats a random different-pair
    auc = float((same[:, None] > diff[None, :]).mean())
    return {"same_mean": float(same.mean()), "diff_mean": float(diff.mean()), "auc": auc}
