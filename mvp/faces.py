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


def upscale_and_pad(img: np.ndarray, min_side: int = 320, pad_frac: float = 0.3) -> np.ndarray:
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


@dataclass
class FaceResult:
    emb: Optional[np.ndarray]          # L2-normalised 512-d ArcFace, or None
    path_used: str                     # "direct" | "upscaled" | "precropped" | "none"
    gender: Optional[str] = None       # from insightface genderage
    age: Optional[float] = None
    det_score: Optional[float] = None
    warnings: list = field(default_factory=list)


class FaceEncoder:
    """ArcFace (buffalo_l) with a three-step fallback:
      1. detect on the image as-is                  -> "direct"
      2. upscale + pad, detect again                -> "upscaled"
      3. treat the whole image as an aligned crop   -> "precropped" (degraded,
         no landmark alignment, no age/gender; can be switched off)
    """

    def __init__(self, providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
                 det_size=(640, 640), model_name="buffalo_l"):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name=model_name, providers=list(providers),
                                allowed_modules=["detection", "recognition", "genderage"])
        self.app.prepare(ctx_id=0, det_size=det_size)
        self.rec = self.app.models["recognition"]

    @staticmethod
    def _best(faces):
        def area(f):
            x1, y1, x2, y2 = f.bbox
            return (x2 - x1) * (y2 - y1) * float(f.det_score)
        return max(faces, key=area) if faces else None

    def _from_face(self, face, path_used, warnings) -> FaceResult:
        gender = None
        if getattr(face, "gender", None) is not None:
            gender = "male" if int(face.gender) == 1 else "female"
        age = float(face.age) if getattr(face, "age", None) is not None else None
        return FaceResult(_l2(face.normed_embedding), path_used, gender, age,
                          float(face.det_score), warnings)

    def embed(self, path_or_img, allow_precropped_fallback: bool = True) -> FaceResult:
        import cv2

        img = load_bgr(path_or_img)
        warnings = []
        faces = self.app.get(img)
        if len(faces) > 1:
            warnings.append(f"{len(faces)} faces found; using the largest")
        best = self._best(faces)
        if best is not None:
            return self._from_face(best, "direct", warnings)

        faces = self.app.get(upscale_and_pad(img))
        best = self._best(faces)
        if best is not None:
            return self._from_face(best, "upscaled", warnings)

        if allow_precropped_fallback:
            crop = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
            feat = self.rec.get_feat(crop)
            warnings.append("no face detected; embedded whole image as a pre-aligned crop (degraded)")
            return FaceResult(_l2(feat), "precropped", warnings=warnings)

        return FaceResult(None, "none", warnings=["no face detected"])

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

    todo = [p for p in paths if key(p) not in cache]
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
        out[r.path_used] = out.get(r.path_used, 0) + 1
    return out


def to_core_faces(results: dict) -> dict:
    """{slot: FaceResult} -> {slot: embedding or None} for core.null_detect_faces."""
    return {slot: r.emb for slot, r in results.items()}


# ---------------------------------------------------------------------------
# Photo-based demographics (feeds core.check_demographic_consistency)
# ---------------------------------------------------------------------------


def train_ethnicity_classifier(embs: np.ndarray, labels: list, seed: int = 0):
    """Logistic regression on ArcFace embeddings, trained on UTKFace labels.
    Returns (classifier, held-out accuracy, per-class report string).

    Used ONLY to raise a warning when it disagrees with what a user typed. It
    never sets the prompt and never overrides the photos."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(embs, labels, test_size=0.2,
                                              random_state=seed, stratify=labels)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    return clf, float(accuracy_score(y_te, pred)), classification_report(y_te, pred, zero_division=0)


def predict_demographics(result: FaceResult, eth_clf=None, min_confidence: float = 0.6) -> dict:
    """{"ethnicity": ..., "gender": ...}, with "unknown" whenever the model is
    unsure or the face came from the degraded fallback path."""
    out = {"ethnicity": "unknown", "gender": "unknown"}
    if result.emb is None or result.path_used == "precropped":
        return out
    if result.gender:
        out["gender"] = result.gender
    if eth_clf is not None:
        p = eth_clf.predict_proba(result.emb.reshape(1, -1))[0]
        i = int(np.argmax(p))
        if p[i] >= min_confidence:
            out["ethnicity"] = str(eth_clf.classes_[i])
    return out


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
