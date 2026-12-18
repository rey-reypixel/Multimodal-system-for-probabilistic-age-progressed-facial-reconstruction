"""Core (non-neural) logic of the multimodal age-progression pipeline.

Maps to the patent (Form 2, claims 1-12):
  null_detect / null_detect_context -> null detection, zero-tensor masking (300; claims 4, 11)
  biological_elapsed                -> temporal & medical warping            (310a; claim 5)
  encode_context                    -> demographic/medical/temporal encoding (15, 14, 16 -> 420)
  heritability_weights              -> heritability-aware weighting          (430; claim 8)
  build_conditioning                -> attention-guided multimodal fusion    (420; claims 1, 7)
  sample_scenarios                  -> probabilistic output module           (310c, 450; claims 10, 12)

Feature extraction (410, claim 6) and generation (440, claim 9) need a GPU and
live in Phase 2-3. This module is pure numpy so it is unit-testable anywhere.

Two lessons from `prior trials/` are baked in:
  * The face channel of IP-Adapter-FaceID only understands 512-d ArcFace
    vectors, so non-face context is NOT stuffed into the face embedding. It is
    fused into a separate context vector, and its attention weight sets how
    strongly identity binds (ip_adapter_scale) vs how much room age/context gets.
    This is what makes the age gap actually matter (prior Problem 11).
  * A demographic dropdown must never silently override the photos (prior
    Problem 10). Demographics default to "unknown" and a contradiction check
    flags disagreements with photo-based predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

EMB_DIM = 512  # ArcFace embedding size (IP-Adapter-FaceID face channel)

# ---------------------------------------------------------------------------
# 300: null detection & zero-tensor masking
# ---------------------------------------------------------------------------

FACE_SLOTS = ("child", "mother", "father", "mother_childhood", "father_childhood")


@dataclass
class Modality:
    """An embedding plus a presence flag. Missing -> zero tensor, present=False."""

    name: str
    emb: np.ndarray
    present: bool
    reason: str = "ok"  # "ok" | "not provided" | "invalid (empty/NaN)"


def null_detect(name: str, emb: Optional[np.ndarray], dim: int = EMB_DIM) -> Modality:
    if emb is None:
        return Modality(name, np.zeros(dim, dtype=np.float32), False, "not provided")
    emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    if emb.shape[0] != dim:
        raise ValueError(f"{name}: expected {dim}-d embedding, got {emb.shape[0]}")
    if not np.isfinite(emb).all() or not emb.any():
        return Modality(name, np.zeros(dim, dtype=np.float32), False, "invalid (empty/NaN)")
    return Modality(name, emb, True)


def null_detect_faces(embs: dict, dim: int = EMB_DIM) -> dict:
    """Run null detection over every face slot; unknown keys are rejected."""
    unknown = set(embs) - set(FACE_SLOTS)
    if unknown:
        raise ValueError(f"unknown face slots: {sorted(unknown)}")
    return {s: null_detect(s, embs.get(s), dim) for s in FACE_SLOTS}


# ---------------------------------------------------------------------------
# 310a: temporal & medical warping
# ---------------------------------------------------------------------------

# ILLUSTRATIVE heuristics only -- not clinical values. >1 = faster apparent
# development, <1 = slower. Must be replaced by literature-grounded values
# (see prior trials/research.txt, Entry 1.3A) before any real use.
MEDICAL_MODIFIERS = {
    "none": 1.00,
    "growth hormone deficiency": 0.85,
    "chronic malnutrition": 0.88,
    "precocious puberty": 1.15,
    "down syndrome": 0.95,
    "hypothyroidism": 0.92,
    "cleft lip/palate (repaired)": 1.00,
}
MODIFIER_MIN, MODIFIER_MAX = 0.5, 1.5


def medical_modifier(conditions: Sequence[str], table: Optional[dict] = None) -> float:
    table = MEDICAL_MODIFIERS if table is None else table
    m = 1.0
    for c in conditions or []:
        m *= table.get(c.strip().lower(), 1.0)
    return float(np.clip(m, MODIFIER_MIN, MODIFIER_MAX))


def unknown_conditions(conditions: Sequence[str], table: Optional[dict] = None) -> list:
    table = MEDICAL_MODIFIERS if table is None else table
    return [c for c in (conditions or []) if c.strip().lower() not in table]


def biological_elapsed(chrono_years: float, conditions: Sequence[str] = (),
                       table: Optional[dict] = None) -> float:
    """Biologically adjusted time = chronological interval x medical modifier."""
    if chrono_years < 0:
        raise ValueError("elapsed time must be >= 0")
    return float(chrono_years) * medical_modifier(conditions, table)


def target_age(current_age: float, chrono_years: float, conditions: Sequence[str] = (),
               table: Optional[dict] = None) -> float:
    return float(current_age) + biological_elapsed(chrono_years, conditions, table)


# ---------------------------------------------------------------------------
# 15 / 14 / 16: context (demographic + medical + temporal) encoding
# ---------------------------------------------------------------------------

# Placeholder vocabularies. "unknown" is the default on purpose: the photos
# carry ethnicity better than a dropdown does (prior Problem 10).
ETHNICITIES = ("unknown", "white", "black", "east asian", "south asian",
               "southeast asian", "middle eastern", "latino/hispanic", "other")
GENDERS = ("unknown", "female", "male")
# Bug X: stated by the family, never measured from the photo.
SKIN_TONES = ("unknown", "fair", "light", "light brown", "medium brown", "dark brown", "deep brown")
MAX_AGE = 100.0

# Bug AH (18 Dec): FG-NET has old black-and-white scans, and SDXL copies that
# look into the outputs. Measured on all 1002 FG-NET photos: 187 have a face
# saturation of exactly 0, the palest colour photo is 0.07, nothing between.
# UTKFace (400 sampled): 6 grey, colour ones from 0.13 up.
GREY_PHOTO_SATURATION = 0.03


def face_saturation(image, bbox=None) -> float:
    """Mean HSV saturation of the face, 0 (grey) to 1: the middle of the face
    box (no hair, backdrop or clothes, so a warm background can't hide a grey
    face), or the middle of the image without a box. PIL image or RGB array."""
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image,
                     dtype=np.float32)
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = (bbox[:4] if bbox is not None else (0, 0, w, h))
    bw, bh = x2 - x1, y2 - y1
    if bbox is None:
        xa, xb, ya, yb = x1 + 0.25 * bw, x1 + 0.75 * bw, y1 + 0.25 * bh, y1 + 0.75 * bh
    else:
        xa, xb, ya, yb = x1 + 0.2 * bw, x1 + 0.8 * bw, y1 + 0.15 * bh, y1 + 0.85 * bh
    patch = rgb[max(0, int(ya)):min(h, int(yb)), max(0, int(xa)):min(w, int(xb))].reshape(-1, 3)
    if len(patch) == 0:
        patch = rgb.reshape(-1, 3)
    mx, mn = patch.max(axis=1), patch.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return float(sat.mean())


def is_greyscale_photo(image, bbox=None) -> bool:
    """A black-and-white (or near) photo: its face has almost no colour."""
    return face_saturation(image, bbox) < GREY_PHOTO_SATURATION


@dataclass
class Context:
    current_age: float
    elapsed_years: float
    conditions: tuple = ()
    ethnicity: str = "unknown"
    gender: str = "unknown"
    ethnicity_source: str = "stated"     # or "inferred from parents" (resolve_ethnicity)
    # Stated by the family, never measured from the photo (bug X: one
    # ethnicity word can't hold a light-skinned Black or mixed child).
    # Prompt only for now; not part of the context vector.
    skin_tone: str = "unknown"
    # Bug AH: the child's photo is black and white (an old scan), measured by
    # face_saturation, not stated. Prompt only: asks SDXL for full colour.
    grey_input: bool = False


def resolve_ethnicity(stated: str, parent_guesses: Sequence[str] = ()) -> tuple:
    """(ethnicity, source) for the prompt.

    Phase 3 run 1: with nothing stated, SD drew East Asian kids as white
    adults (bug N). So when the user states nothing, fall back to the
    PARENTS' photo-based guesses, but only if there are at least two, every
    one is a confident guess (not "unknown"/"other") and they all agree.
    Never the child's photo: the guard isn't trusted under 18. Mixed or
    unsure parents -> stay "unknown" rather than guess."""
    st = (stated or "unknown").strip().lower()
    if st in ETHNICITIES[1:]:
        return st, "stated"
    g = [(x or "unknown").strip().lower() for x in parent_guesses]
    if len(g) >= 2 and len(set(g)) == 1 and g[0] in ETHNICITIES[1:-1]:
        return g[0], "inferred from parents"
    return "unknown", "unknown"


def _one_hot(value: str, vocab: Sequence[str]) -> np.ndarray:
    v = np.zeros(len(vocab), dtype=np.float32)
    key = (value or "unknown").strip().lower()
    v[vocab.index(key) if key in vocab else vocab.index("unknown")] = 1.0
    return v


def null_detect_context(ctx: Context) -> dict:
    """Presence flags for non-image modalities. Temporal info is mandatory:
    without a current age and an elapsed time there is nothing to progress."""
    if ctx.current_age is None or ctx.elapsed_years is None:
        raise ValueError("current_age and elapsed_years are required")
    if ctx.current_age < 0 or ctx.current_age > MAX_AGE:
        raise ValueError("current_age out of range")
    if ctx.elapsed_years < 0:
        raise ValueError("elapsed time must be >= 0")
    conds = [c for c in (ctx.conditions or ()) if c and c.strip().lower() != "none"]
    return {
        "temporal": True,
        "medical": bool(conds),
        "ethnicity": (ctx.ethnicity or "unknown").strip().lower() in ETHNICITIES[1:],
        "gender": (ctx.gender or "unknown").strip().lower() in GENDERS[1:],
    }


def encode_context(ctx: Context, modifier: Optional[float] = None) -> tuple[np.ndarray, dict]:
    """Fixed-length context vector + presence mask.

    Layout: [current_age/100, bio_elapsed/100, target_age/100, modifier,
             medical_present, ethnicity one-hot (9), gender one-hot (3),
             ethnicity_present, gender_present]  -> 19 dims
    """
    present = null_detect_context(ctx)
    mod = medical_modifier(ctx.conditions) if modifier is None else float(modifier)
    bio = float(ctx.elapsed_years) * mod
    vec = np.concatenate([
        np.array([ctx.current_age / MAX_AGE, bio / MAX_AGE,
                  (ctx.current_age + bio) / MAX_AGE, mod,
                  float(present["medical"])], dtype=np.float32),
        _one_hot(ctx.ethnicity, ETHNICITIES),
        _one_hot(ctx.gender, GENDERS),
        np.array([float(present["ethnicity"]), float(present["gender"])], dtype=np.float32),
    ])
    return vec, present


CONTEXT_DIM = 5 + len(ETHNICITIES) + len(GENDERS) + 2


def check_demographic_consistency(stated: Context, predicted: Optional[dict]) -> list:
    """Guard for prior Problem 10: warn when the stated demographics disagree
    with what a model predicted from the child photo. `predicted` is e.g.
    {"ethnicity": "white", "gender": "female"} (Phase 2 fills it in)."""
    warnings = []
    if not predicted:
        return warnings
    for key in ("ethnicity", "gender"):
        s = (getattr(stated, key) or "unknown").strip().lower()
        p = (predicted.get(key) or "unknown").strip().lower()
        # "other" is a catch-all, never a basis for a contradiction
        if s not in ("unknown", "other") and p not in ("unknown", "other") and s != p:
            warnings.append(f"stated {key} '{s}' disagrees with photo-based prediction '{p}'")
    return warnings


# ---------------------------------------------------------------------------
# 430: heritability-aware weighting
# ---------------------------------------------------------------------------


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def _parent_similarity(child: Modality, adult: Modality, young: Modality) -> Optional[float]:
    """Best resemblance between the child and any available photo of a parent.
    None if the parent has no usable photo at all."""
    sims = [_cos(child.emb, m.emb) if child.present else 0.0
            for m in (adult, young) if m.present]
    return max(sims) if sims else None


def heritability_weights(faces: dict, temperature: float = 0.1) -> dict:
    """Weight each parent by how strongly they resemble the child (proxy for
    dominant traits), using adult AND childhood photos. Absent parents get 0;
    the rest renormalise to 1. Both 0 if no parent photo exists."""
    sims = {
        "mother": _parent_similarity(faces["child"], faces["mother"], faces["mother_childhood"]),
        "father": _parent_similarity(faces["child"], faces["father"], faces["father_childhood"]),
    }
    out = {"mother": 0.0, "father": 0.0}
    avail = {k: v for k, v in sims.items() if v is not None}
    if not avail:
        return out
    z = np.array(list(avail.values())) / max(temperature, 1e-6)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    for k, w in zip(avail, p):
        out[k] = float(w)
    return out


def _mix(a: Modality, b: Modality, wa: float, wb: float) -> Optional[np.ndarray]:
    """Weighted mix of two parent slots; an absent slot's weight moves to the
    other one so no zero-vector dilutes the result."""
    wa, wb = (wa if a.present else 0.0), (wb if b.present else 0.0)
    s = wa + wb
    if s == 0:
        return None
    return (wa * a.emb + wb * b.emb) / s


# ---------------------------------------------------------------------------
# 420: attention-guided multimodal fusion
# ---------------------------------------------------------------------------

# IP-Adapter scale range; prior trials found 0.6 a good default for FaceID.
IP_SCALE_MIN, IP_SCALE_MAX = 0.35, 0.8


@dataclass
class Calibration:
    """Numbers MEASURED in the Phase 2 Colab run (2026-12-09), replacing the
    guessed constants the first version of the attention used.

    stranger_mean / kin_mean: TSKinFace, best ArcFace similarity between a
      child and a random family's parent vs their own parent.
    same_person_curve: FG-NET, mean same-person similarity by years apart
      (bucket midpoints for 0-4, 5-9 and 10+ years).
    Re-measured by the notebook; load with Calibration.from_summary().
    Tuned on these datasets: fine for the MVP, not universal truth.
    """
    stranger_mean: float = 0.051
    kin_mean: float = 0.169
    same_person_curve: tuple = ((2.0, 0.603), (7.0, 0.502), (12.0, 0.377))
    curve_floor: float = 0.15

    def resemblance(self, cos: float) -> float:
        """0 = looks like a stranger, 1 = typical family resemblance, capped at 2."""
        span = max(self.kin_mean - self.stranger_mean, 1e-6)
        return float(np.clip((cos - self.stranger_mean) / span, 0.0, 2.0))

    def expected_self_similarity(self, gap: float) -> float:
        """How much a person still looks like themselves after `gap` years:
        interpolated on the FG-NET curve, extrapolated linearly past its end."""
        xs = [x for x, _ in self.same_person_curve]
        ys = [y for _, y in self.same_person_curve]
        if gap <= xs[-1]:
            return float(np.interp(gap, xs, ys))
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(max(self.curve_floor, ys[-1] + slope * (gap - xs[-1])))

    def child_trust(self, gap: float) -> float:
        """1 for short gaps, falling as the child stops looking like the photo."""
        return self.expected_self_similarity(gap) / self.same_person_curve[0][1]

    @classmethod
    def from_summary(cls, summary: dict) -> "Calibration":
        """Build from the notebook's phase2_summary.json (needs the kinship means)."""
        t, f = summary["tskinface"], summary["fgnet"]["same_person_by_gap"]
        mids = {"0-4 yrs": 2.0, "5-9 yrs": 7.0, "10+ yrs": 12.0}
        curve = tuple(sorted((mids[k], float(v)) for k, v in f.items() if k in mids))
        return cls(float(t["stranger_mean"]), float(t["kin_mean"]), curve)


DEFAULT_CALIBRATION = Calibration()

# Attention logit weights (how much each kind of evidence can pull).
W_CHILD, W_PARENTS, W_CONTEXT = 2.0, 1.0, 1.0 / 8.0


@dataclass
class Conditioning:
    face_embedding: np.ndarray      # 512-d, goes to the IP-Adapter face channel
    context_vector: np.ndarray      # CONTEXT_DIM, goes to the prompt builder
    attention: dict                 # over child / parents / parents_childhood / context
    heritability: dict              # {"mother": w, "father": w}
    ip_adapter_scale: float         # identity strength derived from attention
    target_age: float
    presence: dict                  # every modality's presence flag + reason
    warnings: list = field(default_factory=list)


def _softmax(scores: dict, temperature: float) -> dict:
    names = list(scores)
    z = np.array([scores[n] for n in names]) / max(temperature, 1e-6)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    return {n: float(w) for n, w in zip(names, p)}


def build_conditioning(faces: dict, ctx: Context, weights: Optional[dict] = None,
                       predicted_demographics: Optional[dict] = None,
                       temperature: float = 1.0,
                       modifier: Optional[float] = None,
                       calibration: Optional[Calibration] = None) -> Conditioning:
    """Attention over four modality groups:

      child              identity anchor; trust follows the MEASURED FG-NET
                         curve of how fast people stop looking like themselves
      parents            adult parent mix, scored by resemblance to the child
                         rescaled against MEASURED kin vs stranger similarity
                         (0 = stranger-like, 1 = typical family, 2 = strong)
      parents_childhood  same, plus a bonus when the target age is young
                         (closer to the age in those photos)
      context            age/medical/demographics, grows with the biologically
                         adjusted gap

    Face groups are blended (renormalised among themselves) into one 512-d
    embedding. The context group's share sets the IP-Adapter scale: the more
    the context matters, the looser identity binds, so the age can move.
    Absent modalities are masked out of the softmax entirely.
    `modifier` overrides the medical modifier (used by probabilistic scenarios).
    """
    ctx_vec, ctx_present = encode_context(ctx, modifier)
    mod = medical_modifier(ctx.conditions) if modifier is None else float(modifier)
    bio = float(ctx.elapsed_years) * mod
    tgt = float(ctx.current_age) + bio
    w = weights or heritability_weights(faces)

    child = faces["child"]
    pmix = _mix(faces["mother"], faces["father"], w["mother"], w["father"])
    cmix = _mix(faces["mother_childhood"], faces["father_childhood"], w["mother"], w["father"])
    if not child.present and pmix is None and cmix is None:
        raise ValueError("need at least one usable face: child or a parent photo")

    cal = calibration or DEFAULT_CALIBRATION

    def group_resemblance(*slots):
        # Same quantity the calibration measured: best similarity to any parent.
        sims = [_cos(child.emb, faces[s].emb) for s in slots if faces[s].present]
        return cal.resemblance(max(sims)) if sims else 0.0

    scores, vecs = {}, {}
    if child.present:
        scores["child"] = W_CHILD * cal.child_trust(bio)
        vecs["child"] = child.emb
    if pmix is not None:
        # Without a child photo there's nothing to compare to: assume typical resemblance.
        r = group_resemblance("mother", "father") if child.present else 1.0
        scores["parents"] = W_PARENTS * r
        vecs["parents"] = pmix
    if cmix is not None:
        young_bonus = 0.3 if tgt < 18 else 0.0
        r = group_resemblance("mother_childhood", "father_childhood") if child.present else 1.0
        scores["parents_childhood"] = W_PARENTS * r + young_bonus
        vecs["parents_childhood"] = cmix
    scores["context"] = 0.3 + W_CONTEXT * bio + (0.3 if ctx_present["medical"] else 0.0)

    att = _softmax(scores, temperature)
    face_share = sum(v for k, v in att.items() if k != "context")
    fused = sum(att[k] / face_share * vecs[k] for k in vecs)
    norm = np.linalg.norm(fused)
    fused = (fused / norm if norm > 0 else fused).astype(np.float32)  # ArcFace is L2-normalised

    ip_scale = IP_SCALE_MIN + (IP_SCALE_MAX - IP_SCALE_MIN) * face_share

    warnings = check_demographic_consistency(ctx, predicted_demographics)
    unk = unknown_conditions(ctx.conditions)
    if unk:
        warnings.append(f"no modifier for condition(s) {unk}; treated as 1.0")
    if not child.present:
        warnings.append("no usable child photo: output is driven by parents only")

    presence = {s: {"present": m.present, "reason": m.reason} for s, m in faces.items()}
    presence.update({k: {"present": v, "reason": "ok" if v else "not provided"}
                     for k, v in ctx_present.items()})

    return Conditioning(fused, ctx_vec, att, dict(w), float(ip_scale), tgt, presence, warnings)


# ---------------------------------------------------------------------------
# 310c / 450: probabilistic scenarios
# ---------------------------------------------------------------------------


@dataclass
class Scenario:
    index: int
    seed: int
    mother_w: float
    father_w: float
    modifier: float
    bio_elapsed: float
    target_age: float
    img_strength: float


def sample_scenarios(n: int, base_weights: dict, current_age: float, chrono_years: float,
                     conditions: Sequence[str] = (), seed: int = 0,
                     weight_jitter: float = 0.15, modifier_jitter: float = 0.08,
                     base_strength: float = 0.6, strength_jitter: float = 0.05) -> list:
    """Scenario 0 is the nominal one; others vary parental weights, medical
    modifier and img2img strength around it. Absent parents stay at 0."""
    rng = np.random.default_rng(seed)
    base_mod = medical_modifier(conditions)
    out = []
    for i in range(n):
        wm, wf = base_weights["mother"], base_weights["father"]
        mod, st = base_mod, base_strength
        if i > 0:
            if wm + wf > 0:
                jm = max(wm + rng.normal(0, weight_jitter), 0.0) if wm > 0 else 0.0
                jf = max(wf + rng.normal(0, weight_jitter), 0.0) if wf > 0 else 0.0
                s = jm + jf
                wm, wf = (jm / s, jf / s) if s > 0 else (wm, wf)
            mod = float(np.clip(base_mod + rng.normal(0, modifier_jitter),
                                MODIFIER_MIN, MODIFIER_MAX))
            st = float(np.clip(base_strength + rng.normal(0, strength_jitter), 0.3, 0.9))
        bio = float(chrono_years) * mod
        out.append(Scenario(i, int(rng.integers(0, 2**31 - 1)), wm, wf, mod, bio,
                            float(current_age) + bio, st))
    return out


def scenario_conditionings(faces: dict, ctx: Context, scenarios: Sequence[Scenario],
                           predicted_demographics: Optional[dict] = None,
                           calibration: Optional[Calibration] = None) -> list:
    """One Conditioning per scenario, re-running fusion with that scenario's
    parental weights and modifier so each output really differs."""
    return [build_conditioning(faces, ctx, {"mother": sc.mother_w, "father": sc.father_w},
                               predicted_demographics, modifier=sc.modifier,
                               calibration=calibration)
            for sc in scenarios]
