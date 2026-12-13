"""Phase 5: the seam between the demo app and the heavy models.

The app (app.py) never talks to faces.py or generate.py directly. It talks to
a Backend, which does exactly three things:

    encode(photos, current_age)            photos in -> one FaceInfo per slot
    generate(cond, ctx, seed)              Conditioning in -> one image + metadata
    score(image, child_emb, parent_embs,   image in -> similarity numbers + verdict
          elapsed_years)

Everything else (attention, scenarios, warnings) is core.py, called by the app.

Two backends:
  * FakeBackend: no GPU, no models, no downloads. Deterministic placeholder
    images with the AI label stamped on, and plausible numbers. Same photo in
    -> same numbers out. Use it to rehearse the demo and in the tests.
  * RealBackend: faces.FaceEncoder (ArcFace) + generate.Generator. Built for
    Colab. It only relies on the calls listed in REAL_BACKEND_CALLS below,
    so when generate.py changes (SDXL, new verdict rules), this is the one
    place to check.

Nothing here keeps uploads around: photos arrive as PIL images in memory and
are only turned into embeddings.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import zlib
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

import numpy as np

import core
import guardrails

try:  # generate.py imports only numpy + core at module level (torch is lazy)
    import generate as _generate
except Exception:  # pragma: no cover - only if generate.py is mid-rewrite and broken
    _generate = None

_FALLBACK_LABEL = ("AI-generated age-progression estimate. "
                   "Not a photograph of a real person at this age.")
AI_LABEL = getattr(_generate, "AI_LABEL", _FALLBACK_LABEL)

PHOTO_SLOTS = core.FACE_SLOTS  # child, mother, father, mother_childhood, father_childhood
PARENT_SLOTS = tuple(s for s in PHOTO_SLOTS if s != "child")

# Exactly what RealBackend needs from the other modules. If any of these
# change shape, RealBackend is the only thing to update.
REAL_BACKEND_CALLS = (
    "faces.FaceEncoder()                              -> encoder (ArcFace, loaded once)",
    "encoder.embed(bgr_ndarray, allow_precropped_fallback=False) -> FaceResult",
    "FaceResult.emb / .warnings / .age / .gender / .path_used (+ .n_faces / .face_px if present)",
    "faces.predict_demographics(result, guard, age=current_age)  (only if a guard is given)",
    "encoder.aligned_face(bgr_ndarray) -> PIL or None (child only, when generator.needs_face_image)",
    "generate.make_generator(model, **generator_kwargs) -> generator (loaded once; 'sdxl' or 'sd15')",
    "generator.needs_face_image (bool, optional attribute; False if missing)",
    "generator.generate(cond, ctx, seed=, steps=, guidance_scale=[, face_image=]) -> Generated",
    "Generated.image (PIL) / .nsfw_flagged / .metadata() -> dict",
    "generate.score_generated(encoder, g, child_emb, parent_embs, calibration, guard=) -> dict",
    "  score keys used: face_found, sim_child, expected_sim, sim_<slot>, est_age, verdict",
    "generate.AI_LABEL",
)


# ---------------------------------------------------------------------------
# What a backend hands back
# ---------------------------------------------------------------------------

@dataclass
class FaceInfo:
    """One photo slot after encoding. emb=None means 'no usable face'."""
    emb: Optional[np.ndarray]
    provided: bool = False
    warnings: list = field(default_factory=list)
    est_age: Optional[float] = None
    est_gender: Optional[str] = None
    n_faces: Optional[int] = None      # faces detected in the photo (None = backend can't tell)
    face_px: Optional[float] = None    # short side of the used face box, in photo pixels


@dataclass
class Encoded:
    faces: dict                                   # {slot: FaceInfo}, every PHOTO_SLOT present
    predicted_demographics: Optional[dict] = None  # for core's "stated vs photo" warning

    def embeddings(self) -> dict:
        """{slot: emb or None}, ready for core.null_detect_faces."""
        return {s: f.emb for s, f in self.faces.items()}


@dataclass
class Output:
    image: object          # PIL.Image, the raw generated face (no label yet)
    metadata: dict         # anything worth saving next to it
    nsfw_flagged: bool = False


@runtime_checkable
class Backend(Protocol):
    name: str
    is_placeholder: bool   # True -> the app says loudly that images are fake

    def encode(self, photos: dict, current_age: Optional[float] = None) -> Encoded: ...

    def generate(self, cond: core.Conditioning, ctx: core.Context, seed: int) -> Output: ...

    def score(self, out: Output, child_emb: Optional[np.ndarray], parent_embs: dict,
              elapsed_years: float) -> dict: ...


# ---------------------------------------------------------------------------
# Shared helpers: labelling and saving
# ---------------------------------------------------------------------------

def verdict_for(sim_child: Optional[float], gap: float,
                calibration: Optional[core.Calibration] = None) -> str:
    """Use generate's verdict rule if it has one (it's being reworked), else a
    neutral 'n/a'. Keeps the fake numbers in step with whatever the real rule is."""
    fn = getattr(_generate, "identity_verdict", None)
    if fn is None:
        return "n/a"
    try:
        return fn(sim_child, gap, calibration)
    except TypeError:
        return fn(sim_child, gap)


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def stamp_label(image, label: str = AI_LABEL, title: Optional[str] = None):
    """Return a copy of `image` with a dark strip underneath carrying the AI
    label (and an optional title line), so even a screenshot stays labelled.
    Medical conditions are never printed (raises if the title has one)."""
    from PIL import Image, ImageDraw

    guardrails.assert_no_medical(title or "")

    img = image.convert("RGB")
    w, h = img.size
    fs = max(11, w // 40)
    font = _font(fs)
    draw_probe = ImageDraw.Draw(img)

    def wrap(text):
        words, lines, cur = text.split(), [], ""
        for wd in words:
            t = (cur + " " + wd).strip()
            if draw_probe.textlength(t, font=font) <= w - 2 * fs:
                cur = t
            else:
                lines.append(cur)
                cur = wd
        return lines + ([cur] if cur else [])

    title_lines = wrap(title) if title else []
    lines = title_lines + wrap(label)
    strip_h = int(len(lines) * fs * 1.35 + fs)
    out = Image.new("RGB", (w, h + strip_h), (20, 20, 24))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    y = h + fs // 2
    for i, line in enumerate(lines):
        d.text((fs, y), line, fill=(255, 214, 102) if i < len(title_lines) else (235, 235, 235), font=font)
        y += int(fs * 1.35)
    return out


_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


def save_labelled(image, meta: dict, out_dir: str, stem: str,
                  watermark_tag: Optional[str] = None, allow_drive: bool = False) -> str:
    """PNG with the AI label inside the file (PNG text chunks) plus a JSON
    sidecar. Same idea as generate.save_generated, but takes any image +
    metadata so it doesn't depend on generate.Generated's fields.
    Every PNG also gets the invisible watermark (guardrails.embed_watermark),
    and medical conditions are scrubbed from the metadata."""
    from PIL.PngImagePlugin import PngInfo

    guardrails.refuse_drive(out_dir, allow_drive)
    os.makedirs(out_dir, exist_ok=True)
    stem = _SAFE.sub("_", stem).strip("_") or "output"
    tag = watermark_tag or guardrails.watermark_tag(stem)
    meta = guardrails.scrub_medical(dict(meta, label=AI_LABEL, ai_generated=True,
                                         watermark={"scheme": "dct-qim-v1", "tag": tag}))
    info = PngInfo()
    info.add_text("ai_generated", "true")
    info.add_text("Description", AI_LABEL)
    info.add_text("generation", json.dumps(meta, default=str))
    png = os.path.join(out_dir, stem + ".png")
    guardrails.embed_watermark(image, tag).save(png, pnginfo=info)
    with open(os.path.join(out_dir, stem + ".json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    return png


def _cos(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return (v / n).astype(np.float32) if n else v.astype(np.float32)


# ---------------------------------------------------------------------------
# FakeBackend: no GPU, no models
# ---------------------------------------------------------------------------

class FakeBackend:
    """Rehearsal backend. Embeddings are made up but structured like the real
    thing: a parent's photo resembles the child about as much as real kin do
    (TSKinFace mean 0.169), with the amount varying per photo, so the
    attention and heritability weights move the way they would for real.

    Everything is derived from a hash of the photo's pixels: same photos ->
    same numbers -> same pictures. No randomness between runs."""

    name = "FakeBackend (no GPU: placeholder images)"
    is_placeholder = True

    def __init__(self, calibration: Optional[core.Calibration] = None, size: int = 384):
        self.cal = calibration or core.DEFAULT_CALIBRATION
        self.size = size

    # -- encode ---------------------------------------------------------------
    @staticmethod
    def _digest(image) -> int:
        b = np.asarray(image.convert("RGB").resize((64, 64))).tobytes()
        return int.from_bytes(hashlib.sha256(b).digest()[:8], "little")

    @staticmethod
    def _toward(anchor: np.ndarray, cos: float, rng) -> np.ndarray:
        """A unit vector with cosine ~`cos` to `anchor`."""
        noise = rng.normal(size=anchor.shape[0]).astype(np.float32)
        noise -= (noise @ anchor) * anchor
        noise = _unit(noise)
        return _unit(cos * anchor + np.sqrt(max(1 - cos ** 2, 0.0)) * noise)

    def encode(self, photos: dict, current_age: Optional[float] = None) -> Encoded:
        unknown = set(photos) - set(PHOTO_SLOTS)
        if unknown:
            raise ValueError(f"unknown photo slots: {sorted(unknown)}")
        out = {s: FaceInfo(None, provided=False, warnings=["not provided"]) for s in PHOTO_SLOTS}
        child_img = photos.get("child")
        child = None
        if child_img is not None:
            rng = np.random.default_rng(self._digest(child_img))
            child = _unit(rng.normal(size=core.EMB_DIM).astype(np.float32))
            out["child"] = FaceInfo(child, provided=True, est_age=current_age, n_faces=1)
        for slot in PARENT_SLOTS:
            img = photos.get(slot)
            if img is None:
                continue
            # crc32, not hash(): str hashes change between Python runs
            rng = np.random.default_rng(self._digest(img) ^ zlib.crc32(slot.encode()))
            if child is None:
                emb = _unit(rng.normal(size=core.EMB_DIM).astype(np.float32))
            else:
                # Spread around real kin resemblance: some parents look a lot
                # more like the kid than others, like in TSKinFace.
                kin = float(np.clip(rng.normal(self.cal.kin_mean, 0.07), 0.0, 0.45))
                emb = self._toward(child, kin, rng)
            out[slot] = FaceInfo(emb, provided=True, n_faces=1)
        return Encoded(out, predicted_demographics=None)

    # -- generate -------------------------------------------------------------
    def generate(self, cond: core.Conditioning, ctx: core.Context, seed: int) -> Output:
        img = self._placeholder(cond, seed)
        meta = {"backend": "fake", "seed": int(seed), "appearance_age": round(cond.target_age, 2),
                "ip_adapter_scale": round(cond.ip_adapter_scale, 3),
                "current_age": float(ctx.current_age), "elapsed_years": float(ctx.elapsed_years),
                "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "note": "placeholder image: no model was run"}
        # Remember a made-up output embedding for score(): close to the fused
        # face, loosening with the face lock, like a real generator would.
        rng = np.random.default_rng(seed)
        keep = float(np.clip(self.cal.expected_self_similarity(cond.target_age - ctx.current_age)
                             + 0.6 * (cond.ip_adapter_scale - 0.575) + rng.normal(0, 0.03), 0.05, 0.95))
        meta["_out_emb"] = self._toward(_unit(cond.face_embedding), keep, rng)
        return Output(img, meta)

    def _placeholder(self, cond: core.Conditioning, seed: int):
        """A plain drawn silhouette, tinted per seed. Deliberately nothing
        like a real face, so nobody mistakes it for a result."""
        from PIL import Image, ImageDraw

        s = self.size
        rng = np.random.default_rng(seed)
        base = rng.integers(90, 170, size=3)
        top, bot = base + 50, base - 40
        grad = np.linspace(0, 1, s)[:, None, None]
        arr = (top[None, None, :] * (1 - grad) + bot[None, None, :] * grad)
        arr = np.clip(np.broadcast_to(arr, (s, s, 3)), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr.copy())
        d = ImageDraw.Draw(img)
        # Head grows a little with appearance age, so the four slots differ.
        grow = float(np.clip(cond.target_age / 40.0, 0.0, 1.0))
        hw, hh = int(s * (0.20 + 0.06 * grow)), int(s * (0.26 + 0.06 * grow))
        cx, cy = s // 2, int(s * 0.46)
        shade = (225, 225, 230)
        d.ellipse([cx - int(hw * 1.9), cy + hh - 10, cx + int(hw * 1.9), cy + hh + int(s * 0.5)], fill=shade)
        d.ellipse([cx - hw, cy - hh, cx + hw, cy + hh], fill=shade)
        f_big, f_small = _font(max(14, s // 16)), _font(max(11, s // 26))
        d.text((s * 0.05, s * 0.04), "PLACEHOLDER", fill=(255, 255, 255), font=f_big)
        d.text((s * 0.05, s * 0.04 + s // 13), "no model run (FakeBackend)", fill=(255, 255, 255), font=f_small)
        d.text((s * 0.05, s * 0.86), f"appearance age {cond.target_age:.1f}", fill=(20, 20, 20), font=f_small)
        d.text((s * 0.05, s * 0.86 + s // 22), f"face lock {cond.ip_adapter_scale:.2f}  seed {seed}",
               fill=(20, 20, 20), font=f_small)
        return img

    # -- score ----------------------------------------------------------------
    def score(self, out: Output, child_emb, parent_embs: dict, elapsed_years: float) -> dict:
        emb = out.metadata.get("_out_emb")
        res = {"face_found": emb is not None, "nsfw_flagged": False,
               "expected_sim": round(self.cal.expected_self_similarity(elapsed_years), 3),
               "sim_child": None, "est_age": None}
        if emb is None:
            res["verdict"] = "no face"
            return res
        if child_emb is not None:
            res["sim_child"] = round(_cos(emb, child_emb), 3)
        for slot, e in (parent_embs or {}).items():
            if e is not None:
                res[f"sim_{slot}"] = round(_cos(emb, e), 3)
        res["verdict"] = verdict_for(res["sim_child"], elapsed_years, self.cal)
        return res


# ---------------------------------------------------------------------------
# RealBackend: ArcFace + the diffusion generator (Colab GPU)
# ---------------------------------------------------------------------------

class RealBackend:
    """faces.FaceEncoder + a generate.py generator. Models load on first use,
    so the app can start (and show its 'How it works' panel) straight away.

    model:       "sdxl" (SDXL + FaceID-PlusV2, the default) or "sd15".
    calibration: core.Calibration.from_summary(phase2_summary.json) ideally.
    guard:       faces.DemographicGuard (joblib from Phase 2), optional. Without
                 it, the "stated vs photo" warning just stays quiet.
    guidance_scale: None = the generator's own default.
    generator_kwargs: passed to the generator, e.g. {"offload": True} on a T4.
    generator_factory: a callable to use some other generator class without
                 touching this file.
    """

    name = "RealBackend (ArcFace + diffusion)"
    is_placeholder = False

    def __init__(self, model: str = "sdxl", calibration: Optional[core.Calibration] = None,
                 guard=None, steps: int = 30, guidance_scale: Optional[float] = None,
                 generator_kwargs: Optional[dict] = None, generator_factory=None,
                 encoder=None, generator=None):
        self.model = model
        self.cal = calibration or core.DEFAULT_CALIBRATION
        self.guard = guard
        self.steps, self.guidance = steps, guidance_scale
        self._gen_kwargs = generator_kwargs or {}
        self._gen_factory = generator_factory
        self._encoder, self._generator = encoder, generator
        self._child_crop = None   # aligned child face for SDXL PlusV2, from the last encode()
        self._last = {}           # id(Output) -> generate's own Generated, for score_generated

    @property
    def encoder(self):
        if self._encoder is None:
            import faces
            self._encoder = faces.FaceEncoder()
        return self._encoder

    @property
    def generator(self):
        if self._generator is None:
            if self._gen_factory is not None:
                self._generator = self._gen_factory(**self._gen_kwargs)
            else:
                self._generator = _generate.make_generator(self.model, **self._gen_kwargs)
        return self._generator

    @property
    def _needs_face_image(self) -> bool:
        return bool(getattr(self.generator, "needs_face_image", False))

    def warm_up(self):
        """Load both models now (call from the notebook before launching)."""
        _ = self.encoder, self.generator
        return self

    def encode(self, photos: dict, current_age: Optional[float] = None) -> Encoded:
        import faces

        out = {s: FaceInfo(None, provided=False, warnings=["not provided"]) for s in PHOTO_SLOTS}
        predicted = None
        self._child_crop = None
        for slot in PHOTO_SLOTS:
            img = photos.get(slot)
            if img is None:
                continue
            bgr = np.asarray(img.convert("RGB"))[:, :, ::-1].copy()
            # No "precropped" fallback for uploads: a photo with no detectable
            # face should be flagged, not embedded as if it were one.
            r = self.encoder.embed(bgr, allow_precropped_fallback=False)
            n_faces = getattr(r, "n_faces", None)
            warns = list(r.warnings)
            if n_faces is not None:   # the app's input checks report multiple faces themselves
                warns = [w for w in warns if "faces found" not in w]
            out[slot] = FaceInfo(r.emb, provided=True, warnings=warns,
                                 est_age=r.age, est_gender=r.gender, n_faces=n_faces,
                                 face_px=getattr(r, "face_px", None))
            if slot == "child":
                if self.guard is not None:
                    predicted = faces.predict_demographics(r, self.guard, age=current_age)
                if r.emb is not None and self._needs_face_image:
                    self._child_crop = self.encoder.aligned_face(bgr)
        return Encoded(out, predicted)

    def generate(self, cond: core.Conditioning, ctx: core.Context, seed: int) -> Output:
        kw = {"seed": int(seed), "steps": self.steps, "guidance_scale": self.guidance}
        if self._needs_face_image:
            if self._child_crop is None:
                raise ValueError("This generator needs a clear, front-facing photo of the child "
                                 "(it couldn't line up the child's face).")
            kw["face_image"] = self._child_crop
        g = self.generator.generate(cond, ctx, **kw)
        meta = dict(g.metadata()) if hasattr(g, "metadata") else {}
        meta["backend"] = "real"
        out = Output(g.image, meta, bool(getattr(g, "nsfw_flagged", False)))
        self._last[id(out)] = g
        return out

    def score(self, out: Output, child_emb, parent_embs: dict, elapsed_years: float) -> dict:
        g = self._last.pop(id(out), None)
        if g is None:
            raise ValueError("score() needs an Output from this backend's generate()")
        import inspect
        kw = {}
        if "guard" in inspect.signature(_generate.score_generated).parameters:
            kw["guard"] = self.guard
        return _generate.score_generated(self.encoder, g, child_emb, parent_embs, self.cal, **kw)
