"""Phase 3: turning a Conditioning into an aged face (patent module 440, claim 9).

Stable Diffusion 1.5 + IP-Adapter-FaceID. FaceID takes a 512-d ArcFace
embedding directly, so core.build_conditioning's fused face embedding plugs
straight in, and its ip_adapter_scale sets how tightly the output sticks to
that face.

Lessons from `prior trials/` baked in here:
  * 4D FaceID embeddings: (cfg=2, n_ref=1, batch=1, 512), negative = zeros first.
  * DDIM scheduler.
  * The face-lock strength comes from the attention, never a hardcoded 0.6
    (that's what made the age gap do nothing: prior Problem 11).
  * Prompts describe photo qualities, never a document ("ID photo" summoned
    pictures OF documents).
  * No slashed labels in prompts ("White/Caucasian" produced ~60-year-olds).
  * CLIP silently cuts prompts after 77 tokens: checked, not assumed.
  * ArcFace similarity is age-blind, so output age is measured separately.
  * Timestamped outputs, so nothing gets overwritten.

Everything except Generator itself runs without a GPU (torch and diffusers
are imported lazily), so it's unit-tested on a laptop.
"""

from __future__ import annotations

import datetime
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

import core

SD15_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
FACEID_REPO = "h94/IP-Adapter-FaceID"
FACEID_WEIGHT = "ip-adapter-faceid_sd15.bin"
FACEID_LORA = "ip-adapter-faceid_sd15_lora.safetensors"
CLIP_MAX_TOKENS = 77
AI_LABEL = "AI-generated age-progression estimate. Not a photograph of a real person at this age."

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

# core's vocabulary -> words for the text encoder. None = say nothing and let
# the face embedding carry it (better than asserting something vague).
ETHNICITY_WORDS = {
    "white": "white", "black": "Black", "east asian": "East Asian",
    "south asian": "South Asian", "southeast asian": "Southeast Asian",
    "middle eastern": "Middle Eastern", "latino/hispanic": "Hispanic",
    "other": None, "unknown": None,
}

PROMPT_TEMPLATE = (
    "plain frontal headshot photo of {subject}, one person, centered, facing camera, "
    "neutral expression, even lighting, plain grey backdrop, natural skin, sharp focus"
)

# Most-observed failure modes first, in case anything ever gets cut.
NEGATIVE_PROMPT = (
    "picture frame, framed photo, poster, document, ID card, text, watermark, "
    "collage, two people, multiple faces, "
    "glamour, fashion model, airbrushed, heavy makeup, jewelry, hat, sunglasses, "
    "profile view, looking away, dramatic lighting, busy background, "
    "blurry, deformed, low quality"
)


def _article(age: int) -> str:
    # "an 8-year-old", "an 11-year-old", "an 18-year-old", "an 80-year-old"
    return "an" if str(age).startswith("8") or age in (11, 18) else "a"


def subject_phrase(age: float, gender: str = "unknown", ethnicity: str = "unknown") -> str:
    """'a 14-year-old East Asian girl'. Age is the APPEARANCE age (core's
    target_age, already adjusted for medical conditions)."""
    a = max(0, int(round(age)))
    g = (gender or "unknown").strip().lower()
    g = g if g in ("male", "female") else None
    eth = ETHNICITY_WORDS.get((ethnicity or "unknown").strip().lower())

    if a <= 1:
        noun = {"male": "baby boy", "female": "baby girl"}.get(g, "baby")
        head = "a"
        age_part = ""
    else:
        if a < 13:
            noun = {"male": "boy", "female": "girl"}.get(g, "child")
        elif a < 18:
            noun = {"male": "teenage boy", "female": "teenage girl"}.get(g, "teenager")
        elif a < 30:
            noun = {"male": "young man", "female": "young woman"}.get(g, "young adult")
        else:
            noun = {"male": "man", "female": "woman"}.get(g, "adult")
        head = _article(a)
        age_part = f"{a}-year-old "
    words = f"{age_part}{eth + ' ' if eth else ''}{noun}"
    if a <= 1:
        head = "an" if words[0] in "aeiouAEIOU" else "a"
    return f"{head} {words}"


def build_prompt(cond: core.Conditioning, ctx: core.Context) -> tuple:
    """(prompt, negative_prompt). Demographics come ONLY from what the user
    stated in ctx (never from the photo-based guard), and "unknown" stays out
    of the prompt entirely. Medical conditions aren't named: they already
    changed cond.target_age, which is what the face should look like."""
    subject = subject_phrase(cond.target_age, ctx.gender, ctx.ethnicity)
    return PROMPT_TEMPLATE.format(subject=subject), NEGATIVE_PROMPT


def check_token_budget(tokenizer, *texts) -> list:
    """Token counts (incl. start/end tokens) for each text. Raises if any
    would be silently truncated by CLIP."""
    counts = [len(tokenizer(t).input_ids) for t in texts]
    over = [(t[:40], n) for t, n in zip(texts, counts) if n > CLIP_MAX_TOKENS]
    if over:
        raise ValueError(f"prompt over {CLIP_MAX_TOKENS} tokens, CLIP would cut it: {over}")
    return counts


# ---------------------------------------------------------------------------
# Face embedding for IP-Adapter-FaceID
# ---------------------------------------------------------------------------

def faceid_embeds(face_embedding: np.ndarray) -> np.ndarray:
    """(512,) -> (2, 1, 1, 512) float32: [zeros (unconditional), face].
    That's the layout diffusers' FaceID path expects for classifier-free
    guidance. A zero/empty face is refused: there'd be no identity at all."""
    e = np.asarray(face_embedding, dtype=np.float32).reshape(-1)
    if e.shape[0] != core.EMB_DIM:
        raise ValueError(f"expected a {core.EMB_DIM}-d face embedding, got {e.shape[0]}")
    n = float(np.linalg.norm(e))
    if not np.isfinite(n) or n == 0:
        raise ValueError("face embedding is empty: no face information to generate from")
    pos = (e / n).reshape(1, 1, 1, -1)
    return np.concatenate([np.zeros_like(pos), pos], axis=0)


# ---------------------------------------------------------------------------
# Output record
# ---------------------------------------------------------------------------

@dataclass
class Generated:
    image: object                       # PIL.Image
    prompt: str
    negative_prompt: str
    seed: int
    ip_adapter_scale: float
    appearance_age: float               # core.target_age (medical-adjusted)
    current_age: float
    elapsed_years: float
    steps: int
    guidance_scale: float
    nsfw_flagged: bool = False          # SD's safety checker blacked the image out
    models: dict = field(default_factory=dict)
    created_at: str = ""

    def metadata(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "image"}
        d["label"] = AI_LABEL
        return d


_SAFE_TAG = re.compile(r"[^A-Za-z0-9_-]+")


def save_generated(g: Generated, out_dir: str, tag: str = "") -> str:
    """Save as a timestamped PNG, labelled as AI-generated inside the file
    (PNG text chunks) and in a JSON sidecar next to it. Returns the PNG path.
    Keep tags to case IDs: never a child's name."""
    from PIL.PngImagePlugin import PngInfo

    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    tag = _SAFE_TAG.sub("_", tag).strip("_")
    base = "_".join(x for x in (stamp, tag, f"age{round(g.appearance_age)}", f"seed{g.seed}") if x)
    name, n = base, 1
    while os.path.exists(os.path.join(out_dir, name + ".png")):   # never overwrite
        n += 1
        name = f"{base}_{n}"
    meta = g.metadata()

    info = PngInfo()
    info.add_text("ai_generated", "true")
    info.add_text("Description", AI_LABEL)
    info.add_text("generation", json.dumps(meta))
    png = os.path.join(out_dir, name + ".png")
    g.image.save(png, pnginfo=info)
    with open(os.path.join(out_dir, name + ".json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return png


# ---------------------------------------------------------------------------
# The generator (GPU)
# ---------------------------------------------------------------------------

class Generator:
    """SD 1.5 + IP-Adapter-FaceID. One instance per runtime (loading is slow).

    The safety checker stays ON: this system makes faces of children. If it
    flags an image, the image comes back black and nsfw_flagged=True, and it
    counts as a failed generation rather than being bypassed."""

    def __init__(self, model_id: str = SD15_MODEL_ID, device: str = "cuda",
                 use_lora: bool = False, lora_scale: float = 1.0):
        import torch
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.torch = torch
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.dtype = dtype
        try:   # half-size fp16 weights: ~2 GB download instead of ~4
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id, torch_dtype=dtype, variant="fp16" if dtype == torch.float16 else None)
        except (OSError, ValueError):
            pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        # FaceID conditions on ArcFace vectors directly: no CLIP image encoder.
        pipe.load_ip_adapter(FACEID_REPO, subfolder=None, weight_name=FACEID_WEIGHT,
                             image_encoder_folder=None)
        if use_lora:
            # FaceID's companion LoRA usually tightens identity; Phase 3 tests with and without.
            pipe.load_lora_weights(FACEID_REPO, weight_name=FACEID_LORA)
            pipe.fuse_lora(lora_scale=lora_scale)
        self.pipe = pipe.to(device)
        self.models = {"base": model_id, "ip_adapter": f"{FACEID_REPO}/{FACEID_WEIGHT}",
                       "lora": f"{FACEID_REPO}/{FACEID_LORA}@{lora_scale}" if use_lora else None,
                       "scheduler": "DDIM"}
        check_token_budget(self.pipe.tokenizer, NEGATIVE_PROMPT)

    def close(self):
        """Free the GPU (e.g. before loading the LoRA version)."""
        import gc
        self.pipe = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def generate(self, cond: core.Conditioning, ctx: core.Context, seed: int = 0,
                 steps: int = 30, guidance_scale: float = 7.0,
                 ip_scale: Optional[float] = None, prompt: Optional[str] = None) -> Generated:
        """One face. `ip_scale` overrides the attention-derived face lock
        (only for comparisons, e.g. the prior-trials fixed 0.6)."""
        torch = self.torch
        pos, neg = build_prompt(cond, ctx)
        pos = prompt or pos
        check_token_budget(self.pipe.tokenizer, pos, neg)
        scale = float(cond.ip_adapter_scale if ip_scale is None else ip_scale)
        self.pipe.set_ip_adapter_scale(scale)
        embeds = torch.from_numpy(faceid_embeds(cond.face_embedding)).to(self.device, dtype=self.dtype)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        out = self.pipe(prompt=pos, negative_prompt=neg, ip_adapter_image_embeds=[embeds],
                        num_inference_steps=steps, guidance_scale=guidance_scale, generator=gen)
        flagged = bool(out.nsfw_content_detected[0]) if getattr(out, "nsfw_content_detected", None) else False
        return Generated(
            image=out.images[0], prompt=pos, negative_prompt=neg, seed=int(seed),
            ip_adapter_scale=scale, appearance_age=float(cond.target_age),
            current_age=float(ctx.current_age), elapsed_years=float(ctx.elapsed_years),
            steps=steps, guidance_scale=guidance_scale, nsfw_flagged=flagged,
            models=dict(self.models),
            created_at=datetime.datetime.now().isoformat(timespec="seconds"))


# ---------------------------------------------------------------------------
# Scoring a generated face (did it work?)
# ---------------------------------------------------------------------------

def pil_to_bgr(image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def score_generated(encoder, g: Generated, child_emb: Optional[np.ndarray],
                    parent_embs: Optional[dict] = None,
                    calibration: Optional[core.Calibration] = None) -> dict:
    """Measure one output with ArcFace (the same encoder as Phase 2):
      face_found     is there a proper face at all?
      sim_child      does it still look like the input child?
      expected_sim   how similar a REAL person stays after this many years (FG-NET curve)
      verdict        "ok" | "not aged" (way above expected) | "identity lost"
                     (no more like the child than a parent is) | "no face"
      sim_<parent>   resemblance to each parent given
      est_age        the face model's age guess (shaky on kids: a sanity check)
    """
    cal = calibration or core.DEFAULT_CALIBRATION
    r = encoder.embed(pil_to_bgr(g.image), allow_precropped_fallback=False)
    gap = g.elapsed_years
    out = {"face_found": r.emb is not None and not g.nsfw_flagged,
           "nsfw_flagged": g.nsfw_flagged, "elapsed_years": gap,
           "appearance_age": g.appearance_age, "ip_scale": g.ip_adapter_scale,
           "expected_sim": round(cal.expected_self_similarity(gap), 3),
           "sim_child": None, "est_age": r.age, "est_gender": r.gender}
    if not out["face_found"]:
        out["verdict"] = "no face"
        return out
    if child_emb is not None:
        out["sim_child"] = round(float(r.emb @ np.asarray(child_emb, dtype=np.float32)), 3)
    for slot, e in (parent_embs or {}).items():
        if e is not None:
            out[f"sim_{slot}"] = round(float(r.emb @ np.asarray(e, dtype=np.float32)), 3)
    out["verdict"] = identity_verdict(out["sim_child"], gap, cal)
    return out


NOT_AGED_MARGIN = 0.15


def identity_verdict(sim_child: Optional[float], gap: float,
                     calibration: Optional[core.Calibration] = None) -> str:
    """Heuristic, built on the Phase 2 measurements:
      - below kin_mean: the output is no more like the child than a parent is
        -> identity lost
      - more than NOT_AGED_MARGIN above what a real person keeps after `gap`
        years -> it barely changed -> not aged
    ArcFace is age-blind, so "ok" here means identity is plausible, not that
    the age is right: check est_age (and your eyes) for that."""
    cal = calibration or core.DEFAULT_CALIBRATION
    if sim_child is None:
        return "no child photo"
    if sim_child < cal.kin_mean:
        return "identity lost"
    if sim_child > cal.expected_self_similarity(gap) + NOT_AGED_MARGIN:
        return "not aged"
    return "ok"
