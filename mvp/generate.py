"""Phase 3: turning a Conditioning into an aged face (patent module 440, claim 9).

Two interchangeable generators, picked with make_generator("sd15" | "sdxl"):
  * Generator      Stable Diffusion 1.5 + IP-Adapter-FaceID (run 1 baseline)
  * SDXLGenerator  SDXL + IP-Adapter-FaceID-PlusV2 (run 2 onwards)
Both take the same 512-d ArcFace embedding from core.build_conditioning, and
its ip_adapter_scale (set by the patent's attention) decides how tightly the
output sticks to that face. PlusV2 also looks at an aligned crop of the
child's face (CLIP) for face structure; the same attention scales that too.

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

Lessons from Phase 3 run 1 (bug_debug.md J-N):
  * "headshot" drew extreme close-ups with the chin cut off -> no face found
    at 20-year gaps. Ask for head and shoulders, negative-prompt the crop.
  * No ethnicity in the prompt -> SD drifted East Asian kids to white adults.
    Use the stated ethnicity, else the parents' (core.resolve_ethnicity).
  * Teen targets came out looking adult -> adult features go in the negative
    prompt for targets under 18.
  * The verdict judges identity only; age is checked separately.

Everything except Generator itself runs without a GPU (torch and diffusers
are imported lazily), so it's unit-tested on a laptop.
"""

from __future__ import annotations

import datetime
import math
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

SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_VAE_ID = "madebyollin/sdxl-vae-fp16-fix"          # stock SDXL VAE can NaN (black image) in fp16
FACEID_PLUSV2_SDXL = "ip-adapter-faceid-plusv2_sdxl.bin"
CLIP_H_ENCODER_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"   # the image encoder PlusV2 was trained with
FACE_CROP_SIZE = 224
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

# Bug X: a stated skin tone. Phase 4 (18 Dec) showed "...Black boy with light
# skin" at the END of the phrase lost to the ethnicity word: the light-skinned
# boy still came out dark brown. CLIP weighs earlier words more and reads an
# adjective as part of the noun phrase, so the tone now goes FIRST, as an
# adjective: "a 14-year-old light-skinned Black boy".
SKIN_TONES = core.SKIN_TONES


def skin_adjective(skin_tone: str) -> Optional[str]:
    """'light brown' -> 'light-brown-skinned'; None for unknown or anything off the list."""
    tone = (skin_tone or "unknown").strip().lower()
    return f"{tone.replace(' ', '-')}-skinned" if tone in SKIN_TONES[1:] else None

# "headshot" made SD draw the face filling the frame (run 1, bug K): ask for
# head and shoulders with the whole head in frame instead.
PROMPT_TEMPLATE = (
    "head and shoulders portrait photo of {subject}, whole head and shoulders in frame, "
    "one person, centered, facing camera, neutral expression, soft even lighting, "
    "plain grey backdrop, natural skin texture"
)

# Most-observed failure modes first, in case anything ever gets cut.
# Run 2 (bug U): FaceID copies the input photo's expression (a toddler's scowl
# at every age), SDXL drew patchy/bald hairlines, glassy doll eyes, and some
# black-and-white faces. Those went in; out went words SDXL never needed
# (glamour, jewelry, hat, sunglasses, busy background, cut off forehead,
# looking away, low quality) to keep the teen negative within CLIP's 77 tokens.
# Run 2b: a UTKFace girl's knitted hat carried into her older faces, so "hat"
# is back (2 tokens; the teen negative is now exactly 77).
NEGATIVE_PROMPT = (
    "picture frame, document, text, watermark, collage, two people, "
    "close-up, cropped head, cut off chin, "
    "frowning, scowling, crying, patchy hair, bald patch, hat, glassy eyes, monochrome, "
    "heavy makeup, profile view, rim light, blurry, deformed"
)

# Age-band negatives, prepended to NEGATIVE_PROMPT (bugs M and S):
#  - teens (13-17): SD draws "15-year-old" as a young adult (M), so keep adult
#    features out, and keep the toddler out too.
#  - school-age kids (6-12): the pilot's toddlers stayed toddlers (S), and
#    "adult, mature" pushed them younger still, so here only "baby, toddler".
#  - under 6 and adults: nothing extra.
MINOR_NEGATIVE = "toddler, adult, mature, stubble, beard, wrinkles, "
# Fix-check (bug Y): toddlers aged to "18-24" still looked 10-17. Adults had
# no age-band negative at all. Fix-check 2 (17 Dec, T4) showed it helps by eye
# (an 18-year-old no longer reads as 14) and keeps the same person, so it's on
# by default for 18+.
ADULT_NEGATIVE = "child, teenager, baby face, chubby cheeks, "
CHILD_NEGATIVE = "baby, toddler, "
ADULT_AGE = 18
TEEN_AGE = 13
CHILD_AGE = 6


def _article(age: int) -> str:
    # "an 8-year-old", "an 11-year-old", "an 18-year-old", "an 80-year-old"
    return "an" if str(age).startswith("8") or age in (11, 18) else "a"


def subject_phrase(age: float, gender: str = "unknown", ethnicity: str = "unknown",
                   skin_tone: str = "unknown") -> str:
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
    tone = skin_adjective(skin_tone)
    words = f"{age_part}{tone + ' ' if tone else ''}{eth + ' ' if eth else ''}{noun}"
    if a <= 1:
        head = "an" if words[0] in "aeiouAEIOU" else "a"
    return f"{head} {words}"


def negative_prompt_for(age: float, adult_negative: bool = True) -> str:
    if age >= ADULT_AGE and adult_negative:
        return ADULT_NEGATIVE + NEGATIVE_PROMPT
    if TEEN_AGE <= age < ADULT_AGE:
        return MINOR_NEGATIVE + NEGATIVE_PROMPT
    if CHILD_AGE <= age < TEEN_AGE:
        return CHILD_NEGATIVE + NEGATIVE_PROMPT
    return NEGATIVE_PROMPT


# Bug AH: a black-and-white child photo makes grey or sepia faces, even with
# "monochrome" in the negative. For such photos, ask for colour in the
# positive (room there: the longest is ~54 of 77 tokens) and name sepia in the
# negative, dropping "rim light" so the teen negative stays within 77.
GREY_INPUT_PREFIX = "full colour "
GREY_INPUT_SKIN = ("natural skin texture", "natural skin colour and texture")
GREY_INPUT_NEGATIVE = (("monochrome, ", "monochrome, sepia, "), ("rim light, ", ""))


def grey_input_prompts(pos: str, neg: str) -> tuple:
    """The prompt pair for a black-and-white child photo."""
    pos = GREY_INPUT_PREFIX + pos.replace(*GREY_INPUT_SKIN)
    for old, new in GREY_INPUT_NEGATIVE:
        neg = neg.replace(old, new)
    return pos, neg


def build_prompt(cond: core.Conditioning, ctx: core.Context) -> tuple:
    """(prompt, negative_prompt). Demographics come from ctx: what the user
    stated, or (ethnicity only) what core.resolve_ethnicity inferred from BOTH
    parents; never from the child's photo. "unknown" stays out of the prompt.
    Medical conditions aren't named: they already changed cond.target_age,
    which is what the face should look like."""
    subject = subject_phrase(cond.target_age, ctx.gender, ctx.ethnicity,
                             getattr(ctx, "skin_tone", "unknown"))
    pos, neg = PROMPT_TEMPLATE.format(subject=subject), negative_prompt_for(cond.target_age)
    if getattr(ctx, "grey_input", False):
        pos, neg = grey_input_prompts(pos, neg)
    return pos, neg


def prompt_without_ethnicity(cond: core.Conditioning, ctx: core.Context) -> str:
    """The same prompt with the ethnicity word left out (skin tone kept)."""
    subject = subject_phrase(cond.target_age, ctx.gender, "unknown",
                             getattr(ctx, "skin_tone", "unknown"))
    pos = PROMPT_TEMPLATE.format(subject=subject)
    if getattr(ctx, "grey_input", False):
        pos = grey_input_prompts(pos, "")[0]
    return pos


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
    structure_scale: Optional[float] = None   # PlusV2 only: how much child face structure (CLIP crop)
    faceid_scale: Optional[float] = None      # FaceID strength actually used: the lock eased by the growth prior
    context: dict = field(default_factory=dict)   # gender, ethnicity (+ where it came from), conditions

    def metadata(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "image"}
        d["label"] = AI_LABEL
        return d


_SAFE_TAG = re.compile(r"[^A-Za-z0-9_-]+")


def save_generated(g: Generated, out_dir: str, tag: str = "") -> str:
    """Save as a timestamped PNG, labelled as AI-generated inside the file
    (PNG text chunks) and in a JSON sidecar next to it, with the invisible
    watermark in the pixels. Medical conditions are left out of the metadata
    (only their count is kept). Returns the PNG path.
    Keep tags to case IDs: never a child's name."""
    from PIL.PngImagePlugin import PngInfo

    import guardrails

    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    tag = _SAFE_TAG.sub("_", tag).strip("_")
    base = "_".join(x for x in (stamp, tag, f"age{round(g.appearance_age)}", f"seed{g.seed}") if x)
    name, n = base, 1
    while os.path.exists(os.path.join(out_dir, name + ".png")):   # never overwrite
        n += 1
        name = f"{base}_{n}"
    wm_tag = guardrails.watermark_tag(name, g.seed)
    meta = guardrails.scrub_medical(dict(g.metadata(),
                                         watermark={"scheme": "dct-qim-v1", "tag": wm_tag}))

    info = PngInfo()
    info.add_text("ai_generated", "true")
    info.add_text("Description", AI_LABEL)
    info.add_text("generation", json.dumps(meta))
    png = os.path.join(out_dir, name + ".png")
    guardrails.embed_watermark(g.image, wm_tag).save(png, pnginfo=info)
    with open(os.path.join(out_dir, name + ".json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return png


# ---------------------------------------------------------------------------
# The generator (GPU)
# ---------------------------------------------------------------------------

def context_record(ctx: core.Context) -> dict:
    return {"gender": ctx.gender, "ethnicity": ctx.ethnicity,
            "ethnicity_source": getattr(ctx, "ethnicity_source", "stated"),
            "conditions": list(ctx.conditions or ()),
            "skin_tone": getattr(ctx, "skin_tone", "unknown")}


# Faces change shape fastest in early childhood and stop around 18. How far a
# face has to change is measured in log-age, capped at 18 (adult ageing is
# skin and fat, not bone structure): 2->10 is a big change, 20->28 is none.
GROWTH_END_AGE = 18.0
STRUCTURE_DECAY = 0.8     # per unit of log-age growth
STRUCTURE_FLOOR = 0.15    # never drop the child's structure entirely


def growth_change(current_age: float, target_age: float) -> float:
    """|ln(t+1) - ln(c+1)| with both ages capped at GROWTH_END_AGE.
    2->4: 0.51, 2->10: 1.30, 10->18: 0.55, 12->14: 0.14, 20->40: 0."""
    c = min(max(float(current_age), 0.0), GROWTH_END_AGE)
    t = min(max(float(target_age), 0.0), GROWTH_END_AGE)
    return abs(math.log(t + 1.0) - math.log(c + 1.0))


def structure_scale_for(ip_scale: float, current_age: Optional[float] = None,
                        target_age: Optional[float] = None) -> float:
    """How much of the child's face STRUCTURE (PlusV2's CLIP crop) to keep.

    Base: tied to the attention's face lock (ip/0.8, so 0.35-0.8 maps to
    0.44-1.0): when the child's photo is trusted less, its structure is held
    less too. With both ages given, it also decays with how much the face
    has to grow (bug S: a toddler's structure IS "toddler", so holding it at
    0.8-0.9 kept 2-year-olds looking 3-5 at a target of 16)."""
    base = min(1.0, max(0.0, float(ip_scale) / 0.8))
    if current_age is None or target_age is None:
        return round(base, 3)
    s = base * math.exp(-STRUCTURE_DECAY * growth_change(current_age, target_age))
    return round(float(max(min(base, STRUCTURE_FLOOR), s)), 3)


# Growth prior on the FaceID strength (bug S, part 2). The attention's face lock
# says how much to trust the child's photo; it doesn't know that a toddler's
# ArcFace embedding itself reads "toddler". So for faces with a lot of growing
# to do, the strength actually used was eased, gently and never below a floor.
# The attention's own value is still recorded as ip_adapter_scale.
# Phase 6b (bug AL, 18 Dec): on FG-NET the easing cut the lock to about 0.39
# and made faces drift from the real later photo (0.203 vs 0.221 without it,
# the same as a fixed 0.6), while the un-eased faces still aged by eye. So
# it's off: decay 0 means the FaceID strength is the attention's lock. The
# structure branch keeps its own growth easing (structure_scale_for).
FACEID_GROWTH_DECAY = 0.0
FACEID_FLOOR = 0.3


def faceid_scale_for(face_lock: float, current_age: float, target_age: float) -> float:
    """face_lock x exp(-0.3 x growth), floored at 0.3 (or the lock, if lower).
    Growth stops at 18 (growth_change caps both ages), so the easing stays at
    its age-18 value for older targets and is zero for adults ageing further.
    Run 2b (bug Y): this used to switch off for targets >= 18, so a 4-year-old
    got 0.30 at 17 but the full lock (0.47) at 18, and some adult columns
    looked 12-14. Small changes are barely touched: 12->14 keeps 96%."""
    lock = float(face_lock)
    s = lock * math.exp(-FACEID_GROWTH_DECAY * growth_change(current_age, target_age))
    return round(float(max(min(lock, FACEID_FLOOR), s)), 3)


def resolve_scales(cond: core.Conditioning, ctx: core.Context, ip_scale: Optional[float] = None,
                   structure_scale: Optional[float] = None, needs_face_image: bool = False) -> tuple:
    """(face_lock, faceid_scale, structure_scale) for one generation.
    - face_lock: the attention's ip_adapter_scale, or `ip_scale` if overridden.
    - faceid_scale: the lock with the growth prior, only on the attention path.
      An explicit `ip_scale` (e.g. the fixed-0.6 baseline) is used as given.
    - structure_scale: PlusV2 only, from the lock (not the eased value, so the
      growth isn't counted twice), unless given."""
    lock = float(cond.ip_adapter_scale if ip_scale is None else ip_scale)
    fid = faceid_scale_for(lock, ctx.current_age, cond.target_age) if ip_scale is None else lock
    s = None
    if needs_face_image:
        s = (structure_scale_for(lock, ctx.current_age, cond.target_age)
             if structure_scale is None else float(structure_scale))
    return lock, fid, s


class _FaceIDGenerator:
    """Shared generate() for both models. Subclasses set up self.pipe and
    implement _sample(). One instance per runtime (loading is slow).

    Safety filter stays ON: this system makes faces of children. If it flags
    an image, the image comes back black and nsfw_flagged=True, and it counts
    as a failed generation rather than being bypassed."""

    name = ""
    default_guidance = 7.0
    needs_face_image = False

    def _setup_torch(self, device):
        import torch
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32

    def tokenizers(self) -> list:
        return [t for t in (getattr(self.pipe, "tokenizer", None),
                            getattr(self.pipe, "tokenizer_2", None)) if t is not None]

    def check_tokens(self, *texts) -> list:
        return [check_token_budget(t, *texts) for t in self.tokenizers()]

    def close(self):
        """Free the GPU (e.g. before loading the other model)."""
        import gc
        self.pipe = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def generate(self, cond: core.Conditioning, ctx: core.Context, seed: int = 0,
                 steps: int = 30, guidance_scale: Optional[float] = None,
                 ip_scale: Optional[float] = None, prompt: Optional[str] = None,
                 face_image=None, structure_scale: Optional[float] = None,
                 negative_prompt: Optional[str] = None,
                 ethnicity_weight: float = 1.0) -> Generated:
        """One face. `ip_scale` overrides the attention-derived face lock
        (only for comparisons, e.g. the prior-trials fixed 0.6; no growth
        prior then). On the attention path the FaceID strength used is
        faceid_scale_for(lock), which is the lock itself since Phase 6b (the
        growth easing is off, FACEID_GROWTH_DECAY = 0). `face_image`
        (PIL, aligned crop of the CHILD from faces.FaceEncoder.aligned_face) is
        required by SDXL PlusV2 and ignored by SD1.5.
        `negative_prompt` overrides the age-band negative (comparisons).
        `ethnicity_weight` < 1 (SDXL only, bug X) blends the text encoding of
        the prompt with and without the ethnicity word, so the word pulls
        less: 1 = as written, 0 = no word."""
        if self.needs_face_image and face_image is None:
            raise ValueError(f"{self.name} needs face_image: an aligned crop of the child's face")
        w = float(ethnicity_weight)
        if not 0.0 <= w <= 1.0:
            raise ValueError("ethnicity_weight must be between 0 and 1")
        blend = {}
        if w < 1.0:
            if not self.needs_face_image:
                raise NotImplementedError("ethnicity_weight needs the SDXL generator")
            if prompt is not None:
                raise ValueError("ethnicity_weight blends the built prompt; don't pass prompt= too")
            blend = {"pos_alt": prompt_without_ethnicity(cond, ctx), "word_weight": w}
        torch = self.torch
        guidance_scale = self.default_guidance if guidance_scale is None else guidance_scale
        pos, neg = build_prompt(cond, ctx)
        pos = prompt or pos
        neg = negative_prompt or neg
        self.check_tokens(pos, neg)
        scale, fid_scale, s_scale = resolve_scales(cond, ctx, ip_scale, structure_scale,
                                                   self.needs_face_image)
        self.pipe.set_ip_adapter_scale(fid_scale)
        embeds = torch.from_numpy(faceid_embeds(cond.face_embedding)).to(self.device, dtype=self.dtype)
        gen = torch.Generator(device="cpu" if self.offload else self.device).manual_seed(int(seed))
        image, flagged = self._sample(pos, neg, embeds, gen, steps, guidance_scale, face_image, s_scale,
                                      **blend)
        return Generated(
            image=image, prompt=pos, negative_prompt=neg, seed=int(seed),
            ip_adapter_scale=scale, appearance_age=float(cond.target_age),
            current_age=float(ctx.current_age), elapsed_years=float(ctx.elapsed_years),
            steps=steps, guidance_scale=guidance_scale, nsfw_flagged=flagged,
            models=dict(self.models), structure_scale=s_scale, faceid_scale=fid_scale,
            context={**context_record(ctx), "ethnicity_weight": w},
            created_at=datetime.datetime.now().isoformat(timespec="seconds"))


class Generator(_FaceIDGenerator):
    """SD 1.5 + IP-Adapter-FaceID (run 1 baseline; fits a free T4)."""

    name = "sd15"
    default_guidance = 7.0

    def __init__(self, model_id: str = SD15_MODEL_ID, device: str = "cuda",
                 use_lora: bool = False, lora_scale: float = 1.0, offload: bool = False):
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self._setup_torch(device)
        torch, dtype = self.torch, self.dtype
        self.offload = offload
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
            # Run 1: no measurable effect (diffusers seems to load it with the .bin already).
            pipe.load_lora_weights(FACEID_REPO, weight_name=FACEID_LORA)
            pipe.fuse_lora(lora_scale=lora_scale)
        if offload:
            pipe.enable_model_cpu_offload()
            self.pipe = pipe
        else:
            self.pipe = pipe.to(device)
        self.models = {"generator": self.name, "base": model_id,
                       "ip_adapter": f"{FACEID_REPO}/{FACEID_WEIGHT}",
                       "lora": f"{FACEID_REPO}/{FACEID_LORA}@{lora_scale}" if use_lora else None,
                       "scheduler": "DDIM"}
        self.check_tokens(MINOR_NEGATIVE + NEGATIVE_PROMPT)

    def _sample(self, pos, neg, embeds, gen, steps, guidance_scale, face_image, s_scale):
        out = self.pipe(prompt=pos, negative_prompt=neg, ip_adapter_image_embeds=[embeds],
                        num_inference_steps=steps, guidance_scale=guidance_scale, generator=gen)
        flagged = bool(out.nsfw_content_detected[0]) if getattr(out, "nsfw_content_detected", None) else False
        return out.images[0], flagged


def decode_latents(pipe, latents, torch, allow_tiled: bool = True):
    """Latents -> PIL image, decoded WHOLE (tiles left a seam, bug W). If the
    GPU runs out of memory and allow_tiled, retry once with tiled decoding.
    Returns (image, used_tiles). Mirrors the SDXL pipeline's own decode."""
    vae = pipe.vae
    cfg = vae.config
    mean, std = getattr(cfg, "latents_mean", None), getattr(cfg, "latents_std", None)
    if mean is not None and std is not None:
        mean = torch.tensor(mean).view(1, -1, 1, 1).to(latents.device, latents.dtype)
        std = torch.tensor(std).view(1, -1, 1, 1).to(latents.device, latents.dtype)
        lat = latents * std / cfg.scaling_factor + mean
    else:
        lat = latents / cfg.scaling_factor
    lat = lat.to(dtype=vae.dtype) if hasattr(lat, "to") and hasattr(vae, "dtype") else lat

    def run():
        with torch.no_grad():
            return vae.decode(lat, return_dict=False)[0]

    if hasattr(vae, "disable_tiling"):
        vae.disable_tiling()
    oom = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
    tiled = False
    try:
        x = run()
    except oom:
        if not allow_tiled:
            raise
        torch.cuda.empty_cache()
        enable_vae_tiling(pipe)
        try:
            x = run()
        finally:
            if hasattr(vae, "disable_tiling"):
                vae.disable_tiling()
        tiled = True
    return pipe.image_processor.postprocess(x, output_type="pil")[0], tiled


def enable_vae_tiling(pipe) -> None:
    """Tiled VAE decoding across diffusers versions: newer releases dropped
    pipe.enable_vae_tiling() (bug Q); the VAE's own enable_tiling() is the
    stable API."""
    vae = getattr(pipe, "vae", None)
    if vae is not None and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    elif hasattr(type(pipe), "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    else:
        raise RuntimeError("this diffusers version has no VAE tiling API")


class SDXLGenerator(_FaceIDGenerator):
    """SDXL + IP-Adapter-FaceID-PlusV2. Same ArcFace embedding and the same
    attention-set face lock as SD1.5, plus a CLIP look at an aligned crop of
    the child's face for structure. 1024x1024. Fits a 15 GB T4 with
    vae_tiling=True (everything stays on the GPU, so it needs little system
    RAM). offload=True is only for GPUs smaller than that: it parks the
    models in system RAM, which crashed a 13 GB T4 runtime (bug O).

    SDXL ships without a safety checker, so SD1.5's checker is run on every
    output: same rule as before, a flagged image comes back black."""

    name = "sdxl"
    default_guidance = 6.0
    needs_face_image = True

    def __init__(self, model_id: str = SDXL_MODEL_ID, device: str = "cuda",
                 offload: bool = False, size: int = 1024, vae_tiling: bool = False):
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLPipeline
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self._setup_torch(device)
        torch, dtype = self.torch, self.dtype
        self.offload, self.size = offload, size
        fp16 = dtype == torch.float16
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(CLIP_H_ENCODER_ID, torch_dtype=dtype)
        vae = AutoencoderKL.from_pretrained(SDXL_VAE_ID, torch_dtype=dtype)
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, vae=vae, image_encoder=image_encoder,
            feature_extractor=CLIPImageProcessor(size=FACE_CROP_SIZE, crop_size=FACE_CROP_SIZE),
            torch_dtype=dtype, variant="fp16" if fp16 else None, use_safetensors=True,
            low_cpu_mem_usage=True)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.load_ip_adapter(FACEID_REPO, subfolder=None, weight_name=FACEID_PLUSV2_SDXL,
                             image_encoder_folder=None)
        # Tiled VAE decoding left a visible vertical seam down the middle of
        # some faces (run 2b, bug W). Now each image is decoded whole, and
        # vae_tiling only allows a tiled retry if the GPU runs out of memory.
        self.vae_tiling = vae_tiling
        self.tiled_decodes = 0
        if offload:
            pipe.enable_model_cpu_offload()
            self.pipe = pipe
        else:
            self.pipe = pipe.to(device)
        # SD1.5's safety checker, run separately (SDXL has none of its own).
        self.safety = StableDiffusionSafetyChecker.from_pretrained(
            SD15_MODEL_ID, subfolder="safety_checker", torch_dtype=dtype).to(device)
        self.safety_fe = CLIPImageProcessor.from_pretrained(SD15_MODEL_ID, subfolder="feature_extractor")
        self.models = {"generator": self.name, "base": model_id, "vae": SDXL_VAE_ID,
                       "ip_adapter": f"{FACEID_REPO}/{FACEID_PLUSV2_SDXL}",
                       "image_encoder": CLIP_H_ENCODER_ID,
                       "safety_checker": f"{SD15_MODEL_ID}/safety_checker",
                       "scheduler": "DDIM", "size": size, "vae_tiling": vae_tiling, "offload": offload}
        self.check_tokens(MINOR_NEGATIVE + NEGATIVE_PROMPT)

    def _projection(self):
        return self.pipe.unet.encoder_hid_proj.image_projection_layers[0]

    def _sample(self, pos, neg, embeds, gen, steps, guidance_scale, face_image, s_scale,
                pos_alt=None, word_weight=1.0):
        torch = self.torch
        clip_embeds = self.pipe.prepare_ip_adapter_image_embeds(
            [[face_image.convert("RGB")]], None, torch.device(self.device), 1, True)[0]
        proj = self._projection()
        proj.clip_embeds = clip_embeds.to(dtype=self.dtype)
        proj.shortcut = True              # PlusV2
        proj.shortcut_scale = s_scale
        if pos_alt is None:
            text = {"prompt": pos, "negative_prompt": neg}
        else:
            text = blend_prompt_embeds(self.pipe, pos, pos_alt, neg, word_weight, torch.device(self.device))
        out = self.pipe(**text, ip_adapter_image_embeds=[embeds],
                        num_inference_steps=steps, guidance_scale=guidance_scale, generator=gen,
                        height=self.size, width=self.size, output_type="latent")
        image, tiled = decode_latents(self.pipe, out.images, torch, allow_tiled=self.vae_tiling)
        self.tiled_decodes += int(tiled)
        flagged = self._unsafe(image)
        if flagged:
            from PIL import Image
            image = Image.new("RGB", image.size)
        return image, flagged

    def _unsafe(self, image) -> bool:
        torch = self.torch
        clip_input = self.safety_fe([image], return_tensors="pt").pixel_values.to(self.device, dtype=self.dtype)
        np_img = np.asarray(image.convert("RGB"), dtype=np.float32)[None] / 255.0
        with torch.no_grad():
            _, has_nsfw = self.safety(images=np_img, clip_input=clip_input)
        return bool(has_nsfw[0])


GENERATORS = {"sd15": Generator, "sdxl": SDXLGenerator}


def blend_prompt_embeds(pipe, pos, pos_alt, neg, weight, device) -> dict:
    """SDXL text encodings: weight * enc(pos) + (1 - weight) * enc(pos_alt),
    for both the per-token and the pooled embeddings. The negative is
    encoded once, as usual. Returned as the pipe's *_embeds keyword args."""
    def enc(p):
        return pipe.encode_prompt(prompt=p, device=device, num_images_per_prompt=1,
                                  do_classifier_free_guidance=True, negative_prompt=neg)
    pe, npe, ppe, nppe = enc(pos)
    pe2, _, ppe2, _ = enc(pos_alt)
    return {"prompt_embeds": weight * pe + (1 - weight) * pe2,
            "pooled_prompt_embeds": weight * ppe + (1 - weight) * ppe2,
            "negative_prompt_embeds": npe, "negative_pooled_prompt_embeds": nppe}


def make_generator(model: str = "sdxl", **kwargs) -> _FaceIDGenerator:
    """make_generator("sdxl") or make_generator("sd15", use_lora=False)."""
    try:
        cls = GENERATORS[model]
    except KeyError:
        raise ValueError(f"unknown generator {model!r}; choose from {sorted(GENERATORS)}") from None
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Scoring a generated face (did it work?)
# ---------------------------------------------------------------------------

def pil_to_bgr(image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


MONOCHROME_SATURATION = 0.08   # mean HSV saturation below this = black-and-white (run 2: 2 of 120)
# Bug AH: the whole-image mean missed a grey face on a warm brown backdrop
# (fix-check 2) and in the app (18 Dec). The face alone, below this, also
# counts as black and white. Real colour faces start at 0.07 (FG-NET's
# palest photo); a grey face is near 0. Sepia isn't caught: it has colour.
FACE_MONOCHROME_SATURATION = 0.05


def colour_saturation(image) -> float:
    """Mean HSV saturation, 0 (grey) to 1. Catches black-and-white outputs."""
    hsv = np.asarray(image.convert("RGB").convert("HSV"), dtype=np.float32)
    return float(hsv[:, :, 1].mean() / 255.0)


# Bug X (run 2b): South Asian kids and one Black boy aged into DARKER skin than
# their photo. "Ethnicity kept" only asks which group, so it can't see a shift
# inside one. ITA (individual typology angle, degrees) is the standard
# dermatology skin-tone number: atan((L* - 50) / b*) on CIELAB skin pixels.
# Higher = lighter (> 55 very light ... < -30 dark); the bands are ~15-20
# degrees wide. SKIN_SHIFT_LIMIT is a first guess (about one band), to be
# checked against the run 2b faces we judged by eye.
SKIN_SHIFT_LIMIT = 15.0


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255, ...x3) to CIELAB (D65)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def skin_ita(image, bbox=None) -> Optional[float]:
    """Skin tone of the face as ITA degrees (higher = lighter), or None.
    Uses the cheek/nose band of the face box (below the eyes, above the
    mouth corners: no hair, brows or hats), drops shadows and highlights, and
    takes medians so a stray pixel can't move it. Without a box, the centre
    of the image (fine for tight face crops like TSKinFace/UTKFace)."""
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bbox[:4] if bbox is not None else (0, 0, w, h)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 4:
        return None
    xa, xb = int(x1 + 0.2 * bw), int(x1 + 0.8 * bw)
    ya, yb = int(y1 + 0.45 * bh), int(y1 + 0.75 * bh)
    patch = rgb[max(0, ya):min(h, yb), max(0, xa):min(w, xb)].reshape(-1, 3)
    if len(patch) < 16:
        return None
    lab = _srgb_to_lab(patch)
    keep = (lab[:, 0] > 15) & (lab[:, 0] < 95)
    if keep.sum() < 16:
        return None
    L, b = np.median(lab[keep, 0]), np.median(lab[keep, 2])
    return float(np.degrees(np.arctan2(L - 50.0, b)))


def face_skin_ita(encoder, image) -> Optional[float]:
    """ITA of the face the encoder finds in `image` (PIL or BGR array)."""
    bgr = pil_to_bgr(image) if hasattr(image, "convert") else image
    r = encoder.embed(bgr)
    return skin_ita(np.ascontiguousarray(bgr[:, :, ::-1]), getattr(r, "bbox", None))


def score_generated(encoder, g: Generated, child_emb: Optional[np.ndarray],
                    parent_embs: Optional[dict] = None,
                    calibration: Optional[core.Calibration] = None,
                    guard=None,
                    eth_checker=None, clip=None,
                    child_ita: Optional[float] = None) -> dict:
    """Measure one output with ArcFace (the same encoder as Phase 2):
      face_found       is there a proper face at all?
      sim_child        does it still look like the input child?
      expected_sim     how similar a REAL person stays after this many years (FG-NET curve)
      verdict          identity only: "kept" | "lost" | "no face"  (age is NOT judged here)
      monochrome       a black-and-white output: low colour saturation over the
                       whole image, or over the face alone (face_saturation)
      skin_ita         the face's skin tone (ITA degrees, higher = lighter)
      ita_shift        skin_ita - child_ita (the input child's, if given)
      skin_shift       "darker" | "lighter" past SKIN_SHIFT_LIMIT, else None (bug X)
      sim_<parent>     resemblance to each parent given
      est_age          the face model's age guess
      age_error        est_age - asked age, ONLY for adult targets: the guess
                       is unreliable on kids (run 1: a 9-year-old read as 23)
      est_ethnicity    the output ethnicity check (adult targets, only when
                       confident), and ethnicity_kept vs what was asked.
                       With `eth_checker` (ethcheck.OutputEthnicityChecker,
                       bug R) that checker is used; a CLIP-based one needs
                       `clip` (ethcheck.ClipEmbedder). Without it, the old
                       guard, which misreads SDXL portraits (bug R).
    """
    cal = calibration or core.DEFAULT_CALIBRATION
    r = encoder.embed(pil_to_bgr(g.image), allow_precropped_fallback=False)
    gap = g.elapsed_years
    out = {"face_found": r.emb is not None and not g.nsfw_flagged,
           "nsfw_flagged": g.nsfw_flagged, "elapsed_years": gap,
           "appearance_age": g.appearance_age, "ip_scale": g.ip_adapter_scale,
           "faceid_scale": g.faceid_scale,
           "structure_scale": g.structure_scale,
           "expected_sim": round(cal.expected_self_similarity(gap), 3),
           "sim_child": None, "est_age": r.age, "est_gender": r.gender, "age_error": None,
           "asked_ethnicity": (g.context or {}).get("ethnicity", "unknown"),
           "est_ethnicity": None, "ethnicity_kept": None}
    out["saturation"] = round(colour_saturation(g.image), 3)
    out["face_saturation"] = round(core.face_saturation(g.image, getattr(r, "bbox", None)), 3)
    out["monochrome"] = bool(out["saturation"] < MONOCHROME_SATURATION
                             or out["face_saturation"] < FACE_MONOCHROME_SATURATION)
    out["skin_ita"] = out["ita_shift"] = out["skin_shift"] = None
    if not out["face_found"]:
        out["verdict"] = "no face"
        return out
    if child_emb is not None:
        out["sim_child"] = round(float(r.emb @ np.asarray(child_emb, dtype=np.float32)), 3)
    ita = skin_ita(g.image, getattr(r, "bbox", None))
    if ita is not None:
        out["skin_ita"] = round(ita, 1)
        if child_ita is not None:
            out["ita_shift"] = round(ita - float(child_ita), 1)
            if out["ita_shift"] <= -SKIN_SHIFT_LIMIT:
                out["skin_shift"] = "darker"
            elif out["ita_shift"] >= SKIN_SHIFT_LIMIT:
                out["skin_shift"] = "lighter"
    for slot, e in (parent_embs or {}).items():
        if e is not None:
            out[f"sim_{slot}"] = round(float(r.emb @ np.asarray(e, dtype=np.float32)), 3)
    if r.age is not None and g.appearance_age >= ADULT_AGE:
        out["age_error"] = round(float(r.age) - float(g.appearance_age), 1)
    if eth_checker is not None:
        out["eth_checker"] = eth_checker.kind
        if g.appearance_age >= ADULT_AGE:
            if eth_checker.needs_clip:
                if clip is None:
                    raise ValueError(f"{eth_checker.kind} needs clip= (ethcheck.ClipEmbedder)")
                emb = clip.images([g.image])[0]
            else:
                emb = r.emb
            out.update(eth_checker.judge(emb, out["asked_ethnicity"]))
    elif guard is not None:
        import faces
        est = faces.predict_demographics(r, guard, age=g.appearance_age)["ethnicity"]
        out["est_ethnicity"] = est
        asked = out["asked_ethnicity"]
        if est != "unknown" and asked not in ("unknown", "other", None):
            out["ethnicity_kept"] = est == asked
    out["verdict"] = identity_verdict(out["sim_child"], gap, cal)
    return out


def identity_verdict(sim_child: Optional[float], gap: float = 0.0,
                     calibration: Optional[core.Calibration] = None) -> str:
    """Identity only. "lost" = the output is no more like the child than a
    parent is (below the Phase 2 kin mean); otherwise "kept".
    Run 1 also had a "not aged" verdict (way above the real-ageing curve). It
    fired on faces that HAD aged but kept strong identity (bug L), so it's
    gone: ArcFace is age-blind, age is checked with est_age and by eye.
    `gap` is kept for the call signature; expected_sim is reported alongside."""
    cal = calibration or core.DEFAULT_CALIBRATION
    if sim_child is None:
        return "no child photo"
    return "lost" if sim_child < cal.kin_mean else "kept"
