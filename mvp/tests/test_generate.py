"""CPU-only tests for generate.py: prompt building, the FaceID embedding
layout, saving with AI labels, and scoring. The Stable Diffusion pipeline
itself needs a GPU and is checked in the Phase 3 notebook."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import core  # noqa: E402
import faces  # noqa: E402
import generate as gen  # noqa: E402


def unit(seed):
    v = np.random.default_rng(seed).normal(size=core.EMB_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def conditioning(age=8, gap=6, **ctx_kw):
    ctx = core.Context(current_age=age, elapsed_years=gap, **ctx_kw)
    fs = core.null_detect_faces({"child": unit(1), "mother": unit(2)})
    return core.build_conditioning(fs, ctx), ctx


# --- prompt -------------------------------------------------------------------

@pytest.mark.parametrize("age,gender,eth,expected", [
    (0, "female", "unknown", "a baby girl"),
    (1, "unknown", "east asian", "an East Asian baby"),
    (5, "male", "unknown", "a 5-year-old boy"),
    (8, "female", "south asian", "an 8-year-old South Asian girl"),
    (11, "unknown", "unknown", "an 11-year-old child"),
    (14, "female", "black", "a 14-year-old Black teenage girl"),
    (18, "male", "white", "an 18-year-old white young man"),
    (25, "unknown", "latino/hispanic", "a 25-year-old Hispanic young adult"),
    (45, "female", "other", "a 45-year-old woman"),
])
def test_subject_phrase(age, gender, eth, expected):
    assert gen.subject_phrase(age, gender, eth) == expected


def test_every_ethnicity_maps_without_slashes():
    for e in core.ETHNICITIES:
        assert e in gen.ETHNICITY_WORDS                     # nothing falls through
        assert "/" not in gen.subject_phrase(10, "female", e)


def test_prompt_uses_stated_demographics_and_appearance_age():
    cond, ctx = conditioning(age=8, gap=6, gender="female", ethnicity="east asian")
    pos, neg = gen.build_prompt(cond, ctx)
    assert f"{round(cond.target_age)}-year-old East Asian" in pos
    assert neg == gen.MINOR_NEGATIVE + gen.NEGATIVE_PROMPT     # target 14: keep adult features out
    for banned in ("document", "id card", "passport", "identification"):
        assert banned not in pos.lower()
    # the photo-based guard's guess never reaches the prompt
    cond2 = core.build_conditioning(core.null_detect_faces({"child": unit(1)}), core.Context(8, 6),
                                    predicted_demographics={"ethnicity": "white", "gender": "male"})
    pos2, _ = gen.build_prompt(cond2, core.Context(8, 6))
    assert "white" not in pos2 and " boy" not in pos2 and "14-year-old teenager," in pos2


def test_prompt_frames_head_and_shoulders():
    # run 1: "headshot" gave extreme close-ups with the chin cut off (bug K)
    cond, ctx = conditioning()
    pos, neg = gen.build_prompt(cond, ctx)
    assert "headshot" not in pos and "head and shoulders" in pos and "whole head" in pos
    for w in ("close-up", "cut off chin", "cropped head"):
        assert w in neg


def test_negative_targets_run2_quality_glitches():
    # bug U: copied scowls, bald patches, doll eyes, black-and-white faces
    for age in (3, 8, 15, 30):
        neg = gen.negative_prompt_for(age)
        for w in ("frowning", "scowling", "patchy hair", "bald patch", "glassy eyes", "monochrome"):
            assert w in neg


def test_colour_saturation_flags_black_and_white():
    from PIL import Image
    grey = Image.new("RGB", (64, 64), (120, 120, 120))
    skin = Image.new("RGB", (64, 64), (224, 172, 140))
    assert gen.colour_saturation(grey) < gen.MONOCHROME_SATURATION
    assert gen.colour_saturation(skin) > gen.MONOCHROME_SATURATION


@pytest.mark.parametrize("age,adult_words,toddler_words", [
    (3, False, False),      # a toddler may look like a toddler
    (5.9, False, False),
    (6, False, True),       # school age: not a toddler (bug S) ...
    (12.9, False, True),    # ... but no "adult, mature" pushing it younger
    (13, True, True),       # teens: neither adult (bug M) nor toddler
    (17.9, True, True),
    (18, False, False),     # adults: "child, teenager" out, but no stubble ban
    (40, False, False),
])
def test_age_band_negatives(age, adult_words, toddler_words):
    neg = gen.negative_prompt_for(age)
    assert neg.endswith(gen.NEGATIVE_PROMPT)
    assert ("stubble" in neg) == adult_words
    assert ("toddler" in neg) == toddler_words


def test_prompt_uses_ethnicity_inferred_from_parents():
    eth, src = core.resolve_ethnicity("unknown", ["east asian", "east asian"])
    cond, ctx = conditioning(age=6, gap=20, gender="male", ethnicity=eth, ethnicity_source=src)
    assert "26-year-old East Asian young man" in gen.build_prompt(cond, ctx)[0]
    assert gen.context_record(ctx)["ethnicity_source"] == "inferred from parents"


@pytest.mark.parametrize("stated,parents,expected", [
    ("south asian", ["east asian", "east asian"], ("south asian", "stated")),   # user wins
    ("unknown", ["east asian", "east asian"], ("east asian", "inferred from parents")),
    ("unknown", ["east asian", "white"], ("unknown", "unknown")),             # mixed: don't guess
    ("unknown", ["east asian"], ("unknown", "unknown")),                       # one parent isn't enough
    ("unknown", ["east asian", "unknown"], ("unknown", "unknown")),            # one unsure
    ("unknown", ["other", "other"], ("unknown", "unknown")),                   # "other" can't be prompted
    ("", [], ("unknown", "unknown")),
])
def test_resolve_ethnicity(stated, parents, expected):
    assert core.resolve_ethnicity(stated, parents) == expected


def test_structure_scale_follows_face_lock():
    assert gen.structure_scale_for(0.8) == 1.0
    assert gen.structure_scale_for(0.4) == 0.5
    assert gen.structure_scale_for(0.35) < gen.structure_scale_for(0.7)
    assert gen.structure_scale_for(2.0) == 1.0


@pytest.mark.parametrize("c,t,expected", [
    (2, 4, 0.51), (2, 10, 1.30), (10, 18, 0.55), (12, 14, 0.14),
    (20, 40, 0.0), (12, 32, 0.38), (10, 2, 1.30),
])
def test_growth_change_in_log_age_capped_at_18(c, t, expected):
    assert gen.growth_change(c, t) == pytest.approx(expected, abs=0.01)


def test_structure_drops_with_growth_bug_s():
    ip = 0.65
    # same face lock: a toddler going to 10 keeps far less structure than a 10-year-old going to 12
    toddler = gen.structure_scale_for(ip, 2, 10)
    older = gen.structure_scale_for(ip, 10, 12)
    assert toddler < 0.4 < 0.7 < older
    # adult to adult: no growth, base unchanged
    assert gen.structure_scale_for(ip, 25, 45) == gen.structure_scale_for(ip)
    # never below the floor (unless the lock itself is lower), never above the base
    assert gen.structure_scale_for(0.45, 1, 18) == gen.STRUCTURE_FLOOR
    assert gen.structure_scale_for(0.1, 1, 18) == gen.structure_scale_for(0.1)
    for c, t in [(1, 3), (3, 11), (8, 30), (15, 17)]:
        assert gen.structure_scale_for(ip, c, t) <= gen.structure_scale_for(ip)
    # bigger growth -> less structure
    assert gen.structure_scale_for(ip, 2, 4) > gen.structure_scale_for(ip, 2, 10) > gen.structure_scale_for(ip, 2, 16)


def test_faceid_growth_easing_is_off_after_phase6b():
    """Bug AL: the FaceID strength is the attention's lock, for any ages."""
    assert gen.FACEID_GROWTH_DECAY == 0.0
    for lock in (0.2, 0.44, 0.52, 0.634):
        for c, t in [(2, 10), (2, 16), (4, 17), (4, 18), (12, 14), (30, 50)]:
            assert gen.faceid_scale_for(lock, c, t) == round(lock, 3)


def test_faceid_growth_easing_still_works_if_turned_back_on(monkeypatch):
    """The old bug-S easing, kept behind the constant in case it's wanted again."""
    monkeypatch.setattr(gen, "FACEID_GROWTH_DECAY", 0.3)
    lock = 0.634                                     # FMSD-146-S, 2 -> 10 in the re-test
    assert 0.40 < gen.faceid_scale_for(lock, 2, 10) < 0.45
    assert gen.faceid_scale_for(0.5, 2, 16) == gen.FACEID_FLOOR        # floored
    assert gen.faceid_scale_for(0.2, 2, 16) == 0.2                     # never raised above the lock
    assert gen.faceid_scale_for(0.44, 30, 50) == 0.44                  # adults ageing: untouched
    for c in (2, 4, 7, 10):                                            # bug Y: no jump back at 18
        at17, at18, at25 = (gen.faceid_scale_for(0.47, c, t) for t in (17, 18, 25))
        assert at17 >= at18 == at25 < 0.47


def test_resolve_scales_attention_vs_fixed_baseline():
    cond, ctx = conditioning(age=2, gap=8)
    lock, fid, s = gen.resolve_scales(cond, ctx, needs_face_image=True)
    assert lock == pytest.approx(cond.ip_adapter_scale)                 # attention's value is recorded
    assert fid == gen.faceid_scale_for(lock, 2, cond.target_age) == round(lock, 3)  # no easing (Phase 6b)
    assert s == gen.structure_scale_for(lock, 2, cond.target_age)       # from the lock, not counted twice
    # fixed-0.6 baseline: no growth prior
    lock, fid, s = gen.resolve_scales(cond, ctx, ip_scale=0.6)
    assert lock == fid == 0.6 and s is None                              # SD1.5: no structure
    _, _, s = gen.resolve_scales(cond, ctx, structure_scale=0.5, needs_face_image=True)
    assert s == 0.5


def test_make_generator_rejects_unknown_model():
    with pytest.raises(ValueError, match="sdxl"):
        gen.make_generator("sd3")


def test_sdxl_refuses_to_run_without_child_crop():
    g = gen.SDXLGenerator.__new__(gen.SDXLGenerator)     # no GPU: the check comes before any model call
    cond, ctx = conditioning()
    with pytest.raises(ValueError, match="face_image"):
        g.generate(cond, ctx)


def test_real_clip_token_budget_all_subjects():
    """Every age x gender x ethnicity prompt (+ the longest negative) fits CLIP's 77."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    except Exception:
        pytest.skip("CLIP tokenizer not downloadable here")
    texts = [gen.MINOR_NEGATIVE + gen.NEGATIVE_PROMPT]
    for age in (1, 8, 15, 25, 60):
        for g in core.GENDERS:
            for e in core.ETHNICITIES:
                texts.append(gen.PROMPT_TEMPLATE.format(subject=gen.subject_phrase(age, g, e)))
    assert max(gen.check_token_budget(tok, *texts)) <= gen.CLIP_MAX_TOKENS


def test_prompt_follows_medical_adjusted_age():
    _, ctx = conditioning()
    fs = core.null_detect_faces({"child": unit(1)})
    slow = core.build_conditioning(fs, core.Context(8, 10, conditions=("growth hormone deficiency",)))
    plain = core.build_conditioning(fs, core.Context(8, 10))
    assert slow.target_age < plain.target_age
    assert f"{round(slow.target_age)}-year-old" in gen.build_prompt(slow, ctx)[0]


class WordTokenizer:
    """Stand-in for CLIP's tokenizer: one token per word or comma, plus start/end."""
    class _Out:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text):
        return self._Out([0] + text.replace(",", " ,").split() + [0])


def test_token_budget():
    tok = WordTokenizer()
    cond, ctx = conditioning(gender="male", ethnicity="southeast asian")
    counts = gen.check_token_budget(tok, *gen.build_prompt(cond, ctx))
    assert all(c <= gen.CLIP_MAX_TOKENS for c in counts)
    with pytest.raises(ValueError, match="77"):
        gen.check_token_budget(tok, "word " * 80)


# --- FaceID embedding layout -------------------------------------------------

def test_faceid_embeds_layout():
    e = unit(3) * 5
    x = gen.faceid_embeds(e)
    assert x.shape == (2, 1, 1, 512) and x.dtype == np.float32
    assert not x[0].any()                                  # negative (unconditional) = zeros, first
    assert np.isclose(np.linalg.norm(x[1]), 1.0)           # re-normalised
    assert np.allclose(x[1].reshape(-1), e / np.linalg.norm(e))


@pytest.mark.parametrize("bad", [np.zeros(512), np.full(512, np.nan), np.ones(128)])
def test_faceid_embeds_refuses_bad_input(bad):
    with pytest.raises(ValueError):
        gen.faceid_embeds(bad)


def test_conditioning_feeds_faceid():
    cond, _ = conditioning()
    assert gen.faceid_embeds(cond.face_embedding).shape == (2, 1, 1, 512)


# --- saving --------------------------------------------------------------------

def generated(image=None, gap=6.0, age=14.0, nsfw=False, ethnicity="unknown"):
    from PIL import Image
    return gen.Generated(image=image or Image.new("RGB", (64, 64), (120, 110, 100)),
                         prompt="p", negative_prompt="n", seed=7, ip_adapter_scale=0.6,
                         appearance_age=age, current_age=8.0, elapsed_years=gap,
                         steps=30, guidance_scale=7.0, nsfw_flagged=nsfw,
                         models={"base": "x"}, created_at="now",
                         context={"ethnicity": ethnicity, "ethnicity_source": "stated"})


def test_save_labels_and_never_overwrites(tmp_path):
    from PIL import Image
    g = generated()
    p1 = gen.save_generated(g, str(tmp_path), tag="case 01/../x")
    p2 = gen.save_generated(g, str(tmp_path), tag="case 01/../x")
    assert p1 != p2 and os.path.exists(p1) and os.path.exists(p2)
    name = os.path.basename(p1)
    assert "/" not in name and ".." not in name and "age14" in name and "seed7" in name
    with Image.open(p1) as im:
        assert im.text["ai_generated"] == "true"
        assert "Not a photograph" in im.text["Description"]
        assert json.loads(im.text["generation"])["seed"] == 7
    meta = json.load(open(p1[:-4] + ".json"))
    assert meta["label"] == gen.AI_LABEL and "image" not in meta


# --- scoring -------------------------------------------------------------------

class FakeEncoder:
    def __init__(self, emb, age=15.0):
        self.emb, self.age = emb, age

    def embed(self, img, allow_precropped_fallback=True):
        assert img.ndim == 3 and img.shape[2] == 3 and not allow_precropped_fallback
        if self.emb is None:
            return faces.FaceResult(None, "none")
        return faces.FaceResult(self.emb, "direct", gender="female", age=self.age)


def with_cos(c, cos, seed):
    o = unit(seed)
    o = o - (o @ c) * c
    o /= np.linalg.norm(o)
    return (cos * c + np.sqrt(1 - cos ** 2) * o).astype(np.float32)


def test_identity_verdict():
    cal = core.DEFAULT_CALIBRATION
    assert gen.identity_verdict(0.10, 5, cal) == "lost"        # below family level
    assert gen.identity_verdict(0.45, 5, cal) == "kept"
    assert gen.identity_verdict(0.90, 15, cal) == "kept"       # run 1 called this "not aged" (bug L)
    assert gen.identity_verdict(None, 5, cal) == "no child photo"


def test_score_generated():
    child, mum = unit(10), unit(11)
    out_emb = with_cos(child, 0.45, 12)
    s = gen.score_generated(FakeEncoder(out_emb), generated(gap=6), child, {"mother": mum, "father": None})
    assert s["face_found"] and s["verdict"] == "kept"
    assert s["age_error"] is None                           # target 14: the age guess isn't trusted on kids
    adult = gen.score_generated(FakeEncoder(out_emb, age=30.0), generated(age=26.0), child)
    assert adult["age_error"] == 4.0
    assert s["sim_child"] == pytest.approx(0.45, abs=1e-3)
    assert "sim_mother" in s and "sim_father" not in s
    assert s["expected_sim"] == round(core.DEFAULT_CALIBRATION.expected_self_similarity(6), 3)
    assert s["est_age"] == 15.0
    assert s["monochrome"] is False                         # warm grey-brown: still colour
    from PIL import Image
    bw = gen.score_generated(FakeEncoder(out_emb), generated(image=Image.new("RGB", (64, 64), (90, 90, 90))), child)
    assert bw["monochrome"] is True and bw["verdict"] == "kept"   # flagged, identity still judged

    none = gen.score_generated(FakeEncoder(None), generated(), child)
    assert not none["face_found"] and none["verdict"] == "no face"
    flagged = gen.score_generated(FakeEncoder(out_emb), generated(nsfw=True), child)
    assert flagged["verdict"] == "no face"                 # a blacked-out image never counts


class FakeClf:
    classes_ = np.array(["east asian", "white"])

    def __init__(self, p_white):
        self.p = p_white

    def predict_proba(self, X):
        return np.array([[1 - self.p, self.p]])


def test_score_checks_ethnicity_kept():
    child = unit(10)
    out_emb = with_cos(child, 0.45, 12)
    guard = faces.DemographicGuard(eth_clf=FakeClf(0.95), eth_threshold=0.8, eth_min_age=18)
    drift = gen.score_generated(FakeEncoder(out_emb), generated(age=26.0, ethnicity="east asian"),
                                child, guard=guard)
    assert drift["est_ethnicity"] == "white" and drift["ethnicity_kept"] is False   # bug N, caught
    kept = gen.score_generated(FakeEncoder(out_emb), generated(age=26.0, ethnicity="white"),
                               child, guard=guard)
    assert kept["ethnicity_kept"] is True
    kid = gen.score_generated(FakeEncoder(out_emb), generated(age=10.0, ethnicity="east asian"),
                              child, guard=guard)
    assert kid["est_ethnicity"] == "unknown" and kid["ethnicity_kept"] is None     # not judged under 18
    unsure = gen.score_generated(FakeEncoder(out_emb), generated(age=26.0, ethnicity="east asian"),
                                 child, guard=faces.DemographicGuard(FakeClf(0.6), 0.8, 18))
    assert unsure["ethnicity_kept"] is None


def test_vae_tiling_uses_the_vae_api():
    calls = []

    class VAE:
        def enable_tiling(self):
            calls.append("vae")

    class NewPipe:                     # newer diffusers: no pipe.enable_vae_tiling
        vae = VAE()

    gen.enable_vae_tiling(NewPipe())
    assert calls == ["vae"]

    class OldPipe:
        vae = None

        def enable_vae_tiling(self):
            calls.append("pipe")

    gen.enable_vae_tiling(OldPipe())
    assert calls == ["vae", "pipe"]
    with pytest.raises(RuntimeError):
        gen.enable_vae_tiling(type("P", (), {"vae": None})())


class _FakeTorch:
    class cuda:
        class OutOfMemoryError(Exception):
            pass
        emptied = 0

        @classmethod
        def empty_cache(cls):
            cls.emptied += 1

    @staticmethod
    def no_grad():
        import contextlib
        return contextlib.nullcontext()


def _fake_pipe(oom_untiled):
    log = []

    class VAE:
        config = type("C", (), {"scaling_factor": 0.5, "latents_mean": None, "latents_std": None})()
        tiling = False

        def enable_tiling(self):
            self.tiling = True
            log.append("tile on")

        def disable_tiling(self):
            self.tiling = False

        def decode(self, lat, return_dict=False):
            log.append(("decode", "tiled" if self.tiling else "whole", float(np.asarray(lat).ravel()[0])))
            if oom_untiled and not self.tiling:
                raise _FakeTorch.cuda.OutOfMemoryError()
            return ["pixels"]

    class Proc:
        def postprocess(self, x, output_type="pil"):
            return ["img"]

    pipe = type("P", (), {"vae": VAE(), "image_processor": Proc()})()
    return pipe, log


def test_decode_latents_whole_first_tiles_only_on_oom():
    # bug W: tiled decoding left a seam, so decode whole by default
    pipe, log = _fake_pipe(oom_untiled=False)
    img, tiled = gen.decode_latents(pipe, np.ones((1, 4, 2, 2)), _FakeTorch)
    assert img == "img" and not tiled and log == [("decode", "whole", 2.0)]   # 1 / scaling 0.5
    pipe, log = _fake_pipe(oom_untiled=True)
    img, tiled = gen.decode_latents(pipe, np.ones((1, 4, 2, 2)), _FakeTorch)
    assert tiled and [e[1] for e in log if e != "tile on"] == ["whole", "tiled"]
    assert not pipe.vae.tiling                                   # back to whole for the next image
    pipe, _ = _fake_pipe(oom_untiled=True)
    with pytest.raises(_FakeTorch.cuda.OutOfMemoryError):
        gen.decode_latents(pipe, np.ones((1, 4, 2, 2)), _FakeTorch, allow_tiled=False)


def test_skin_ita_orders_skin_tones_and_flags_a_shift():
    from PIL import Image
    light, mid, dark = (236, 200, 180), (198, 140, 105), (95, 60, 45)
    itas = [gen.skin_ita(Image.new("RGB", (64, 64), c)) for c in (light, mid, dark)]
    assert itas[0] > 41 > itas[1] > itas[2] and itas[2] < 10   # light > intermediate > brown/dark
    assert gen.skin_ita(Image.new("RGB", (64, 64), mid), bbox=(0, 0, 2, 2)) is None   # no usable face box
    # only the cheek band of the box counts: a dark hat and hair above it don't
    img = Image.new("RGB", (100, 100), mid)
    img.paste((20, 20, 20), (0, 0, 100, 40))
    assert gen.skin_ita(img, bbox=(0, 0, 100, 100)) == pytest.approx(itas[1], abs=0.5)

    child = unit(10)
    out_emb = with_cos(child, 0.45, 12)
    darker = gen.score_generated(FakeEncoder(out_emb), generated(image=Image.new("RGB", (64, 64), dark)),
                                 child, child_ita=itas[1])
    assert darker["skin_shift"] == "darker" and darker["ita_shift"] < -gen.SKIN_SHIFT_LIMIT
    same = gen.score_generated(FakeEncoder(out_emb), generated(image=Image.new("RGB", (64, 64), mid)),
                               child, child_ita=itas[1])
    assert same["skin_shift"] is None and abs(same["ita_shift"]) < 1
    lighter = gen.score_generated(FakeEncoder(out_emb), generated(image=Image.new("RGB", (64, 64), light)),
                                  child, child_ita=itas[2])
    assert lighter["skin_shift"] == "lighter"                # whitewashing of tone, caught too
    no_child = gen.score_generated(FakeEncoder(out_emb), generated(), child)
    assert no_child["skin_ita"] is not None and no_child["ita_shift"] is None


def test_negative_keeps_hats_out_again():
    assert "hat," in gen.NEGATIVE_PROMPT                     # run 2b: an input's hat carried over


def test_stated_skin_tone_goes_in_the_prompt():
    # Phase 4: the tone goes BEFORE the ethnicity word, or "Black" wins (bug X)
    assert gen.subject_phrase(21, "male", "black", "light brown") == \
        "a 21-year-old light-brown-skinned Black young man"
    assert gen.subject_phrase(14, "male", "black", "light") == "a 14-year-old light-skinned Black teenage boy"
    assert gen.subject_phrase(1, "female", "white", "fair") == "a fair-skinned white baby girl"
    assert gen.subject_phrase(8, "female", "unknown", "deep brown") == "an 8-year-old deep-brown-skinned girl"
    assert gen.subject_phrase(21, "male", "black", "purple") == "a 21-year-old Black young man"   # unknown word ignored
    cond, ctx = conditioning(ethnicity="south asian", gender="female", skin_tone="light brown")
    pos, _ = gen.build_prompt(cond, ctx)
    alt = gen.prompt_without_ethnicity(cond, ctx)
    assert "South Asian" in pos and "South Asian" not in alt
    assert "light-brown-skinned South Asian" in pos and "light-brown-skinned" in alt
    assert gen.context_record(ctx)["skin_tone"] == "light brown"


def test_adult_negative_is_on_by_default_and_adult_only():
    # bug Y, fix-check 2: on by default for 18+, can still be turned off
    assert gen.negative_prompt_for(24).startswith("child, teenager, baby face")
    assert gen.negative_prompt_for(18) == gen.ADULT_NEGATIVE + gen.NEGATIVE_PROMPT
    assert gen.negative_prompt_for(24, adult_negative=False) == gen.NEGATIVE_PROMPT
    assert gen.negative_prompt_for(16) == gen.MINOR_NEGATIVE + gen.NEGATIVE_PROMPT
    assert gen.negative_prompt_for(4) == gen.NEGATIVE_PROMPT


def test_real_clip_token_budget_with_skin_tones():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    except Exception:
        pytest.skip("CLIP tokenizer not downloadable here")
    texts = [gen.ADULT_NEGATIVE + gen.NEGATIVE_PROMPT]
    for age in (8, 15, 25):
        for e in core.ETHNICITIES:
            for t in gen.SKIN_TONES:
                texts.append(gen.PROMPT_TEMPLATE.format(subject=gen.subject_phrase(age, "female", e, t)))
    assert max(gen.check_token_budget(tok, *texts)) <= gen.CLIP_MAX_TOKENS


class _Enc:
    """Fake SDXL encode_prompt: the embedding is a number derived from the prompt."""
    def __init__(self):
        self.calls = []

    def encode_prompt(self, prompt, device, num_images_per_prompt, do_classifier_free_guidance, negative_prompt):
        self.calls.append(prompt)
        v = np.full((1, 3), float(len(prompt)))
        return v, np.zeros((1, 3)), v[:, :2], np.zeros((1, 2))


def test_blend_prompt_embeds_mixes_with_and_without_the_word():
    pipe = _Enc()
    out = gen.blend_prompt_embeds(pipe, "a" * 10, "a" * 4, "neg", 0.5, "cpu")
    assert pipe.calls == ["a" * 10, "a" * 4]
    assert np.allclose(out["prompt_embeds"], 7.0) and np.allclose(out["pooled_prompt_embeds"], 7.0)
    assert set(out) == {"prompt_embeds", "pooled_prompt_embeds", "negative_prompt_embeds",
                        "negative_pooled_prompt_embeds"}


def test_ethnicity_weight_is_checked_before_any_model_call():
    g = gen.SDXLGenerator.__new__(gen.SDXLGenerator)
    g.check_tokens = lambda *t: None
    cond, ctx = conditioning(ethnicity="black")
    with pytest.raises(ValueError, match="between 0 and 1"):
        g.generate(cond, ctx, face_image=object(), ethnicity_weight=1.5)
    with pytest.raises(ValueError, match="prompt="):
        g.generate(cond, ctx, face_image=object(), ethnicity_weight=0.5, prompt="x")


# --- bug AH: grey faces and black-and-white inputs ------------------------------

def test_face_only_check_catches_a_grey_face_on_a_warm_backdrop():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (100, 100), (170, 110, 60))          # warm brown backdrop
    ImageDraw.Draw(img).rectangle([30, 30, 70, 70], fill=(128, 128, 128))   # grey face
    assert gen.colour_saturation(img) > gen.MONOCHROME_SATURATION           # whole image: missed
    assert core.face_saturation(img, (30, 30, 70, 70)) < gen.FACE_MONOCHROME_SATURATION
    child, out_emb = unit(1), unit(1)

    class BoxEncoder(FakeEncoder):
        def embed(self, img, allow_precropped_fallback=True):
            r = super().embed(img, allow_precropped_fallback)
            r.bbox = (30, 30, 70, 70)
            return r
    s = gen.score_generated(BoxEncoder(out_emb), generated(image=img), child)
    assert s["monochrome"] is True and s["face_saturation"] < 0.05


def test_pale_colour_skin_is_not_called_grey():
    from PIL import Image
    pale = Image.new("RGB", (64, 64), (236, 222, 214))   # very fair skin, sat ~0.09
    assert not core.is_greyscale_photo(pale)
    assert core.face_saturation(pale) > gen.FACE_MONOCHROME_SATURATION
    assert core.is_greyscale_photo(pale.convert("L").convert("RGB"))


def test_grey_input_prompt_asks_for_colour_and_stays_in_budget():
    ctx = core.Context(current_age=5, elapsed_years=10, gender="female", ethnicity="white",
                       grey_input=True)
    plain = core.Context(current_age=5, elapsed_years=10, gender="female", ethnicity="white")

    class C:
        target_age = 15
    pos, neg = gen.build_prompt(C, ctx)
    pos0, neg0 = gen.build_prompt(C, plain)
    assert pos.startswith("full colour ") and "skin colour" in pos and "sepia" in neg
    assert "rim light" not in neg and "rim light" in neg0 and "sepia" not in neg0
    assert len(neg.split(",")) == len(neg0.split(","))   # one word swapped in, one out
    assert gen.prompt_without_ethnicity(C, ctx).startswith("full colour ")


def test_real_clip_token_budget_for_black_and_white_inputs():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    except Exception:
        pytest.skip("CLIP tokenizer not downloadable here")
    texts = []
    for age in (1, 4, 8, 15, 25, 60):
        for e in core.ETHNICITIES:
            for t in gen.SKIN_TONES:
                ctx = core.Context(current_age=1, elapsed_years=0, gender="female", ethnicity=e,
                                   skin_tone=t, grey_input=True)

                class C:
                    target_age = age
                texts += list(gen.build_prompt(C, ctx))
    assert max(gen.check_token_budget(tok, *texts)) <= gen.CLIP_MAX_TOKENS
