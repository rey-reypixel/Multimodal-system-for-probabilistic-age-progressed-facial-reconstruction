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
    assert neg == gen.NEGATIVE_PROMPT
    for banned in ("document", "id card", "passport", "identification"):
        assert banned not in pos.lower()
    # the photo-based guard's guess never reaches the prompt
    cond2 = core.build_conditioning(core.null_detect_faces({"child": unit(1)}), core.Context(8, 6),
                                    predicted_demographics={"ethnicity": "white", "gender": "male"})
    pos2, _ = gen.build_prompt(cond2, core.Context(8, 6))
    assert "white" not in pos2 and " boy" not in pos2 and "14-year-old teenager," in pos2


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

def generated(image=None, gap=6.0, age=14.0, nsfw=False):
    from PIL import Image
    return gen.Generated(image=image or Image.new("RGB", (64, 64), (120, 110, 100)),
                         prompt="p", negative_prompt="n", seed=7, ip_adapter_scale=0.6,
                         appearance_age=age, current_age=8.0, elapsed_years=gap,
                         steps=30, guidance_scale=7.0, nsfw_flagged=nsfw,
                         models={"base": "x"}, created_at="now")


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
    assert gen.identity_verdict(0.10, 5, cal) == "identity lost"       # below family level
    assert gen.identity_verdict(0.45, 5, cal) == "ok"
    assert gen.identity_verdict(0.90, 15, cal) == "not aged"           # barely changed
    assert gen.identity_verdict(None, 5, cal) == "no child photo"


def test_score_generated():
    child, mum = unit(10), unit(11)
    out_emb = with_cos(child, 0.45, 12)
    s = gen.score_generated(FakeEncoder(out_emb), generated(gap=6), child, {"mother": mum, "father": None})
    assert s["face_found"] and s["verdict"] == "ok"
    assert s["sim_child"] == pytest.approx(0.45, abs=1e-3)
    assert "sim_mother" in s and "sim_father" not in s
    assert s["expected_sim"] == round(core.DEFAULT_CALIBRATION.expected_self_similarity(6), 3)
    assert s["est_age"] == 15.0

    none = gen.score_generated(FakeEncoder(None), generated(), child)
    assert not none["face_found"] and none["verdict"] == "no face"
    flagged = gen.score_generated(FakeEncoder(out_emb), generated(nsfw=True), child)
    assert flagged["verdict"] == "no face"                 # a blacked-out image never counts
