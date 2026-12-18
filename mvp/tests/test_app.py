"""Phase 5 app logic with FakeBackend: no GPU, no models, no real photos.
The Gradio UI test is skipped if gradio isn't installed."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import app  # noqa: E402
import backend as be  # noqa: E402
import core  # noqa: E402


@pytest.fixture
def fake():
    return be.FakeBackend(size=128)


def case(**kw):
    base = dict(case_id="CASE-0412", child=app.sample_face("child"), current_age=7, years=8,
                authorised=True)
    base.update(kw)
    return app.CaseInput(**base)


def family(**kw):
    return case(mother=app.sample_face("mother"), father=app.sample_face("father"),
                mother_childhood=app.sample_face("mother_childhood"),
                father_childhood=app.sample_face("father_childhood"), **kw)


# --- inputs -------------------------------------------------------------------

@pytest.mark.parametrize("cid", ["CASE-0412", "mc_2019_07", "A12"])
def test_case_id_ok(cid):
    assert app.validate_case_id(f"  {cid} ") == cid


@pytest.mark.parametrize("cid", ["", None, "Priya Sharma", "PriyaSharma", "ab", "x" * 40 + "1",
                                 "case/../1", "<b>1</b>"])
def test_case_id_rejects_names_and_junk(cid):
    with pytest.raises(ValueError):
        app.validate_case_id(cid)


def test_resolve_elapsed_both_modes():
    assert app.resolve_elapsed(7, "years", 8, None) == 8
    assert app.resolve_elapsed(7, "target", None, 19) == 12
    for args in [(None, "years", 8, None), (7, "target", None, 5), (7, "years", -1, None),
                 (7, "target", None, None)]:
        with pytest.raises(ValueError):
            app.resolve_elapsed(*args)


def test_missing_child_photo_is_refused(fake, tmp_path):
    with pytest.raises(ValueError, match="child is required"):
        app.run_case(fake, case(child=None), str(tmp_path))


# --- the backend contract -----------------------------------------------------

def test_backends_satisfy_protocol(fake):
    assert isinstance(fake, be.Backend)
    assert isinstance(be.RealBackend(), be.Backend)   # lazy: no models loaded here


def test_fake_encode_is_deterministic_and_kin_like(fake):
    photos = {"child": app.sample_face("child"), "mother": app.sample_face("mother")}
    a, b = fake.encode(photos), fake.encode(photos)
    np.testing.assert_array_equal(a.faces["mother"].emb, b.faces["mother"].emb)
    assert a.faces["father"].emb is None and not a.faces["father"].provided
    cos = float(a.faces["child"].emb @ a.faces["mother"].emb)
    assert -0.1 < cos < 0.5          # roughly family-level, not same-person
    with pytest.raises(ValueError):
        fake.encode({"uncle": app.sample_face("child")})


# --- the pipeline -------------------------------------------------------------

def test_four_outputs_labelled_scored_saved(fake, tmp_path):
    res = app.run_case(fake, family(), str(tmp_path))
    assert len(res.scenarios) == app.N_OUTPUTS == 4
    assert res.scenarios[0].title.startswith("Scenario 1: most likely")
    assert len({r.cond.target_age for r in res.scenarios}) > 1        # they actually differ
    for r in res.scenarios:
        assert os.path.exists(r.path)
        assert r.scores["sim_child"] is not None
        assert "sim_mother" in r.scores and "sim_father" in r.scores
        assert "verdict" in r.scores
        assert r.image.size[1] > 128                                  # label strip added
    # the four attention groups are all live and sum to 1
    assert set(res.nominal.attention) == set(app.GROUPS)
    assert sum(res.nominal.attention.values()) == pytest.approx(1.0)
    assert core.IP_SCALE_MIN <= res.nominal.ip_adapter_scale <= core.IP_SCALE_MAX


def test_every_saved_file_carries_the_ai_label(fake, tmp_path):
    from PIL import Image

    res = app.run_case(fake, family(), str(tmp_path))
    for f in res.files:
        if f.endswith(".png"):
            im = Image.open(f)
            assert im.text["ai_generated"] == "true"
            assert im.text["Description"] == be.AI_LABEL
            assert be.AI_LABEL in im.text["generation"]
        else:
            with open(f) as fh:
                assert json.load(fh)["label"] == be.AI_LABEL
    assert any(f.endswith("_summary.json") for f in res.files)
    # nothing in the output names is anything but the case ID
    assert all(os.path.basename(f).startswith("CASE-0412_") for f in res.files)


def test_saved_files_never_contain_embeddings(fake, tmp_path):
    res = app.run_case(fake, family(), str(tmp_path))
    for f in res.files:
        if f.endswith(".json"):
            with open(f) as fh:
                assert "_out_emb" not in fh.read()


def test_child_only_masks_parents(fake, tmp_path):
    res = app.run_case(fake, case(), str(tmp_path))
    assert set(res.nominal.attention) == {"child", "context"}
    assert res.nominal.heritability == {"mother": 0.0, "father": 0.0}
    html = app.attention_html(res)
    assert html.count(">off<") == 2 and "no parent photos" in html


def test_longer_gap_loosens_face_lock(fake, tmp_path):
    short = app.run_case(fake, family(years=2), str(tmp_path / "a"))
    long_ = app.run_case(fake, family(years=20), str(tmp_path / "b"))
    assert long_.nominal.ip_adapter_scale < short.nominal.ip_adapter_scale
    assert long_.nominal.attention["context"] > short.nominal.attention["context"]


def test_same_inputs_same_outputs(fake, tmp_path):
    a = app.run_case(fake, family(seed=3), str(tmp_path / "a"))
    b = app.run_case(fake, family(seed=3), str(tmp_path / "b"))
    assert app.score_rows(a) == app.score_rows(b)
    c = app.run_case(fake, family(seed=4), str(tmp_path / "c"))
    assert app.score_rows(c) != app.score_rows(a)


def test_medical_condition_and_unknown_condition_warning(fake, tmp_path):
    slow = app.run_case(fake, family(conditions=("growth hormone deficiency",)), str(tmp_path / "a"))
    assert slow.nominal.target_age < 7 + 8
    odd = app.run_case(fake, family(conditions=("made-up syndrome",)), str(tmp_path / "b"))
    assert any("made-up syndrome" in w for w in odd.warnings)


@pytest.mark.parametrize("raw, want", [(None, 0), ("", 0), ("  ", 0), (0, 0), (42, 42),
                                       (7.0, 7), ("12", 12), (999_999, 999_999)])
def test_validate_seed_accepts(raw, want):
    assert app.validate_seed(raw) == want


@pytest.mark.parametrize("raw", [-1, -0.5, 3.7, 1_000_000, 2 ** 64, "abc", float("nan"), float("inf")])
def test_validate_seed_rejects(raw):
    with pytest.raises(ValueError, match="Seed must be a whole number"):
        app.validate_seed(raw)


def test_negative_seed_is_a_plain_message_not_a_crash(fake, tmp_path):
    with pytest.raises(ValueError, match="Seed must be a whole number"):
        app.run_case(fake, case(seed=-1), str(tmp_path))


def test_blank_seed_runs_as_seed_zero(fake, tmp_path):
    a = app.run_case(fake, case(seed=None), str(tmp_path / "a"))
    b = app.run_case(fake, case(seed=0), str(tmp_path / "b"))
    assert [s.scenario.seed for s in a.scenarios] == [s.scenario.seed for s in b.scenarios]


def test_stated_skin_tone_reaches_the_generator_and_the_record(fake, tmp_path):
    seen = []
    real_generate = fake.generate
    fake.generate = lambda cond, ctx, seed: seen.append(ctx.skin_tone) or real_generate(cond, ctx, seed)
    audit = app.grd.AuditLog(str(tmp_path / "audit.jsonl"))
    res = app.run_case(fake, case(skin_tone="Light Brown"), str(tmp_path / "out"), audit=audit)
    assert seen == ["light brown"] * app.N_OUTPUTS
    summary = json.load(open([f for f in res.files if f.endswith("_summary.json")][0]))
    assert summary["inputs"]["skin_tone"] == "light brown"


def test_skin_tone_defaults_to_unknown_and_rejects_made_up_values(fake, tmp_path):
    res = app.run_case(fake, case(), str(tmp_path / "a"))
    assert res.ctx.skin_tone == "unknown"
    with pytest.raises(ValueError, match="Skin tone should be one of"):
        app.run_case(fake, case(skin_tone="olive"), str(tmp_path / "b"))


def test_skin_tone_is_said_in_the_prompt_never_guessed():
    import generate as gen
    ctx = app.core.Context(current_age=4, elapsed_years=14, ethnicity="south asian",
                           gender="female", skin_tone="light")
    assert gen.subject_phrase(18, "female", "south asian", ctx.skin_tone) == "an 18-year-old light-skinned South Asian young woman"
    assert "skin" not in gen.subject_phrase(18, "female", "south asian")
    assert gen.SKIN_TONES == app.core.SKIN_TONES


def test_target_age_mode(fake, tmp_path):
    res = app.run_case(fake, family(mode="target", years=None, target_age=17), str(tmp_path))
    assert res.ctx.elapsed_years == 10


def test_no_face_found_is_reported_not_guessed(tmp_path):
    class NoFaceInMum(be.FakeBackend):
        def encode(self, photos, current_age=None):
            enc = super().encode(photos, current_age)
            enc.faces["mother"] = be.FaceInfo(None, provided=True, warnings=["no face detected"])
            return enc

    res = app.run_case(NoFaceInMum(size=96), family(), str(tmp_path))
    assert res.slot_status["mother"] == "no face found"
    assert any("Mother photo: no face found" in w for w in res.warnings)


def test_all_photos_faceless_gives_friendly_error(tmp_path):
    class Blind(be.FakeBackend):
        def encode(self, photos, current_age=None):
            enc = super().encode(photos, current_age)
            for f in enc.faces.values():
                f.emb = None
            return enc

    with pytest.raises(ValueError, match="No face could be found"):
        app.run_case(Blind(size=96), family(), str(tmp_path))


def test_stated_vs_photo_warning_surfaces(tmp_path):
    class Guarded(be.FakeBackend):
        def encode(self, photos, current_age=None):
            enc = super().encode(photos, current_age)
            enc.predicted_demographics = {"ethnicity": "east asian", "gender": "unknown"}
            return enc

    res = app.run_case(Guarded(size=96), family(ethnicity="white"), str(tmp_path))
    assert any("disagrees with photo-based prediction" in w for w in res.warnings)


def test_scenario_names_describe_the_change():
    base = core.Scenario(0, 1, 0.6, 0.4, 1.0, 8.0, 15.0, 0.6)
    assert app.scenario_text(0, base, base)[0] == "Scenario 1: most likely"
    mum = core.Scenario(1, 2, 0.8, 0.2, 1.1, 8.8, 15.8, 0.6)
    t, sub = app.scenario_text(1, mum, base)
    assert "mum's side" in t and "faster" in t and "80%" in sub
    same = core.Scenario(2, 3, 0.61, 0.39, 1.0, 8.0, 15.0, 0.6)
    assert app.scenario_text(2, same, base)[0].endswith("small variation")


def test_rendering_escapes_warnings(fake, tmp_path):
    res = app.run_case(fake, family(), str(tmp_path))
    res.warnings.append("<script>alert(1)</script>")
    html = app.attention_html(res)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert len(app.score_rows(res)) == 4 and len(app.score_rows(res)[0]) == len(app.SCORE_HEADERS)


def test_stamp_label_adds_visible_strip():
    from PIL import Image

    img = Image.new("RGB", (200, 200), (128, 128, 128))
    out = be.stamp_label(img, title="Case X")
    assert out.size[0] == 200 and out.size[1] > 200
    strip = np.asarray(out)[200:]
    assert (strip > 200).any()           # some light text drawn on the dark strip


def test_real_backend_score_needs_its_own_output():
    with pytest.raises(ValueError):
        be.RealBackend().score(be.Output(None, {}), None, {}, 5)


def test_real_backend_wires_through_injected_models(tmp_path):
    """RealBackend with stand-in encoder/generator: checks the exact calls it
    makes, so a change in faces/generate shows up here first."""
    from PIL import Image

    calls = []

    class Res:
        def __init__(self, emb):
            self.emb, self.warnings, self.age, self.gender, self.path_used = emb, [], 7.0, "female", "direct"

    class Enc:
        def embed(self, img, allow_precropped_fallback=True):
            calls.append(("embed", allow_precropped_fallback))
            v = np.random.default_rng(int(img.sum()) % 1000).normal(size=core.EMB_DIM)
            return Res((v / np.linalg.norm(v)).astype(np.float32))

    class G:
        nsfw_flagged = False

        def __init__(self, cond, ctx, seed):
            self.image = Image.new("RGB", (64, 64))
            self.seed, self.elapsed_years = seed, ctx.elapsed_years

        def metadata(self):
            return {"seed": self.seed}

    class Gen:
        def generate(self, cond, ctx, seed=0, steps=30, guidance_scale=7.0):
            calls.append(("generate", seed, steps))
            return G(cond, ctx, seed)

    class SDXLGen(Gen):
        needs_face_image = True

        def generate(self, cond, ctx, seed=0, steps=30, guidance_scale=None, face_image=None):
            calls.append(("face_image", face_image is not None))
            return super().generate(cond, ctx, seed, steps, guidance_scale)

    class EncWithCrop(Enc):
        def aligned_face(self, img, size=224):
            calls.append(("aligned_face",))
            return Image.new("RGB", (size, size))

    def fake_score(enc, g, c, p, cal, guard=None):
        calls.append(("score", guard))
        return {"sim_child": 0.5, "verdict": "kept", "expected_sim": 0.4}

    orig = be._generate.score_generated
    be._generate.score_generated = fake_score
    try:
        res = app.run_case(be.RealBackend(encoder=Enc(), generator=Gen(), steps=5),
                           family(), str(tmp_path / "sd15"))
        assert ("embed", False) in calls                   # no precropped fallback for uploads
        assert sum(c[0] == "generate" for c in calls) == 4
        assert all(c[2] == 5 for c in calls if c[0] == "generate")
        assert res.scenarios[0].scores["verdict"] == "kept"
        assert ("aligned_face",) not in calls              # SD1.5 doesn't need the crop

        calls.clear()
        app.run_case(be.RealBackend(encoder=EncWithCrop(), generator=SDXLGen()),
                     family(), str(tmp_path / "sdxl"))
        assert calls.count(("aligned_face",)) == 1         # child only, once
        assert calls.count(("face_image", True)) == 4
    finally:
        be._generate.score_generated = orig


def test_real_backend_defaults_to_sdxl_via_make_generator():
    seen = {}
    orig = be._generate.make_generator
    be._generate.make_generator = lambda model, **kw: seen.update(model=model, **kw) or object()
    try:
        be.RealBackend(generator_kwargs={"offload": True}).generator
    finally:
        be._generate.make_generator = orig
    assert seen == {"model": "sdxl", "offload": True}


# --- the Gradio app -----------------------------------------------------------

def test_gradio_app_builds(fake, tmp_path):
    pytest.importorskip("gradio")
    demo = app.build_app(fake, out_root=str(tmp_path))
    assert demo is not None


def test_launch_refuses_open_public_link(fake):
    with pytest.raises(ValueError, match="password"):
        app.launch(fake, share=True)


# --- bugs AH and AK (demo rehearsal, 18 Dec) ----------------------------------

def test_black_and_white_child_photo_asks_for_colour(fake, tmp_path):
    seen = []
    real_generate = fake.generate
    fake.generate = lambda cond, ctx, seed: seen.append(ctx.grey_input) or real_generate(cond, ctx, seed)
    grey_child = app.sample_face("child").convert("L").convert("RGB")
    res = app.run_case(fake, case(child=grey_child, ethnicity="white"), str(tmp_path / "g"))
    assert seen == [True] * app.N_OUTPUTS
    assert app.GREY_PHOTO_WARNING in res.warnings
    colour = app.run_case(fake, case(ethnicity="white"), str(tmp_path / "c"))
    assert not colour.ctx.grey_input and app.GREY_PHOTO_WARNING not in colour.warnings


def test_blank_ethnicity_warns_and_stated_does_not(fake, tmp_path):
    blank = app.run_case(fake, case(), str(tmp_path / "a"))
    assert app.UNKNOWN_ETHNICITY_WARNING in blank.warnings
    stated = app.run_case(fake, case(ethnicity="white"), str(tmp_path / "b"))
    assert app.UNKNOWN_ETHNICITY_WARNING not in stated.warnings
    assert "fine" not in app.ETHNICITY_HINT          # the old hint said blank was fine


def test_grey_output_gets_a_warning(fake, tmp_path):
    real_score = fake.score
    fake.score = lambda out, c, p, e: {**real_score(out, c, p, e), "monochrome": True}
    res = app.run_case(fake, case(ethnicity="white"), str(tmp_path))
    assert sum("came out black and white" in w for w in res.warnings) == app.N_OUTPUTS
