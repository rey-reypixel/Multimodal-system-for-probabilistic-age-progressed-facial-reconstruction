"""Phase 7 guardrails: no GPU, no models, no real photos (drawn samples and
synthetic arrays only; never TSKinFace)."""
import io
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import app  # noqa: E402
import backend as be  # noqa: E402
import core  # noqa: E402
import faces  # noqa: E402
import generate as gen  # noqa: E402
import guardrails as grd  # noqa: E402

CONDITIONS = [c for c in core.MEDICAL_MODIFIERS if c != "none"]


@pytest.fixture
def fake():
    return be.FakeBackend(size=128)


def family(**kw):
    base = dict(case_id="CASE-0412", child=app.sample_face("child"), current_age=7, years=8,
                mother=app.sample_face("mother"), father=app.sample_face("father"),
                mother_childhood=app.sample_face("mother_childhood"),
                father_childhood=app.sample_face("father_childhood"), authorised=True)
    base.update(kw)
    return app.CaseInput(**base)


def noise_image(w=200, h=160, seed=0):
    from PIL import Image
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


# --- 1. access: authorised use, password, audit log -----------------------------

def test_authorised_use_box_is_required(fake, tmp_path):
    with pytest.raises(ValueError, match="authorised-use"):
        app.run_case(fake, family(authorised=False), str(tmp_path))
    assert not os.listdir(tmp_path)               # refused before anything was made


def test_password_is_optional_locally_required_for_share():
    assert app.check_auth(None) is None
    assert app.check_auth(("demo", "long-enough")) == ("demo", "long-enough")
    with pytest.raises(ValueError, match="password"):
        app.check_auth(None, share=True)
    for bad in [("demo", "short"), ("demo", ""), ("demo",), "password1"]:
        with pytest.raises(ValueError):
            app.check_auth(bad)


def test_main_turns_on_login_with_password_alone(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(app, "launch", lambda bk, **kw: seen.update(kw))
    app.main(["--password", "s3cret-pass", "--audit-log", str(tmp_path / "a.jsonl")])
    assert seen["auth"] == ("demo", "s3cret-pass") and seen["share"] is False
    assert seen["out_dir"] is None and seen["keep_days"] is None
    seen.clear()
    monkeypatch.delenv("DEMO_PASSWORD", raising=False)
    app.main(["--audit-log", str(tmp_path / "a.jsonl")])
    assert seen["auth"] is None                   # optional: off unless asked for
    with pytest.raises(SystemExit):
        app.main(["--keep-days", "3"])            # retention needs a folder to keep


def test_audit_log_records_hashes_only(fake, tmp_path):
    log = grd.AuditLog(str(tmp_path / "audit" / "audit.jsonl"))
    inp = family(seed=5, conditions=("growth hormone deficiency",))
    res = app.run_case(fake, inp, str(tmp_path / "out"), audit=log, operator="alice")
    recs = log.records()
    assert len(recs) == 1 and res.audit_entry == recs[0]
    r = recs[0]
    assert set(r) == set(grd.AUDIT_FIELDS) | {"prev"}
    assert r["case_id"] == "CASE-0412" and r["seed"] == 5 and r["n_outputs"] == 4
    assert r["time"].endswith("+00:00")
    assert len(r["scenario_seeds"]) == 4
    assert r["inputs"]["child"] == grd.hash_image(inp.child)
    assert all(grd.HASH_HEX.match(h) for h in r["inputs"].values() if h)
    assert r["operator"] == grd.sha256_hex(b"alice")
    raw = open(log.path).read()
    for secret in ("alice", "growth hormone", "PNG", "base64"):
        assert secret not in raw
    assert len(raw) < 3000                        # a line of hashes, not an image
    # the watermark tags lead from a found image back to this run
    with open(res.files[-1]) as fh:
        summary = json.load(fh)
    assert [o["watermark_tag"] for o in summary["outputs"]] == r["watermark_tags"][:4]


def test_audit_log_is_append_only_and_tamper_evident(tmp_path):
    log = grd.AuditLog(str(tmp_path / "audit.jsonl"))
    for i in range(3):
        log.append(grd.audit_record(f"CASE-{i:04d}", i, {"child": noise_image(seed=i)}, {"age": i},
                                    "fake", True, [i], ["0000abcd"]))
    assert log.verify() and len(log.records()) == 3
    assert not any(hasattr(log, m) for m in ("delete", "clear", "rewrite", "truncate"))
    # editing a past line breaks the chain
    lines = open(log.path).read().splitlines()
    lines[1] = lines[1].replace("CASE-0001", "CASE-9999")
    open(log.path, "w").write("\n".join(lines) + "\n")
    assert not log.verify()
    # so does deleting one
    lines = open(log.path).read().splitlines()
    open(log.path, "w").write("\n".join([lines[0], lines[2]]) + "\n")
    assert not log.verify()


def test_audit_log_refuses_raw_data_and_extra_fields(tmp_path):
    log = grd.AuditLog(str(tmp_path / "audit.jsonl"))
    rec = grd.audit_record("CASE-0001", 0, {"child": noise_image()}, {}, "fake", True, [0], [])
    with pytest.raises(ValueError, match="only take"):
        log.append(dict(rec, child_name="Priya"))
    with pytest.raises(ValueError, match="raw data"):
        log.append(dict(rec, inputs=np.zeros(3)))
    with pytest.raises(ValueError, match="SHA-256"):
        log.append(dict(rec, inputs={"child": "not-a-hash"}))
    with pytest.raises(ValueError, match="Drive"):
        grd.AuditLog("/content/drive/MyDrive/audit.jsonl")


# --- 2. invisible watermark -----------------------------------------------------

def test_watermark_round_trip_and_invisible():
    img = app.sample_face("child")
    marked = grd.embed_watermark(img, "c0ffee42")
    r = grd.detect_watermark(marked)
    assert r.found and r.tag == "c0ffee42" and r.magic_bits == 32 and r.confidence > 0.9
    a, b = np.asarray(img.convert("RGB"), float), np.asarray(marked, float)
    psnr = 10 * np.log10(255 ** 2 / ((a - b) ** 2).mean())
    assert psnr > 38 and np.abs(a - b).max() <= 12


def test_unmarked_images_are_not_detected():
    for seed in range(20):
        assert not grd.detect_watermark(noise_image(128, 128, seed)).found
    assert not grd.detect_watermark(app.sample_face("mother")).found
    assert not grd.detect_watermark(noise_image(6, 6)).found          # too small to hold one


def test_watermark_survives_label_strip_jpeg_and_black_images():
    from PIL import Image

    for img in (noise_image(301, 257), Image.new("RGB", (160, 160))):   # odd sizes, all-black
        marked = grd.embed_watermark(img, "0badf00d")
        assert grd.detect_watermark(be.stamp_label(marked, title="Case X")).tag == "0badf00d"
        w, h = marked.size
        labelled = be.stamp_label(marked)
        assert grd.detect_watermark(labelled.crop((0, 0, w, h))).tag == "0badf00d"   # strip cut off
        buf = io.BytesIO()
        marked.save(buf, "JPEG", quality=85)
        assert grd.detect_watermark(Image.open(buf)).tag == "0badf00d"


def test_every_saved_png_is_watermarked_and_still_labelled(fake, tmp_path):
    from PIL import Image

    res = app.run_case(fake, family(), str(tmp_path))
    pngs = [f for f in res.files if f.endswith(".png")]
    assert len(pngs) == 5                                    # four scenarios + the sheet
    tags = set()
    for f in pngs:
        im = Image.open(f)
        r = grd.detect_watermark(im)
        assert r.found, f
        assert json.loads(im.text["generation"])["watermark"]["tag"] == r.tag
        assert im.text["Description"] == be.AI_LABEL           # visible + text label kept
        strip = np.asarray(im.convert("RGB"))[-10:]
        assert strip.mean() < 60                               # dark label strip at the bottom
        tags.add(r.tag)
    assert len(tags) == 5                                    # each output traceable on its own


def test_generate_save_generated_watermarks_and_drops_conditions(tmp_path):
    from PIL import Image

    g = gen.Generated(image=noise_image(96, 96), prompt="p", negative_prompt="n", seed=3,
                      ip_adapter_scale=0.6, appearance_age=14.0, current_age=8.0,
                      elapsed_years=6.0, steps=1, guidance_scale=6.0,
                      context={"gender": "unknown", "ethnicity": "unknown",
                               "conditions": ["down syndrome"]})
    p = gen.save_generated(g, str(tmp_path), tag="CASE-0001")
    assert grd.detect_watermark(Image.open(p)).found
    side = open(p[:-4] + ".json").read()
    assert "down syndrome" not in side and '"medical_conditions_given": 1' in side
    assert "down syndrome" not in Image.open(p).text["generation"]


# --- 3. all four together, no identification wording -----------------------------

def test_downloads_are_the_four_together(fake, tmp_path):
    from PIL import Image

    res = app.run_case(fake, family(), str(tmp_path))
    assert res.downloads == [res.sheet, res.files[-1]]
    assert [os.path.basename(f) for f in res.downloads if f.endswith(".png")] == \
        [os.path.basename(res.sheet)]
    sheet = Image.open(res.sheet)
    tile_w, tile_h = res.scenarios[0].image.size
    assert sheet.size[0] > 2 * tile_w and sheet.size[1] > 2 * tile_h
    paths, captions = app.display_outputs(res)
    assert paths == [r.path for r in res.scenarios] and len(captions) == 4


def test_partial_sets_are_never_shown(fake, tmp_path):
    res = app.run_case(fake, family(), str(tmp_path))
    res.scenarios = res.scenarios[:1]
    with pytest.raises(ValueError, match="together"):
        app.display_outputs(res)
    with pytest.raises(ValueError):
        app.contact_sheet(res.scenarios, "CASE-0412")


def test_safety_blocked_output_still_shown_with_the_others(tmp_path):
    from PIL import Image

    class OneBlocked(be.FakeBackend):
        def generate(self, cond, ctx, seed):
            out = super().generate(cond, ctx, seed)
            if not hasattr(self, "_done"):
                self._done = True
                out.image, out.nsfw_flagged = Image.new("RGB", out.image.size), True
            return out

    res = app.run_case(OneBlocked(size=96), family(), str(tmp_path))
    assert len(app.display_outputs(res)[0]) == 4
    assert any("safety filter" in w for w in res.warnings)


@pytest.mark.parametrize("text", [
    "The child has been identified as output 2.", "This is the child.", "Positive ID.",
    "Confirmed match.", "Same person.", "She will look like this.", "This identifies the child.",
    "Definitely him."])
def test_identification_claims_are_caught(text):
    assert grd.claims_identification(text)


@pytest.mark.parametrize("text", [
    "Not evidence, not an identification.", "It is never an identification of anyone.",
    "None of them identifies anyone.",
    "What might they look like now?", "Four possible faces."])
def test_negated_or_hedged_wording_is_fine(text):
    assert not grd.claims_identification(text)


def test_no_user_facing_text_claims_identification(fake, tmp_path):
    res = app.run_case(fake, family(), str(tmp_path))
    texts = [app.HOW_IT_WORKS, app.banner_text(), app.banner_text(7), app.DOWNLOAD_LABEL,
             be.AI_LABEL, gen.AI_LABEL, grd.AUTHORISED_USE_TEXT, grd.MEDICAL_DISCLAIMER,
             app.attention_html(res), " ".join(app.SCORE_HEADERS),
             *[app.empty_caption(i) for i in range(4)], *app.display_outputs(res)[1],
             *[r.title + " " + r.subtitle for r in res.scenarios]]
    for f in res.files:
        if f.endswith(".json"):
            texts.append(open(f).read())
    for t in texts:
        assert grd.claims_identification(t) == [], t[:120]


# --- 4. input checks ------------------------------------------------------------

class Detected(be.FakeBackend):
    """FakeBackend that reports what a real detector would have seen."""

    def __init__(self, n_faces=None, face_px=None, child_face=True, **kw):
        super().__init__(size=96, **kw)
        self.n, self.px, self.child_face = n_faces or {}, face_px or {}, child_face

    def encode(self, photos, current_age=None):
        enc = super().encode(photos, current_age)
        for slot, f in enc.faces.items():
            f.n_faces = self.n.get(slot, f.n_faces)
            f.face_px = self.px.get(slot, f.face_px)
        if not self.child_face:
            enc.faces["child"].emb = None
        return enc


def test_child_photo_must_show_a_face(tmp_path):
    with pytest.raises(ValueError, match="child's photo"):
        app.run_case(Detected(child_face=False), family(), str(tmp_path))


def test_warns_on_multiple_faces_and_tiny_faces(tmp_path):
    res = app.run_case(Detected(n_faces={"child": 3, "father": 2}, face_px={"mother": 60.0}),
                       family(), str(tmp_path))
    w = " | ".join(res.warnings)
    assert "Child photo: 3 faces found" in w and "Father photo: 2 faces found" in w
    assert "Mother photo: the face is tiny (60 px" in w


def test_warns_on_tiny_photo(fake, tmp_path):
    res = app.run_case(fake, family(child=app.sample_face("child").resize((100, 90))), str(tmp_path))
    assert any("Child photo: tiny photo (100x90" in w for w in res.warnings)
    clean = app.run_case(fake, family(), str(tmp_path / "b"))
    assert not any("tiny" in w or "faces found" in w for w in clean.warnings)


def test_ladder_reports_face_count_and_size_in_photo_pixels():
    class Face:
        def __init__(self, size):
            self.bbox, self.det_score = (0, 0, size, size), 0.9
            self.normed_embedding = faces._l2(np.ones(512))
            self.gender, self.age = 1, 30.0

    img = np.zeros((400, 600, 3), np.uint8)
    r = faces.run_ladder(img, lambda im, w: [Face(50), Face(150)], lambda c: np.ones(512))
    assert r.n_faces == 2 and r.face_px == 150.0
    # found only after upscaling a 64 px photo: the box is mapped back to photo pixels
    small, calls = np.zeros((64, 64, 3), np.uint8), []

    def later(im, w):
        calls.append(1)
        return [Face(200)] if len(calls) == 2 else []
    r2 = faces.run_ladder(small, later, lambda c: np.ones(512))
    assert r2.path_used == "pad30" and r2.face_px == pytest.approx(200 / (320 / 64))


def test_real_backend_passes_face_count_through(tmp_path):
    class Res:
        emb = faces._l2(np.ones(512))
        warnings, age, gender, path_used = ["2 faces found; using the largest"], 7.0, None, "direct"
        n_faces, face_px = 2, 140.0

    class Enc:
        def embed(self, img, allow_precropped_fallback=True):
            return Res()

    enc = be.RealBackend(encoder=Enc(), generator=object()).encode({"child": noise_image()})
    f = enc.faces["child"]
    assert f.n_faces == 2 and f.face_px == 140.0 and f.warnings == []   # app reports it instead


# --- 5. retention and Drive -----------------------------------------------------

def test_purge_deletes_only_old_outputs(tmp_path):
    old_dir = tmp_path / "sessionA"
    old_dir.mkdir()
    old, new = old_dir / "old.png", tmp_path / "new.json"
    old.write_text("x")
    new.write_text("y")
    ten_days_ago = time.time() - 10 * 86400
    os.utime(old, (ten_days_ago, ten_days_ago))
    removed = grd.purge_old_outputs(str(tmp_path), days=7)
    assert removed == [str(old)] and not old_dir.exists() and new.exists()
    assert grd.purge_old_outputs(str(tmp_path / "missing"), 7) == []
    with pytest.raises(ValueError):
        grd.purge_old_outputs(str(tmp_path), -1)


@pytest.mark.parametrize("path", ["/content/drive/MyDrive/out", "/content/drive/Shareddrives/x",
                                  os.path.expanduser("~/Library/CloudStorage/GoogleDrive-x/My Drive/o"),
                                  "/Volumes/GoogleDrive/My Drive/out"])
def test_drive_is_refused_by_default(fake, path):
    assert grd.is_drive_path(path)
    with pytest.raises(ValueError, match="Drive"):
        grd.refuse_drive(path)
    grd.refuse_drive(path, allow=True)                        # only when asked for explicitly
    with pytest.raises(ValueError, match="Drive"):
        app.run_case(fake, family(), path)


def test_local_and_temp_paths_are_fine(tmp_path):
    assert not grd.is_drive_path(str(tmp_path))
    assert not grd.is_drive_path(grd.DEFAULT_AUDIT_PATH)


def test_app_with_retention_builds_and_purges(fake, tmp_path):
    pytest.importorskip("gradio")
    stale = tmp_path / "old-session" / "x.png"
    stale.parent.mkdir()
    stale.write_text("x")
    t = time.time() - 30 * 86400
    os.utime(stale, (t, t))
    demo = app.build_app(fake, out_root=str(tmp_path), keep_days=7,
                         audit=grd.AuditLog(str(tmp_path / "audit.jsonl")))
    assert demo is not None and not stale.exists()
    assert "7 days" in app.banner_text(7) and "close this tab" in app.banner_text()


# --- 6. medical conditions -------------------------------------------------------

def test_medical_conditions_never_in_saved_files(fake, tmp_path):
    from PIL import Image

    conds = ("growth hormone deficiency", "down syndrome", "made-up syndrome")
    res = app.run_case(fake, family(conditions=conds), str(tmp_path))
    assert res.nominal.target_age < 7 + 8                     # still used for the maths
    assert any("made-up syndrome" in w for w in res.warnings)  # on screen for the operator
    for f in res.files:
        raw = open(f, "rb").read().decode("latin-1").lower()
        for c in conds + tuple(CONDITIONS):
            assert c not in raw, (c, os.path.basename(f))
        if f.endswith(".png"):
            for v in Image.open(f).text.values():
                assert not any(c in v.lower() for c in conds)
    with open(res.files[-1]) as fh:
        summary = json.load(fh)
    assert summary["inputs"]["medical_conditions_given"] == 3
    assert summary["medical_disclaimer"] == grd.MEDICAL_DISCLAIMER


def test_medical_conditions_never_printed_on_an_image():
    from PIL import Image

    with pytest.raises(ValueError, match="never printed"):
        be.stamp_label(Image.new("RGB", (64, 64)), title="Case X | Down Syndrome")
    with pytest.raises(ValueError):
        grd.assert_no_medical("scenario with made-up syndrome", ["made-up syndrome"])
    grd.assert_no_medical("Scenario 2: slower development")


def test_scrub_medical_is_deep_and_counts():
    meta = {"generation": {"context": {"conditions": ["hypothyroidism"], "gender": "unknown"}},
            "warnings": ["Unknown condition 'Made-Up Syndrome' ignored"]}
    out = grd.scrub_medical(meta, ["made-up syndrome"])
    assert out["generation"]["context"] == {"medical_conditions_given": 1, "gender": "unknown"}
    assert out["warnings"] == [f"Unknown condition '{grd.REDACTED}' ignored"]
    assert meta["generation"]["context"]["conditions"] == ["hypothyroidism"]   # input untouched


def test_disclaimer_says_placeholder_and_is_shown():
    assert "placeholder" in grd.MEDICAL_DISCLAIMER and "not clinical" in grd.MEDICAL_DISCLAIMER
    assert grd.MEDICAL_DISCLAIMER in app.HOW_IT_WORKS


def test_gradio_app_has_the_tick_box_and_no_single_image_download(fake, tmp_path):
    gr = pytest.importorskip("gradio")
    demo = app.build_app(fake, out_root=str(tmp_path),
                         audit=grd.AuditLog(str(tmp_path / "audit.jsonl")))
    blocks = list(demo.blocks.values())
    boxes = [b for b in blocks if isinstance(b, gr.Checkbox)]
    assert any(b.label == grd.AUTHORISED_USE_TEXT and b.value is False for b in boxes)
    outs = [b for b in blocks if isinstance(b, gr.Image) and b.interactive is False]
    assert len(outs) == 4
    if app._gradio_major(gr) >= 6:
        assert all("download" not in (b.buttons or []) and "share" not in (b.buttons or [])
                   for b in outs)
    else:
        assert all(b.show_download_button is False and b.show_share_button is False for b in outs)
    assert any(isinstance(b, gr.CheckboxGroup) and b.info == grd.MEDICAL_DISCLAIMER for b in blocks)
