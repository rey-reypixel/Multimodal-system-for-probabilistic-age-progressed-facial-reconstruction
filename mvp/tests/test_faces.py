"""CPU-only tests for faces.py: parsers, image helpers, classifier plumbing.
The ArcFace encoder itself needs a GPU/insightface and is checked in the
Colab notebook instead."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import core  # noqa: E402
import faces  # noqa: E402


def touch(root, rel):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").close()
    return p


def test_fgnet_index(tmp_path):
    r = str(tmp_path)
    for f in ["001A02.JPG", "001A10.JPG", "001A05.JPG", "078A11a.JPG", "078A11b.JPG", "junk.JPG"]:
        touch(r, f"FGNET/images/{f}")
    touch(r, "__MACOSX/FGNET/images/._001A02.JPG")
    idx = faces.fgnet_index(r)
    assert set(idx) == {1, 78}
    assert [a for a, _ in idx[1]] == [2, 5, 10]
    assert len(idx[78]) == 2


def test_tskinface_families(tmp_path):
    r = str(tmp_path)
    for f in ["FMD/FMD-1-F.jpg", "FMD/FMD-1-M.jpg", "FMD/FMD-1-D.jpg",
              "FMS/FMS-2-F.jpg", "FMS/FMS-2-M.jpg", "FMS/FMS-2-S.jpg",
              "FMSD/FMSD-3-F.jpg", "FMSD/FMSD-3-M.jpg", "FMSD/FMSD-3-S.jpg", "FMSD/FMSD-3-D.jpg",
              "FMD/FMD-4-F.jpg", "FMD/FMD-4-D.jpg"]:  # family 4 has no mother -> skipped
        touch(r, f"TSKinFace_cropped/{f}")
    fams = faces.tskinface_families(r)
    ids = [f["family_id"] for f in fams]
    assert ids == ["FMD-1-D", "FMS-2-S", "FMSD-3-S", "FMSD-3-D"]
    assert fams[0]["child_gender"] == "female" and fams[1]["child_gender"] == "male"


def test_utkface_index_skips_malformed(tmp_path):
    r = str(tmp_path)
    touch(r, "UTKFace/26_0_2_20170104023102422.jpg.chip.jpg")
    touch(r, "UTKFace/9_1_3_20161220222856346.jpg.chip.jpg")
    touch(r, "UTKFace/61_3_20170109150557335.jpg.chip.jpg")  # missing a field
    idx = faces.utkface_index(r)
    assert [(a, g, e) for _, a, g, e in idx] == [(26, "male", "east asian"), (9, "female", "south asian")]


def test_utk_labels_are_in_core_vocab():
    assert set(faces.UTK_RACE.values()) <= set(core.ETHNICITIES)
    assert set(faces.UTK_GENDER.values()) <= set(core.GENDERS)


def test_upscale_and_pad():
    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    out = faces.upscale_and_pad(img)
    assert out.shape == (320 + 2 * 96, 320 + 2 * 96, 3)
    big = np.zeros((500, 400, 3), dtype=np.uint8)
    assert faces.upscale_and_pad(big).shape == (500 + 300, 400 + 240, 3)  # no upscale, only pad


def test_load_bgr_converts_gray_and_alpha():
    assert faces.load_bgr(np.zeros((10, 10), np.uint8)).shape == (10, 10, 3)
    assert faces.load_bgr(np.zeros((10, 10, 4), np.uint8)).shape == (10, 10, 3)
    with pytest.raises(FileNotFoundError):
        faces.load_bgr("/nope/nothing.jpg")


def test_to_core_faces_round_trip():
    v = faces._l2(np.ones(512))
    res = {"child": faces.FaceResult(v, "direct"), "mother": faces.FaceResult(None, "none")}
    f = core.null_detect_faces(faces.to_core_faces(res))
    assert f["child"].present and not f["mother"].present


def _clusters(rng, n_per=60):
    centers = {lab: faces._l2(rng.normal(size=512)) for lab in ["white", "black", "east asian"]}
    X, y = [], []
    for lab, c in centers.items():
        for _ in range(n_per):
            X.append(faces._l2(c + 0.3 * rng.normal(size=512) / np.sqrt(512) * 10))
            y.append(lab)
    return np.array(X), y, centers


def test_same_vs_different():
    rng = np.random.default_rng(1)
    people = {}
    for p in range(10):
        c = faces._l2(rng.normal(size=512))
        people[p] = [faces._l2(c + 0.5 * faces._l2(rng.normal(size=512))) for _ in range(4)]
    r = faces.same_vs_different(people, n_pairs=300)
    assert r["same_mean"] > r["diff_mean"] and r["auc"] > 0.95
    with pytest.raises(ValueError):
        faces.same_vs_different({1: people[1]})


class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def embed(self, p, allow_precropped_fallback=True):
        self.calls += 1
        if "missing" in p:
            raise FileNotFoundError(p)
        return faces.FaceResult(faces._l2(np.ones(512)), "direct")


def test_embed_many_caches_and_survives_new_root(tmp_path):
    r1 = str(tmp_path / "a")
    paths = [touch(r1, f"img{i}.jpg") for i in range(5)] + [os.path.join(r1, "missing.jpg")]
    cache = str(tmp_path / "cache" / "emb.pkl")
    enc = FakeEncoder()
    res = faces.embed_many(enc, paths, cache, root=r1, save_every=2, progress=False)
    assert enc.calls == 6 and res[paths[-1]].path_used == "none"
    assert faces.path_stats(res) == {"direct": 5, "none": 1}
    # second run: everything comes from the cache, even from a different root
    r2 = str(tmp_path / "b")
    paths2 = [os.path.join(r2, os.path.relpath(p, r1)) for p in paths]
    enc2 = FakeEncoder()
    res2 = faces.embed_many(enc2, paths2, cache, root=r2, progress=False)
    assert enc2.calls == 0 and len(res2) == 6


# --- retry ladder -------------------------------------------------------------

class FakeFace:
    def __init__(self, size=100, score=0.9, gender=1, age=30.0):
        self.bbox = (0, 0, size, size)
        self.det_score = score
        self.normed_embedding = faces._l2(np.ones(512))
        self.gender, self.age = gender, age


def ladder_detector(succeed_at):
    """Finds a face only at ladder step `succeed_at` (index), records calls."""
    calls = []

    def detect(img, window):
        calls.append((img.shape, window))
        return [FakeFace()] if len(calls) - 1 == succeed_at else []
    return detect, calls


IMG = np.zeros((64, 64, 3), np.uint8)


def test_ladder_stops_at_first_success_and_names_the_step():
    for i, (name, _, window) in enumerate(faces.LADDER):
        detect, calls = ladder_detector(i)
        r = faces.run_ladder(IMG, detect, lambda c: np.ones(512))
        assert r.path_used == name and len(calls) == i + 1
        assert calls[-1][1] == window
        assert r.gender == "male" and r.age == 30.0 and r.ladder_version == faces.LADDER_VERSION


def test_ladder_padding_escalates():
    detect, calls = ladder_detector(99)
    faces.run_ladder(IMG, detect, lambda c: np.ones(512), allow_precropped_fallback=False)
    sides = [shape[0] for shape, _ in calls]
    assert sides[0] == 64                      # as-is
    assert sides[1] < sides[2] < sides[3]      # 30% < 60% < 100% padding


def test_ladder_fallback_and_none():
    detect, _ = ladder_detector(99)
    r = faces.run_ladder(IMG, detect, lambda c: np.ones(512))
    assert r.path_used == "precropped" and r.emb is not None and r.gender is None
    detect, _ = ladder_detector(99)
    r2 = faces.run_ladder(IMG, detect, lambda c: np.ones(512), allow_precropped_fallback=False)
    assert r2.path_used == "none" and r2.emb is None


def test_ladder_picks_largest_face_and_warns():
    def detect(img, window):
        return [FakeFace(size=10), FakeFace(size=80, gender=0)]
    r = faces.run_ladder(IMG, detect, lambda c: np.ones(512))
    assert r.gender == "female" and "2 faces" in r.warnings[0]


def test_old_cache_failures_are_retried_but_successes_kept(tmp_path):
    import pickle
    r1 = str(tmp_path)
    paths = [touch(r1, f"x{i}.jpg") for i in range(3)]
    old_fail = faces.FaceResult(None, "none")
    old_fail.__dict__.pop("ladder_version")              # looks like a v1 pickle
    old_ok = faces.FaceResult(faces._l2(np.ones(512)), "upscaled")
    old_ok.__dict__.pop("ladder_version")
    cache = str(tmp_path / "c.pkl")
    pickle.dump({"x0.jpg": old_fail, "x1.jpg": old_ok,
                 "x2.jpg": faces.FaceResult(None, "none")}, open(cache, "wb"))  # v2 failure
    enc = FakeEncoder()
    res = faces.embed_many(enc, paths, cache, root=r1, progress=False)
    assert enc.calls == 1                                 # only the v1 failure retried
    assert res[paths[0]].path_used == "direct"
    assert faces.path_stats(res) == {"direct": 1, "pad30": 1, "none": 1}   # "upscaled" aliased


# --- demographic guard --------------------------------------------------------

def test_confidence_table_and_threshold():
    classes = np.array(["a", "b"])
    probs = np.array([[0.9, 0.1]] * 30 + [[0.55, 0.45]] * 30)
    y = ["a"] * 30 + ["b"] * 30                # confident ones right, unsure ones wrong
    table = faces.confidence_table(probs, classes, y, thresholds=[0.5, 0.6, 0.8])
    assert table[0]["coverage"] == 1.0 and table[0]["error"] == pytest.approx(0.5)
    assert table[1]["coverage"] == 0.5 and table[1]["error"] == 0.0
    assert faces.choose_threshold(table) == 0.6
    # not enough evidence -> no threshold
    assert faces.choose_threshold(table, min_n=100) is None


def test_choose_min_age():
    rows = {(0, 6): {"n": 50, "error": 0.30}, (6, 12): {"n": 50, "error": 0.10},
            (12, 18): {"n": 50, "error": 0.02}, (18, 200): {"n": 500, "error": 0.01}}
    assert faces.choose_min_age(rows) == 12.0
    rows[(18, 200)]["error"] = 0.2             # adults bad -> never trustworthy
    assert faces.choose_min_age(rows) is None
    quiet = {(0, 6): {"n": 0, "error": None}, (6, 12): {"n": 0, "error": None},
             (12, 18): {"n": 30, "error": 0.0}, (18, 200): {"n": 30, "error": 0.0}}
    assert faces.choose_min_age(quiet) == 0.0  # silent bands are fine
    few = dict(quiet); few[(0, 6)] = {"n": 3, "error": 0.0}
    assert faces.choose_min_age(few) == 6.0    # 3 guesses isn't evidence


def _clusters3(rng, n_per=150):
    centers = {lab: faces._l2(rng.normal(size=512)) for lab in ["white", "black", "east asian", "other"]}
    X, y, ages = [], [], []
    for lab, c in centers.items():
        for i in range(n_per):
            X.append(faces._l2(c + 0.3 * faces._l2(rng.normal(size=512))))
            y.append(lab)
            ages.append([3, 9, 15, 30][i % 4])
    return np.array(X), y, ages, centers


def test_fit_guard_drops_other_and_gates_by_age():
    rng = np.random.default_rng(0)
    X, y, ages, centers = _clusters3(rng)
    true_g = ["male" if i % 2 else "female" for i in range(len(y))]
    # gender model: useless for under-12s, perfect from 12 up
    pred_g = [t if a >= 12 else ("female" if t == "male" else "male") for t, a in zip(true_g, ages)]
    guard = faces.fit_demographic_guard(X, y, ages, pred_g, true_g)
    assert "other" not in guard.report["classes"]
    assert guard.eth_threshold is not None and guard.eth_min_age == 0.0
    assert guard.gender_min_age == 12.0
    r = faces.FaceResult(centers["black"], "pad30", gender="male")
    assert faces.predict_demographics(r, guard, age=30) == {"ethnicity": "black", "gender": "male"}
    assert faces.predict_demographics(r, guard, age=8)["gender"] == "unknown"
    # an "other"-looking face never gets labelled other
    r_o = faces.FaceResult(centers["other"], "pad30", gender="male")
    assert faces.predict_demographics(r_o, guard, age=30)["ethnicity"] != "other"
    # degraded path / no guard / no age -> silent
    assert faces.predict_demographics(faces.FaceResult(centers["black"], "precropped"), guard, 30)["ethnicity"] == "unknown"
    assert faces.predict_demographics(r, None, 30) == {"ethnicity": "unknown", "gender": "unknown"}
    assert faces.predict_demographics(faces.FaceResult(centers["black"], "pad30"), guard)["ethnicity"] == "unknown"


def test_detection_by_group():
    idx = [("a.jpg", 3, "male", "white"), ("b.jpg", 30, "female", "white"), ("c.jpg", 30, "male", "black")]
    res = {"a.jpg": faces.FaceResult(None, "none"),
           "b.jpg": faces.FaceResult(np.ones(512), "pad60"),
           "c.jpg": faces.FaceResult(np.ones(512), "upscaled")}
    rows = {(r["group"], r["value"]): r for r in faces.detection_by_group(res, idx)}
    assert rows[("ethnicity", "white")]["failed_before_%"] == 100.0
    assert rows[("ethnicity", "white")]["failed_after_%"] == 50.0
    assert rows[("ethnicity", "black")]["failed_before_%"] == 0.0
    assert rows[("age", "0-6")]["failed_after_%"] == 100.0


def test_unpad_bbox_maps_back_to_original_pixels():
    img = np.zeros((64, 80, 3), np.uint8)
    padded = faces.upscale_and_pad(img, pad_frac=0.3)
    s = 320 / 64
    py, px = round(320 * 0.3), round(400 * 0.3)
    assert padded.shape[:2] == (320 + 2 * py, 400 + 2 * px)
    box = (px + 10 * s, py + 8 * s, px + 50 * s, py + 60 * s)
    assert faces.unpad_bbox(box, img.shape, 0.3) == pytest.approx((10, 8, 50, 60))
    assert faces.unpad_bbox((5, 6, 90, 90), img.shape, None) == (5, 6, 80, 64)   # direct: clipped only
