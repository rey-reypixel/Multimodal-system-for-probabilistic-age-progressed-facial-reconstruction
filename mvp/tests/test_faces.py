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


def test_ethnicity_classifier_and_prediction():
    rng = np.random.default_rng(0)
    X, y, centers = _clusters(rng)
    clf, acc, report = faces.train_ethnicity_classifier(X, y)
    assert acc > 0.9 and "white" in report
    r = faces.FaceResult(centers["black"], "direct", gender="female")
    assert faces.predict_demographics(r, clf) == {"ethnicity": "black", "gender": "female"}
    # degraded path never claims anything
    r2 = faces.FaceResult(centers["black"], "precropped", gender="female")
    assert faces.predict_demographics(r2, clf) == {"ethnicity": "unknown", "gender": "unknown"}
    # an impossible confidence bar -> unknown
    assert faces.predict_demographics(r, clf, min_confidence=1.01)["ethnicity"] == "unknown"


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
