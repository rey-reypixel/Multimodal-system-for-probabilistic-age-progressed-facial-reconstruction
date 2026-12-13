"""Bug R: the output ethnicity checker. Pure parts only (no CLIP download)."""
import numpy as np
import pytest

import ethcheck as ec
import generate as gen
from test_generate import FakeEncoder, generated, unit, with_cos

D = 16


def class_axes():
    """One orthogonal direction per class: a toy 'embedding space'."""
    return {c: np.eye(D)[i] for i, c in enumerate(ec.CLASSES)}


def toy_text():
    ax = class_axes()
    return {c: np.stack([ax[c] + 0.01 * np.eye(D)[-1 - k] for k in range(3)]) for c in ec.CLASSES}


def test_zeroshot_picks_nearest_class_and_rows_sum_to_one():
    ax = class_axes()
    imgs = np.stack([ax["east asian"] + 0.2 * ax["white"], ax["black"]])
    p = ec.zeroshot_probs(imgs, toy_text())
    assert p.shape == (2, 4) and np.allclose(p.sum(axis=1), 1)
    assert ec.CLASSES[p[0].argmax()] == "east asian" and ec.CLASSES[p[1].argmax()] == "black"
    assert p[1].max() > 0.99                      # CLIP's temperature makes clear cases confident


def test_class_prompts_name_each_class():
    pr = ec.class_prompts()
    assert set(pr) == set(ec.CLASSES)
    assert all(len(v) == len(ec.ZS_TEMPLATES) for v in pr.values())
    assert "a photo of an East Asian person" in pr["east asian"]


def test_probe_columns_follow_classes_order():
    rng = np.random.default_rng(0)
    ax = class_axes()
    y = [c for c in ec.CLASSES for _ in range(30)]
    X = np.stack([ax[c] + 0.3 * rng.normal(size=D) for c in y])
    clf = ec.fit_probe(X, y)
    p = ec.probe_probs(clf, np.stack([ax["south asian"]]))
    assert ec.CLASSES[p[0].argmax()] == "south asian"
    # a probe that never saw a class leaves that column at 0
    clf2 = ec.fit_probe(X[:60], y[:60])               # black + east asian only
    p2 = ec.probe_probs(clf2, X[:1])
    assert p2[0, ec.CLASSES.index("white")] == 0 and np.isclose(p2[0].sum(), 1)


def table(err_by_t, n=50):
    return [{"threshold": t, "coverage": 1.0, "n": n, "error": err_by_t.get(t, 0.0)} for t in ec.THRESHOLDS]


def test_threshold_must_hold_on_both_domains():
    real = table({t: 0.02 for t in ec.THRESHOLDS})
    gen_bad_low = table({t: (0.3 if t < 0.7 else 0.0) for t in ec.THRESHOLDS}, n=20)
    assert ec.choose_threshold(real, gen_bad_low) == 0.7       # generated faces force a higher cut-off
    gen_always_bad = table({t: 0.5 for t in ec.THRESHOLDS}, n=20)
    assert ec.choose_threshold(real, gen_always_bad) is None   # never trusted -> judge by eye
    too_few = table({}, n=ec.MIN_N_GEN - 1)
    assert ec.choose_threshold(real, too_few) is None          # not enough evidence


def test_pick_checker_prefers_coverage_among_trusted():
    res = {"arcface_probe": {"threshold": None, "gen_coverage": 0.9},
           "clip_zeroshot": {"threshold": 0.6, "gen_coverage": 0.7},
           "clip_probe": {"threshold": 0.8, "gen_coverage": 0.5}}
    assert ec.pick_checker(res) == "clip_zeroshot"
    assert ec.pick_checker({k: {"threshold": None, "gen_coverage": 1} for k in res}) is None


def test_evaluate_confusion_shows_misreads():
    p = np.array([[0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0]])     # black, east asian
    r = ec.evaluate(p, ["east asian", "east asian"])
    assert r["accuracy"] == 0.5 and r["confusion"]["east asian"]["black"] == 1


def zs_checker(threshold=0.8):
    return ec.OutputEthnicityChecker("clip_zeroshot", threshold, text_emb=toy_text())


def test_judge_only_speaks_when_confident():
    ax = class_axes()
    c = zs_checker()
    assert c.judge(ax["east asian"], "east asian") == {"est_ethnicity": "east asian", "ethnicity_kept": True}
    assert c.judge(ax["white"], "east asian")["ethnicity_kept"] is False           # drift caught
    unsure = c.judge((ax["white"] + ax["east asian"]) / 2, "east asian")
    assert unsure == {"est_ethnicity": "unknown", "ethnicity_kept": None}
    assert c.judge(ax["white"], "latino/hispanic")["ethnicity_kept"] is None       # can't tell those apart
    assert c.judge(None, "white")["est_ethnicity"] == "unknown"


class FakeClip:
    def __init__(self, emb):
        self.emb, self.calls = emb, 0

    def images(self, ims):
        self.calls += 1
        return np.stack([self.emb])


def test_score_uses_output_checker_instead_of_guard():
    ax = class_axes()
    child = unit(10)
    enc = FakeEncoder(with_cos(child, 0.45, 12))
    clip = FakeClip(ax["east asian"])
    s = gen.score_generated(enc, generated(age=26.0, ethnicity="east asian"), child,
                            eth_checker=zs_checker(), clip=clip)
    assert s["eth_checker"] == "clip_zeroshot" and s["ethnicity_kept"] is True and clip.calls == 1
    kid = gen.score_generated(enc, generated(age=10.0, ethnicity="east asian"), child,
                              eth_checker=zs_checker(), clip=clip)
    assert kid["ethnicity_kept"] is None and clip.calls == 1                       # adults only
    with pytest.raises(ValueError, match="clip"):
        gen.score_generated(enc, generated(age=26.0), child, eth_checker=zs_checker())


# --- ClipEmbedder plumbing, with fakes (no torch / transformers here) ---------

class _T:
    """Just enough of a torch tensor."""
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def to(self, *a, **k):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Out:
    def __init__(self, a):
        self.pooler_output = _T(a)          # newer transformers: an output object, not a tensor


class _FakeClipModel:
    def vision_model(self, pixel_values):
        return _Out(pixel_values.a.reshape(len(pixel_values.a), -1)[:, :3])

    def text_model(self, input_ids, attention_mask=None):
        return _Out(input_ids.a[:, :3])

    def visual_projection(self, t):
        return _T(t.a * 2)

    def text_projection(self, t):
        return _T(t.a * 3)


class _FakeProc:
    def __call__(self, images=None, text=None, **k):
        if images is not None:
            return {"pixel_values": _T([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in images])}
        enc = {"input_ids": _T([[len(t), 1.0, 2.0] for t in text]), "attention_mask": None}

        class D(dict):
            def to(self, *a, **k):
                return self
        return D(enc)


def test_clip_embedder_handles_output_objects():
    import contextlib
    from PIL import Image

    e = ec.ClipEmbedder.__new__(ec.ClipEmbedder)
    e.model, e.proc, e.device, e.dtype = _FakeClipModel(), _FakeProc(), "cpu", None

    class _Torch:
        no_grad = staticmethod(contextlib.nullcontext)
    e.torch = _Torch()
    ims = [Image.new("RGB", (8, 8), (255, 0, 0)), Image.new("RGB", (8, 8), (0, 255, 0))]
    X = e.images(ims, batch=1)
    assert X.shape == (2, 3) and np.allclose(np.linalg.norm(X, axis=1), 1)
    assert X[0].argmax() == 0 and X[1].argmax() == 1
    T = e.texts(["a", "bb"])
    assert T.shape == (2, 3) and np.allclose(np.linalg.norm(T, axis=1), 1)
