import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import core  # noqa: E402
from core import Context  # noqa: E402

D = core.EMB_DIM
rng = np.random.default_rng(1)


def emb():
    v = rng.normal(size=D).astype(np.float32)
    return v / np.linalg.norm(v)


def faces(**given):
    return core.null_detect_faces(given)


CTX = Context(current_age=6, elapsed_years=10)


# --- 300: null detection -----------------------------------------------------

def test_null_detect_reasons():
    assert core.null_detect("m", None).reason == "not provided"
    assert core.null_detect("m", np.zeros(D)).reason == "invalid (empty/NaN)"
    assert core.null_detect("m", np.full(D, np.nan)).reason == "invalid (empty/NaN)"
    ok = core.null_detect("c", emb())
    assert ok.present and ok.reason == "ok"
    with pytest.raises(ValueError):
        core.null_detect("c", np.ones(10))


def test_null_detect_faces_all_slots_and_rejects_unknown():
    f = faces(child=emb())
    assert set(f) == set(core.FACE_SLOTS)
    assert [s for s, m in f.items() if m.present] == ["child"]
    with pytest.raises(ValueError):
        core.null_detect_faces({"uncle": emb()})


def test_null_detect_context():
    p = core.null_detect_context(CTX)
    assert p == {"temporal": True, "medical": False, "ethnicity": False, "gender": False}
    p2 = core.null_detect_context(Context(6, 10, ("none",), "White", "female"))
    assert p2 == {"temporal": True, "medical": False, "ethnicity": True, "gender": True}
    with pytest.raises(ValueError):
        core.null_detect_context(Context(None, 10))
    with pytest.raises(ValueError):
        core.null_detect_context(Context(6, -1))


# --- 310a: warping -------------------------------------------------------------

def test_medical_warping():
    assert core.biological_elapsed(10, []) == 10
    assert core.biological_elapsed(10, ["growth hormone deficiency"]) == pytest.approx(8.5)
    assert core.biological_elapsed(10, ["Precocious Puberty"]) == pytest.approx(11.5)
    assert core.target_age(5, 10, ["growth hormone deficiency"]) == pytest.approx(13.5)
    assert core.medical_modifier(["precocious puberty"] * 10) == core.MODIFIER_MAX
    assert core.unknown_conditions(["flu", "none"]) == ["flu"]
    with pytest.raises(ValueError):
        core.biological_elapsed(-1)


# --- context encoding --------------------------------------------------------

def test_encode_context_layout():
    v, p = core.encode_context(Context(6, 10, ("growth hormone deficiency",), "white", "male"))
    assert v.shape == (core.CONTEXT_DIM,)
    assert v[1] == pytest.approx(8.5 / 100) and v[2] == pytest.approx(14.5 / 100)
    assert v[3] == pytest.approx(0.85) and v[4] == 1.0 and p["medical"]
    eth = v[5:5 + len(core.ETHNICITIES)]
    assert eth.sum() == 1 and eth[core.ETHNICITIES.index("white")] == 1
    # unknown / garbage values fall back to the "unknown" slot
    v2, _ = core.encode_context(Context(6, 10, ethnicity="martian"))
    assert v2[5 + core.ETHNICITIES.index("unknown")] == 1


def test_demographic_contradiction_guard():
    stated = Context(8, 10, ethnicity="east asian", gender="female")
    w = core.check_demographic_consistency(stated, {"ethnicity": "white", "gender": "female"})
    assert len(w) == 1 and "ethnicity" in w[0]
    assert core.check_demographic_consistency(Context(8, 10), {"ethnicity": "white"}) == []
    assert core.check_demographic_consistency(stated, None) == []


# --- 430: heritability -------------------------------------------------------

def test_heritability_uses_childhood_photos_and_masks_missing():
    c = emb()
    w = core.heritability_weights(faces(child=c, mother=emb(), father=emb()))
    assert w["mother"] + w["father"] == pytest.approx(1.0)
    # father only has a CHILDHOOD photo, and it looks like the child -> dominant
    w2 = core.heritability_weights(faces(child=c, mother=emb(), father_childhood=c + 0.01))
    assert w2["father"] > w2["mother"]
    w3 = core.heritability_weights(faces(child=c, mother=emb()))
    assert w3 == {"mother": pytest.approx(1.0), "father": 0.0}
    assert core.heritability_weights(faces(child=c)) == {"mother": 0.0, "father": 0.0}


# --- 420: fusion -------------------------------------------------------------

def test_conditioning_all_modalities():
    f = faces(child=emb(), mother=emb(), father=emb(), mother_childhood=emb(), father_childhood=emb())
    cond = core.build_conditioning(f, Context(6, 10, ("down syndrome",), "white", "female"))
    assert set(cond.attention) == {"child", "parents", "parents_childhood", "context"}
    assert sum(cond.attention.values()) == pytest.approx(1.0)
    assert cond.face_embedding.shape == (D,)
    assert np.linalg.norm(cond.face_embedding) == pytest.approx(1.0, abs=1e-5)
    assert cond.context_vector.shape == (core.CONTEXT_DIM,)
    assert core.IP_SCALE_MIN <= cond.ip_adapter_scale <= core.IP_SCALE_MAX
    assert cond.target_age == pytest.approx(6 + 9.5)
    assert cond.presence["medical"]["present"] and cond.presence["father"]["present"]


def test_conditioning_child_only():
    c = emb()
    cond = core.build_conditioning(faces(child=c), CTX)
    assert set(cond.attention) == {"child", "context"}
    assert np.allclose(cond.face_embedding, c, atol=1e-6)
    assert cond.presence["mother"] == {"present": False, "reason": "not provided"}


def test_conditioning_parents_only_and_nothing():
    cond = core.build_conditioning(faces(mother=emb()), CTX)
    assert "child" not in cond.attention and any("no usable child" in w for w in cond.warnings)
    with pytest.raises(ValueError):
        core.build_conditioning(faces(), CTX)


def test_bigger_gap_loosens_identity():
    """The fix for prior Problem 11: the age gap must change what reaches the
    generator. A longer gap -> more context weight -> lower IP-Adapter scale."""
    f = faces(child=emb(), mother=emb())
    short = core.build_conditioning(f, Context(6, 1))
    long = core.build_conditioning(f, Context(6, 20))
    assert long.attention["context"] > short.attention["context"]
    assert long.ip_adapter_scale < short.ip_adapter_scale


def test_unknown_condition_warns():
    cond = core.build_conditioning(faces(child=emb()), Context(6, 10, ("flu",)))
    assert any("flu" in w for w in cond.warnings)


# --- 450: scenarios ----------------------------------------------------------

def test_scenarios_distinct_deterministic_and_masked():
    base = {"mother": 0.6, "father": 0.4}
    s = core.sample_scenarios(4, base, 5, 10, ["growth hormone deficiency"], seed=3)
    assert s[0].mother_w == 0.6 and s[0].modifier == pytest.approx(0.85)
    assert len({x.seed for x in s}) == 4
    assert all(x.mother_w + x.father_w == pytest.approx(1.0) for x in s)
    assert [x.seed for x in s] == [x.seed for x in core.sample_scenarios(
        4, base, 5, 10, ["growth hormone deficiency"], seed=3)]
    sm = core.sample_scenarios(4, {"mother": 1.0, "father": 0.0}, 5, 10)
    assert all(x.father_w == 0.0 for x in sm)


def test_scenario_conditionings_differ():
    f = faces(child=emb(), mother=emb(), father=emb())
    ctx = Context(6, 10, ("growth hormone deficiency",))
    base = core.heritability_weights(f)
    scs = core.sample_scenarios(4, base, ctx.current_age, ctx.elapsed_years, ctx.conditions, seed=7)
    conds = core.scenario_conditionings(f, ctx, scs)
    assert len(conds) == 4
    assert conds[0].target_age == pytest.approx(6 + 8.5)
    assert len({round(c.target_age, 4) for c in conds}) > 1
    assert not np.allclose(conds[0].face_embedding, conds[1].face_embedding)
    assert all(c.presence["medical"]["present"] for c in conds)



# --- calibration (from the Phase 2 Colab run) ---------------------------------

def unit_with_cos(c, cos, seed):
    o = np.random.default_rng(seed).normal(size=D)
    o = o - (o @ c) * c
    o /= np.linalg.norm(o)
    return (cos * c + np.sqrt(1 - cos ** 2) * o).astype(np.float32)


def test_calibration_resemblance_and_trust():
    cal = core.DEFAULT_CALIBRATION
    assert cal.resemblance(cal.stranger_mean) == pytest.approx(0.0)
    assert cal.resemblance(cal.kin_mean) == pytest.approx(1.0)
    assert cal.resemblance(0.9) == 2.0 and cal.resemblance(-0.3) == 0.0
    assert cal.child_trust(1) == pytest.approx(1.0)
    trust = [cal.child_trust(g) for g in (1, 5, 10, 15, 20, 40)]
    assert all(a >= b for a, b in zip(trust, trust[1:]))       # never increases
    assert cal.expected_self_similarity(100) == cal.curve_floor


def test_calibration_from_summary():
    summ = {"tskinface": {"stranger_mean": 0.04, "kin_mean": 0.2},
            "fgnet": {"same_person_by_gap": {"10+ yrs": 0.3, "0-4 yrs": 0.6, "5-9 yrs": 0.5}}}
    cal = core.Calibration.from_summary(summ)
    assert cal.kin_mean == 0.2 and cal.same_person_curve == ((2.0, 0.6), (7.0, 0.5), (12.0, 0.3))


def test_parent_attention_follows_resemblance():
    """The fix for 'attention barely moves': parents who look like the kid get
    real weight, stranger-like parents fade."""
    c = emb()
    att = {}
    for label, cs in (("stranger", 0.05), ("kin", 0.17), ("strong", 0.30)):
        f = faces(child=c, mother=unit_with_cos(c, cs, 1), father=unit_with_cos(c, cs, 2))
        att[label] = core.build_conditioning(f, Context(6, 10)).attention["parents"]
    assert att["stranger"] < att["kin"] < att["strong"]
    assert att["strong"] - att["stranger"] > 0.2


def test_ip_scale_spans_its_range_over_gaps():
    f = faces(child=emb(), mother=emb())
    scales = [core.build_conditioning(f, Context(6, g)).ip_adapter_scale for g in (1, 5, 10, 20)]
    assert all(a > b for a, b in zip(scales, scales[1:]))
    assert scales[0] - scales[-1] > 0.2


def test_other_never_contradicts():
    assert core.check_demographic_consistency(Context(8, 10, ethnicity="other"), {"ethnicity": "white"}) == []
    assert core.check_demographic_consistency(Context(8, 10, ethnicity="white"), {"ethnicity": "other"}) == []
