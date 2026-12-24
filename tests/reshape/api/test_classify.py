"""``reshape.api.classify`` (1.1): valid solid, geometric accuracy and parametric model are
reported separately."""

from __future__ import annotations

from types import SimpleNamespace

from reshape.api import Status, classify


def _result(verdicts, sections=None, **k):
    report = SimpleNamespace(verdicts=verdicts, sections=sections or {})
    return SimpleNamespace(report=report, **k)


def test_valid_accurate_and_verified_history():
    r = _result({"S1": "pass", "S2": "pass", "S3": "pass", "S4": "pass"},
                {"feature_history": {"verified": True, "parametric": True, "base": "extrude",
                                     "features": ["hole", "hole"]}})  # fmt: skip
    c = classify(r, "standard")
    assert c["valid_solid"] == "yes"
    assert c["geometrically_accurate"] == "yes (standard)"
    assert c["parametric_model"] == "verified (extrude base, 2 features)"


def test_open_self_interference_is_undecided_not_accurate():
    r = _result({"S1": "pass", "S2": "pass", "S3": "pass", "S4": "inconclusive"})
    c = classify(r, "standard")
    assert c["valid_solid"] == "yes"
    assert c["geometrically_accurate"].startswith("undecided")
    assert c["parametric_model"] == "not built"


def test_invalid_solid_and_unverified_history():
    r = _result({"S1": "fail", "S2": "pass", "S3": "pass", "S4": "pass"},
                {"feature_history": {"verified": True, "parametric": False}})  # fmt: skip
    c = classify(r, None)
    assert c["valid_solid"] == "no"
    assert c["geometrically_accurate"] == "no"
    assert c["parametric_model"].startswith("not verified")


def test_mode1_without_s5_s6_has_a_best_tier():
    """Mode 1 has no reference, so S5 is absent, and S6 in the reports of 1.3: they must not hide
    the best tier."""
    from reshape.cli import _best_tier

    v = {"S1": "pass", "S2": "pass", "S3": "pass", "S4": "pass", "step_roundtrip": "pass",
         "accuracy_ultra": "not_resolvable", "accuracy_high": "pass",
         "accuracy_engineering": "pass", "accuracy_standard": "pass",
         "accuracy_coarse": "pass"}  # fmt: skip
    r = _result(v)
    assert _best_tier(r) == "high"
    assert classify(r, _best_tier(r))["geometrically_accurate"] == "yes (high)"


def test_a_check_that_failed_decides_before_the_floor():
    """A solid whose corner is held by a tolerance above the target, on a coarse mesh: a finer mesh
    does not help."""
    from reshape.cli import _deciding
    from reshape_gui.summary import deciding_criterion

    floor = {"accuracy_target": "not_resolvable", "S4": "pass"}
    for verdicts, what in (({}, "floor"), ({"S6": "fail"}, "S6"), ({"S4": "fail"}, "S4"),
                           ({"step_roundtrip": "fail"}, "step round trip")):  # fmt: skip
        r = _result({**floor, **verdicts}, status=Status.FAILED, issues=())
        assert _deciding(r) == deciding_criterion(r) == what


def test_the_tier_is_limited_by_the_tolerance_s6_judges_here_and_in_the_app():
    """Mode 1: the largest tolerance; with a reference: what was added to it, not what it had."""
    from reshape.cli import _best_tier
    from reshape_gui.summary import best_tier

    tiers = ("engineering", "standard", "coarse")
    passed = {k: "pass" for k in ("S6", "step_roundtrip", *(f"accuracy_{t}" for t in tiers))}
    own = {"vertex_max_mm": 0.06, "edge_max_mm": 0.02, "face_max_mm": 1e-7}
    fine, bad = dict.fromkeys(own, 1e-7), {**own, "vertex_max_mm": 0.2}
    for details, tier in ((own, "coarse"), ({**own, "excess_max_mm": 0.02}, "standard"),
                          (fine, "engineering"), (bad, None)):  # fmt: skip
        criteria = [{"id": "S6", "details": details}]
        r = _result(passed, {"strict_validation": {"criteria": criteria}})
        assert _best_tier(r) == best_tier(r) == tier
