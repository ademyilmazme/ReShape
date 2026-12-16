"""``reshape.api.classify`` (1.1): valid solid, geometric accuracy and parametric model are
reported separately."""

from __future__ import annotations

from types import SimpleNamespace

from reshape.api import classify


def _result(verdicts, sections=None):
    return SimpleNamespace(report=SimpleNamespace(verdicts=verdicts, sections=sections or {}))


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
