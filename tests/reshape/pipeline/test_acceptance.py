"""Acceptance policy (report 29): valid geometry with local deviations is delivered with
warnings; invalid solids, confirmed self-intersections and unverified results stay distinct."""

from __future__ import annotations

from reshape.cli import _EXIT, EXIT_WARNINGS
from reshape.core.tolerance import Verdict
from reshape.pipeline.acceptance import (
    LOCAL_FRACTION,
    accuracy_outcome,
    local_issue,
    result_class,
)
from reshape.pipeline.result import Status

OK = {"S1": "pass", "S2": "pass", "S3": "pass", "S4": "pass", "S5": "pass", "S6": "pass",
      "step_roundtrip": "pass", "strict_predicate": "pass"}  # fmt: skip


def test_a_failed_accuracy_at_a_local_share_is_local():
    assert accuracy_outcome(Verdict.FAIL, 0.001) == "local"
    assert accuracy_outcome(Verdict.FAIL, LOCAL_FRACTION) == "local"
    assert accuracy_outcome(Verdict.FAIL, LOCAL_FRACTION + 1e-6) == "fail"
    assert accuracy_outcome(Verdict.FAIL, None) == "fail"  # share unknown or above 5 %
    assert accuracy_outcome(Verdict.PASS, 0.0) == "pass"


def test_result_classes_keep_invalid_intersecting_and_unverified_apart():
    assert result_class({**OK, "S1": "fail"}, "local") == "invalid_solid"
    assert result_class({**OK, "S4": "fail"}, "pass") == "self_intersection"
    assert result_class({**OK, "S4": "inconclusive"}, "local") == "unverified"
    assert result_class({**OK, "S4": "not_evaluated"}, "pass") == "unverified"
    assert result_class(OK, "local") == "local_deviation"
    assert result_class(OK, "fail") == "accuracy_above_target"
    assert result_class(OK, "pass") == "within_target"


def test_success_with_warnings_has_its_own_exit_code_and_a_warning_issue():
    assert _EXIT[Status.SUCCESS_WITH_WARNINGS] == EXIT_WARNINGS == 4
    issue = local_issue("deviation", 0.17, 0.1, 0.002)
    assert issue.code == "VALIDATION.LOCAL_DEVIATION" and issue.severity.value == "warning"
    assert "0.20 %" in issue.message and issue.measured == 0.17
