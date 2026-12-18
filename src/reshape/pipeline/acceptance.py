"""Acceptance of a result (report 29, policy of 2026-12-19), shared by the three modes.

The deliverable is judged on its final geometric accuracy and its validity, never on the
internal budgets that steer fitting or refinement:

- ``success``: valid, verified, every judged point within the target;
- ``success_with_warnings``: valid and verified, but deviations above the target are local (at
  most ``LOCAL_FRACTION`` of the judged points): the geometry is delivered (not ``partial_``)
  with a ``VALIDATION.LOCAL_DEVIATION`` warning naming their share and size;
- ``failed``: an invalid solid or topology (S1, S2, S3, S5), a confirmed self-intersection (S4
  with a witness), a failed STEP round trip, an entity tolerance beyond the target itself, or a
  deviation above the target that is not local;
- ``inconclusive``: nothing fails, but verification is incomplete (S4 undecided, or the
  validation budget ended): the geometry is kept as unverified, never a success.

``result_class`` names the case in the report so these never mix.
"""

from __future__ import annotations

from ..core.issues import Issue, Severity
from ..core.tolerance import Verdict

LOCAL_FRACTION = 0.05  # the share D1 allows for unjudged nodes as well (validation.nodefloor)


def accuracy_outcome(verdict: Verdict, over_fraction: float | None) -> str:
    """``pass``, ``local`` (above the target at a local share of the points) or ``fail``."""
    if verdict is not Verdict.FAIL:
        return "pass" if verdict is Verdict.PASS else "undecided"
    if over_fraction is not None and over_fraction <= LOCAL_FRACTION:
        return "local"
    return "fail"


def local_issue(stage: str, worst_mm: float, target_mm: float, fraction: float) -> Issue:
    return Issue("VALIDATION.LOCAL_DEVIATION", Severity.WARNING, stage,
                 f"{100 * fraction:.2f} % of the judged points lie above the target "
                 f"{target_mm:.3g} mm (largest {worst_mm:.3g} mm); the valid geometry is "
                 "delivered with this warning", measured=worst_mm, limit=target_mm,
                 unit="mm")  # fmt: skip


def result_class(verdicts: dict[str, str], accuracy: str) -> str:
    """One word for the report: what decided the result."""
    if any(verdicts.get(c) == "fail" for c in ("S1", "S2", "S3", "S5")):
        return "invalid_solid"
    if verdicts.get("S4") == "fail":
        return "self_intersection"
    if verdicts.get("S6") == "fail":
        return "entity_tolerance_above_target"
    if verdicts.get("step_roundtrip") == "fail":
        return "step_roundtrip_failed"
    if accuracy == "fail":
        return "accuracy_above_target"
    if "inconclusive" in (verdicts.get("S4"), verdicts.get("step_roundtrip"),
                          verdicts.get("strict_predicate")) or "not_evaluated" in verdicts.values():
        return "unverified"
    if accuracy == "local":
        return "local_deviation"
    return "within_target" if accuracy == "pass" else "not_resolvable"


__all__ = ["LOCAL_FRACTION", "accuracy_outcome", "local_issue", "result_class"]
