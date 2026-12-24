"""Acceptance of a result (report 29, policy of 2026-12-19), shared by the three modes.

The deliverable is judged on its final geometric accuracy and its validity, never on the
internal budgets that steer fitting or refinement:

- ``success``: valid, verified, every judged point within the target;
- ``success_with_warnings``: valid and verified, but deviations above the target are local (at
  most ``LOCAL_FRACTION`` of the judged points): the geometry is delivered (not ``partial_``)
  with a ``VALIDATION.LOCAL_DEVIATION`` warning naming their share and size; also a result with
  an edge that is proven to lie farther than the target from one of its faces (report 39:
  ``VALIDATION.SHARED_BOUNDARY_GAP``, whatever tolerance the edge states), or where that is not
  settled for every edge (``VALIDATION.SHARED_BOUNDARY_UNPROVEN``);
- ``failed``: an invalid solid or topology (S1, S2, S3, S5), a confirmed self-intersection (S4
  with a witness), a failed STEP round trip, an entity tolerance beyond the target itself, or a
  deviation above the target that is not local;
- ``inconclusive``: nothing fails, but verification is incomplete (S4 undecided, or the
  validation budget ended): the geometry is kept as unverified, never a success.

``result_class`` names the case in the report so these never mix.
"""

from __future__ import annotations

from ..core.issues import Issue, Severity
from ..core.tolerance import LOCAL_FRACTION, Verdict
from ..kernel.certify import span_verdict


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


def boundary_issue(section: dict | None, target_mm: float, verdicts: dict[str, str]
                   ) -> Issue | None:  # fmt: skip
    """The verdict ``shared_boundary`` of the round trip's section (every edge of the re-imported
    shape against its faces) and the warning for a gap proven to exceed the target, or for edges
    of which that is not known: an estimate is no proof."""
    verdict = "not_evaluated" if section is None else span_verdict(section, target_mm)
    verdicts["shared_boundary"] = verdict
    if verdict == "pass":
        return None
    if verdict != "fail":
        text = "the edges of the exported solid could not be examined"
        if section is not None:
            n = section["edge_uses"] + section["not_examined"]
            found = section["max_deviation_mm"]
            text = f"{n - found['of']} of {n} edge uses are only sampled or not examined"
            if found["of"] == n:
                text = f"an edge is only bounded by {found['at_most']:.3g} mm"
        return Issue("VALIDATION.SHARED_BOUNDARY_UNPROVEN", Severity.WARNING, "roundtrip",
                     f"not proven for every edge that it lies within {target_mm:.3g} mm of its "
                     f"faces: {text}", limit=target_mm, unit="mm")  # fmt: skip
    worst = section["max_deviation_mm"]["at_least"]
    return Issue("VALIDATION.SHARED_BOUNDARY_GAP", Severity.WARNING, "roundtrip",
                 f"an edge lies {worst:.3g} mm from one of its faces (target {target_mm:.3g} mm)",
                 measured=worst, limit=target_mm, unit="mm")  # fmt: skip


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
    undecided = [verdicts.get(k) for k in ("S4", "step_roundtrip", "strict_predicate")]
    others = [v for k, v in verdicts.items() if k != "shared_boundary"]  # a warning, below
    if "inconclusive" in undecided or "not_evaluated" in others:
        return "unverified"
    if accuracy == "local":
        return "local_deviation"
    if verdicts.get("shared_boundary") == "fail":
        return "shared_boundary_gap"
    if accuracy == "pass" and verdicts.get("shared_boundary", "pass") != "pass":
        return "shared_boundary_unproven"
    return "within_target" if accuracy == "pass" else "not_resolvable"


__all__ = ["LOCAL_FRACTION", "accuracy_outcome", "boundary_issue", "local_issue", "result_class"]
