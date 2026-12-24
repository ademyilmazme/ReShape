"""Run summary from a ``RunResult`` (reimplemented from the public result data; no Qt here).

Works on any object with ``status``, ``issues`` and ``report`` (``verdicts``, ``sections``), so it
is testable with fakes.
"""

from __future__ import annotations

from typing import Any

from reshape.api import ToleranceSpec, accuracy_lines, consistency_line, warning_reason

#: Tier names, finest first.
TIER_NAMES = ("ultra", "high", "engineering", "standard", "coarse")

_CRITERIA = ("S1", "S2", "S3", "S4", "S5", "S6")
_NAMES = {
    "S1": "kernel validity (BRepCheck)",
    "S2": "closed shell",
    "S3": "one solid",
    "S4": "self-interference",
    "S5": "topology and ids",
    "S6": "entity tolerances",
}
_GEOMETRY_ACTION = (
    "the morphed geometry failed validation at this tier: try a coarser tier; keep report.json "
    "if it persists"
)
_ACTIONS = {
    "time budget": "raise the time budget or use a coarser tier",
    "memory budget": "raise the memory budget or use a coarser tier",
    "internal error": "a defect of ReShape: keep report.json and report the case",
    "nodal input": "fix the nodal file (see the NODAL issues)",
    "floor": "the reference's entity tolerances are above the target: use a coarser tier or "
    "a reference with tighter tolerances",
    "S4": "self-interference was not ruled out: inspect the faces named in report.json (S4)",
    "accuracy": "the morphed surfaces miss the nodes by more than the target: use a coarser "
    "tier, or check the nodal field near the worst nodes",
    "step round trip": "the exported STEP differs from the in-memory result: keep report.json "
    "and report the case",
}


def _status_value(result: Any) -> str:
    status = result.status
    return str(getattr(status, "value", status))


def _verdicts(result: Any) -> dict[str, Any]:
    return dict(getattr(getattr(result, "report", None), "verdicts", None) or {})


def deciding_criterion(result: Any) -> str | None:
    """The criterion that decides a non-successful run; ``None`` for a successful one. A check that
    failed comes before what the input cannot show (the floor)."""
    if _status_value(result) == "success":
        return None
    if _status_value(result) == "success_with_warnings":
        return f"{warning_reason(result)[0]} (warning)"
    codes = {i.code for i in result.issues}
    v = _verdicts(result)
    if "RESOURCE.TIME_BUDGET" in codes:
        return "time budget"
    if "RESOURCE.MEMORY_BUDGET" in codes:
        return "memory budget"
    if any(c.startswith("INTERNAL.") for c in codes):
        return "internal error"
    nodal = getattr(result, "nodal", None)
    if nodal is not None and not nodal.passed:
        return "nodal input"
    failed = any(v.get(c) == "fail" for c in (*_CRITERIA, "step_roundtrip"))
    if v.get("accuracy_target") == "not_resolvable" and not failed:
        return "floor"
    for c in _CRITERIA:
        if v.get(c) not in (None, "pass"):
            return c
    if v.get("step_roundtrip") not in (None, "pass"):
        return "step round trip"
    if v.get("accuracy_target") not in (None, "pass"):
        return "accuracy"
    return "other"


def _s6_mm(criteria: list[dict]) -> float | None:
    """What S6 judges: the largest increase over the reference's entity tolerances, without a
    reference (Mode 1) the largest entity tolerance."""
    d = next((c.get("details") or {} for c in criteria if c.get("id") == "S6"), {})
    own = [d[k] for k in ("vertex_max_mm", "edge_max_mm", "face_max_mm") if k in d]
    return d.get("excess_max_mm", max(own, default=None))


def best_tier(result: Any) -> str | None:
    """Finest named tier whose accuracy verdict passes while S1-S5 and the STEP round trip pass
    and the tolerance that S6 judges stays within that tier (as S6 itself); else ``None``."""
    v = _verdicts(result)
    # S5 is absent where there is no reference (Mode 1)
    if any(v.get(c, "pass") != "pass" for c in _CRITERIA[:5]) or v.get("step_roundtrip") != "pass":
        return None
    sections = getattr(getattr(result, "report", None), "sections", None) or {}
    crit = (sections.get("strict_validation") or {}).get("criteria") or []
    tol = _s6_mm(crit)
    for name in TIER_NAMES:
        mm = ToleranceSpec.tier(name).absolute_mm
        if isinstance(tol, int | float) and mm is not None:
            s6_ok = tol <= mm
        else:
            s6_ok = v.get("S6", "pass") == "pass"
        if v.get(f"accuracy_{name}") == "pass" and s6_ok:
            return name
    return None


def summary_lines(result: Any) -> list[str]:
    """Status, deciding criterion, best tier passed, first inconsistent stage and suggested
    action, one per line."""
    deciding = deciding_criterion(result)
    best = best_tier(result)
    lines = [f"status: {_status_value(result)}"]
    if deciding is not None:
        name = _NAMES.get(deciding, "")
        lines.append(f"deciding criterion: {deciding}" + (f" ({name})" if name else ""))
    if best:
        mm = ToleranceSpec.tier(best).absolute_mm
        lines.append(f"best tier passed: {best} ({mm:g} mm)")
    else:
        lines.append("best tier passed: none")
    if deciding is not None:
        if deciding == "floor" and accuracy_lines(result):  # Mode 1: no reference
            action = "use a finer mesh, or a target that this mesh resolves"
        elif deciding in ("accuracy", "S6") and best is not None:
            action = f"the result meets {best}: re-run with tier {best} to accept it there"
        elif _status_value(result) == "success_with_warnings":
            action = warning_reason(result)[1]
        elif deciding in _CRITERIA:
            action = _ACTIONS.get(deciding, _GEOMETRY_ACTION)
        else:
            action = _ACTIONS.get(deciding, "see the issues table and report.json")
        if where := consistency_line(result):
            lines.append(where)
        lines.append(f"suggested action: {action}")
    return lines


def verdict_rows(result: Any) -> list[tuple[str, str, str]]:
    """``(id, name, verdict)`` of the strict criteria S1-S6; the verdict is ``not run`` where the
    report holds none (a run without a result solid)."""
    v = _verdicts(result)
    return [(c, _NAMES[c], str(v.get(c, "not run"))) for c in _CRITERIA]


def status_value(result: Any) -> str:
    """The status of a ``RunResult`` as text (``success``, ``failed``, ``cancelled``, ...)."""
    return _status_value(result)
