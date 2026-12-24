"""S6 of the solid that was read from the STEP file, against the reference (report 39).

The reader states tolerances of its own. What those add to the tolerance of the same entity of the
reference is judged as it is in memory (``strict``), through the partners of the entities: the
file may hold them in another order. A degenerate edge that the reader added at a surface's pole
has no partner and no geometry; the vertex it sits on is judged."""

from __future__ import annotations

from typing import Any

from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import ShapeHandle, entity_tolerances, tolerance_report
from .roundtrip import RoundtripReport
from .strict import CriterionResult

STAGE = "roundtrip"


def read_tolerances(rt: RoundtripReport, reference: ShapeHandle, tc: ToleranceContext
                    ) -> CriterionResult:  # fmt: skip
    """``reference``: with the entities of the solid that was written, in the same order (S5)."""
    back, of = rt.reimported, rt.partners
    now, was = entity_tolerances(back), entity_tolerances(reference)
    added: dict[str, tuple[float, str]] = {}
    for kind in ("vertices", "edges", "faces"):
        there, here = getattr(back.index, kind), getattr(reference.index, kind)
        for k, m in zip(here, getattr(of, kind), strict=True):
            if m >= 0:
                added[k] = max(now[there[m]] - was[k], 0.0), there[m]
    worst = max(added, key=lambda k: added[k][0], default="")
    measured, there = added.get(worst, (0.0, ""))
    limit, share, t = tc.target_mm, tc.edge_budget_mm, tolerance_report(back)
    ok = measured <= limit
    details: dict[str, Any] = {
        "criterion": "increase over the reference tolerance of the same entity",
        "vertex_max_mm": t.vertex_max, "edge_max_mm": t.edge_max, "face_max_mm": t.face_max,
        "excess_max_mm": measured, "excess_worst_entity": worst, "entity_in_file": there,
        "reference_tolerance_of_worst_mm": was.get(worst, 0.0),
        "tolerance_of_worst_mm": now.get(there, 0.0), "limit_mm": limit, "edge_share_mm": share,
    }  # fmt: skip
    issues = ()
    if measured > share:
        code, severity, than = (
            ("VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE", Severity.WARNING,
             f"is above its share {share:.3g} mm of the target (within the target {limit:.3g} mm)")
            if ok else ("VALIDATION.ENTITY_TOLERANCE_EXCEEDED", Severity.ERROR,
                        f"exceeds {limit:.3g} mm"))  # fmt: skip
        issues = (Issue(code, severity, STAGE,
                        f"S6 of the solid read from the STEP file: entity tolerance increase over "
                        f"the reference {measured:.3g} mm {than}", (worst,), measured,
                        share if ok else limit, "mm"),)  # fmt: skip
    return CriterionResult("S6", "entity tolerances of the solid read back within the target", ok,
                           "pass" if ok else "fail", details, issues)  # fmt: skip


__all__ = ["read_tolerances"]
