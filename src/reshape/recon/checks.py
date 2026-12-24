"""The checks of a solid that has no reference CAD (S1-S4), the same for a Mode 1 run, the
Retopology workspace and the CAD repair workspace."""

from __future__ import annotations

from typing import Any

from ..kernel import ShapeHandle, analyzer_report, closure_report, solid_report
from ..kernel.pinch import pinched_ids
from ..validation.planar_si import absolute_s4
from ..validation.selfint import CLEAR, INTERSECTING


def solid_checks(handle: ShapeHandle, *, si_time_cap_s: float = 90.0) -> list[dict[str, Any]]:
    """S1-S4 of a solid without a reference: id, name, status (pass/fail/inconclusive), details.
    S4: exact (reports 37, 39). In what that leaves open the sampled rule looks for a contact,
    within ``si_time_cap_s``; it clears nothing (``validation.planar_si.absolute_s4``).

    ``pinched_vertices`` (in the details of S2) counts the points where separate corners of the
    solid touch. They are reported and fail nothing: a mesh may have them, and its solid as well."""
    out = []
    an = analyzer_report(handle)
    out.append({"id": "S1", "name": "kernel validity (BRepCheck)",
                "status": "pass" if an.valid else "fail",
                "details": {"statuses": {k: list(v)
                                         for k, v in list(an.statuses.items())[:20]}}})  # fmt: skip
    cl = closure_report(handle)
    closed = not cl.free_edges and not cl.non_manifold_edges
    out.append({"id": "S2", "name": "closed shell", "status": "pass" if closed else "fail",
                "details": {"free_edges": len(cl.free_edges),
                            "non_manifold_edges": len(cl.non_manifold_edges),
                            "pinched_vertices": len(pinched_ids(handle))}})  # fmt: skip
    so = solid_report(handle)
    shells = bool(so.shells_closed) and all(so.shells_closed)
    one = so.n_solids == 1 and shells and so.far_point_outside and not so.n_loose
    out.append({"id": "S3", "name": "one solid", "status": "pass" if one else "fail",
                "details": {"n_solids": so.n_solids, "n_shells": so.n_shells,
                            "shells_closed": shells,
                            "outside_out": so.far_point_outside,
                            "bodies_in_cavities": so.n_loose}})  # fmt: skip
    si = absolute_s4(handle, time_cap_s=si_time_cap_s)
    st = {CLEAR: "pass", INTERSECTING: "fail"}.get(si["verdict"], "inconclusive")
    out.append({"id": "S4", "status": st, "details": si,
                "name": "no self-interference (absolute: shown by the exact stages, else "
                        "inconclusive)"})  # fmt: skip
    return out


__all__ = ["solid_checks"]
