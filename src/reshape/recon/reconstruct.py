"""Mode 1 As-Is reconstruction (R1 valid B-Rep, R2 analytic recovery) from a closed mesh.

Sharp edges (tessellation-aware classifier, E2) and region growing with analytic fits (E3) give
regions with a plane, sphere, cylinder, cone or torus within ``fit_tol_mm``; the analytic solid
is assembled from them (``kernel.build.analytic_solid``). When a region has no analytic fit
(freeform) or the assembly fails, the faceted solid with coplanar faces merged is the result
(R1 only), labelled as such. The solid checks of Mode 1 (no reference CAD): BRepCheck, closure,
one solid, and the self-interference rule restricted to a time cap (three-valued).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.errors import ReShapeError
from ..kernel import ShapeHandle, analyzer_report, closure_report, solid_report
from ..kernel.build import analytic_solid, faceted_solid
from ..validation.selfint import CLEAR, INTERSECTING, restricted_check
from . import fits as F
from .edges import classify_ta
from .meshgraph import build_edge_table
from .segment import FREEFORM, SegParams, _Ctx, segment


def _fits(
    seg_fits: dict, types: dict, table, labels, tol: float, cap: float | None
) -> tuple[dict[int, tuple[str, dict]], list[int], dict]:
    """The fits the segmentation accepted, each re-tested on its whole region (vertices within
    ``tol``, facets consistent with the mesh's faceting error ``cap``); a region that fails
    gets the simplest type that passes, or none (freeform)."""
    ctx = _Ctx(table)
    fits, free = {}, []
    maxres: dict[str, float] = {}
    for r, kind in types.items():
        f = seg_fits.get(r)
        if kind == FREEFORM or f is None:
            free.append(r)
            continue
        tris = np.flatnonzero(labels == r)
        tri_v = table.triangles[tris]
        if not F.facet_ok(f.kind, f.params, table.vertices, tri_v, tol, cap=cap).all():
            _, P, FN, TC, VN = ctx.region_data(tris)
            f = None
            for k in F.TYPE_ORDER:
                g = F.fit_type(k, P, FN, TC, VN)
                if (
                    g is not None
                    and g.max_resid <= tol
                    and F.facet_ok(k, g.params, table.vertices, tri_v, tol, cap=cap).all()
                ):
                    f = g
                    break
            if f is None:
                free.append(r)
                continue
        fits[r] = (f.kind, f.params)
        maxres[f.kind] = max(maxres.get(f.kind, 0.0), f.max_resid)
    return fits, free, maxres


def reconstruct(
    V: np.ndarray,
    T: np.ndarray,
    *,
    fit_tol_mm: float,
    sew_tol_mm: float,
    facet_cap_mm: float | None = None,
    deadline_s: float = 120.0,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[ShapeHandle, dict[str, Any]]:
    """The reconstructed solid and what was done (level ``analytic`` or ``faceted``)."""
    cancel = cancel_check or (lambda: None)
    t0 = time.perf_counter()
    table = build_edge_table(V, T)
    cut = np.asarray(classify_ta(table), bool)
    cancel()
    labels, types, seg = segment(
        table, cut, SegParams(tau_mm=fit_tol_mm, deadline_s=deadline_s, facet_cap_mm=facet_cap_mm)
    )
    cancel()
    fits, free, maxres = _fits(seg.pop("fits"), types, table, labels, fit_tol_mm, facet_cap_mm)
    counts: dict[str, int] = {}
    for k in types.values():
        counts[k] = counts.get(k, 0) + 1
    info: dict[str, Any] = {
        "n_sharp_edges": int(cut.sum()), "segmentation": seg, "region_types": counts,
        "fit_tolerance_mm": fit_tol_mm, "fit_max_residual_mm": maxres,
        "freeform_regions": len(free),
    }  # fmt: skip
    if not free:
        try:
            handle, binfo = analytic_solid(V, T, labels, fits, sew_tolerance_mm=sew_tol_mm,
                                           origin="mode1")  # fmt: skip
        except (ValueError, RuntimeError, ReShapeError) as exc:  # assembly failed: faceted
            msg = exc.issue.message if isinstance(exc, ReShapeError) else str(exc)
            handle, binfo = None, {"failed": f"{type(exc).__name__}: {msg}"}
        info["analytic_build"] = binfo
        if handle is not None and analyzer_report(handle).valid:
            info.update(level="analytic", seconds=time.perf_counter() - t0)
            return handle, info
    info["level"] = "faceted"
    failed = info.get("analytic_build", {}).get("failed", "analytic solid invalid")
    info["fallback_reason"] = (
        f"{len(free)} freeform region(s) without an analytic fit" if free else failed
    )
    handle = faceted_solid(V, T, origin="mode1")
    info["seconds"] = time.perf_counter() - t0
    return handle, info


MAX_S4_FACES = 2000  # above this the frozen rule cannot finish within its cap: not evaluated


def solid_checks(handle: ShapeHandle, *, si_time_cap_s: float = 90.0) -> list[dict[str, Any]]:
    """S1-S4 of a solid without a reference: id, name, status (pass/fail/inconclusive), details.
    S4 is ``inconclusive`` (not evaluated) above ``MAX_S4_FACES`` faces (faceted solids)."""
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
                            "non_manifold_edges": len(cl.non_manifold_edges)}})  # fmt: skip
    so = solid_report(handle)
    one = so.n_solids == 1 and all(so.shells_closed) and so.far_point_outside
    out.append({"id": "S3", "name": "one solid", "status": "pass" if one else "fail",
                "details": {"n_solids": so.n_solids, "n_shells": so.n_shells}})  # fmt: skip
    n = len(handle.index.faces)
    if n > MAX_S4_FACES:
        out.append({"id": "S4", "name": "no self-interference (frozen rule, absolute)",
                    "status": "inconclusive",
                    "details": {"verdict": "inconclusive", "reasons": [
                        f"not evaluated: {n} faces > {MAX_S4_FACES}"]}})  # fmt: skip
        return out
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    si = restricted_check(handle, list(range(n)), pairs, time_cap_s=si_time_cap_s)
    st = {CLEAR: "pass", INTERSECTING: "fail"}.get(si["verdict"], "inconclusive")
    out.append({"id": "S4", "name": "no self-interference (frozen rule, absolute)", "status": st,
                "details": {k: si.get(k) for k in ("verdict", "level", "seconds", "reasons",
                                                   "witnesses")}})  # fmt: skip
    return out


__all__ = ["reconstruct", "solid_checks"]
