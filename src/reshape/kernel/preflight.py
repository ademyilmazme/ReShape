"""Reference topology looked at before anything is computed on it (report 39).

A reference whose shell is open cannot give a solid, whatever the morph does. ``join_open_edges``
handles the one case that is a matter of bookkeeping only: two open edges that are the same curve
within the tolerances the file already states, stored twice instead of shared (SimJEB 630: edges
123 and 186, 0.19 mm long, less than 1e-11 mm apart, on the only two faces with a free boundary).
They become one edge, a closed shell becomes a solid, and no tolerance is raised beyond the ones
of the two edges. Any other opening is a missing or incompatible piece of the reference and is
reported, not closed."""

from __future__ import annotations

from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCC.Core.BRepLib import breplib
from OCC.Core.TopAbs import TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from .checks import analyzer_report, closure_report, tolerance_report
from .guard import occ_guard
from .queries import bounding_box
from .shapes import ShapeHandle

N_COMPARE = 65  # points of an edge compared with another edge
MAX_OPEN = 400  # more open edges are a surface model, not a slip in a solid


def open_edges(handle: ShapeHandle) -> list[int]:
    """0-based edges with a single face use that are neither degenerate nor a seam."""
    idx = handle.index
    return [e for e, faces in enumerate(idx.edge_faces)
            if len(faces) == 1 and not idx.flags[(e, faces[0])].degenerate
            and not idx.flags[(e, faces[0])].seam]  # fmt: skip


def _points(handle: ShapeHandle, e: int) -> np.ndarray:
    edge = handle.index.edge(handle.index.edges[e])
    a, b = BRep_Tool.Range(edge)
    curve = BRepAdaptor_Curve(edge)
    return np.array([curve.Value(float(t)).Coord() for t in np.linspace(a, b, N_COMPARE)])


def _to_chain(P: np.ndarray, Q: np.ndarray) -> float:
    """Largest distance of the points ``P`` from the polyline ``Q``."""
    a, d = Q[:-1], np.diff(Q, axis=0)
    s = np.einsum("pij,ij->pi", P[:, None] - a[None], d) / np.maximum((d**2).sum(1), 1e-300)
    foot = a[None] + np.clip(s, 0.0, 1.0)[..., None] * d[None]
    return float(np.linalg.norm(P[:, None] - foot, axis=2).min(1).max())


def same_curve_pairs(handle: ShapeHandle) -> tuple[list[tuple[int, int, float]], list[int]]:
    """``(pairs, others)``: open edges that coincide with exactly one other open edge within the
    larger of their two tolerances, with their distance, and the remaining open edges."""
    free = open_edges(handle)
    idx = handle.index
    if not free or len(free) > MAX_OPEN:
        return [], free
    P = {e: _points(handle, e) for e in free}
    tol = {e: BRep_Tool.Tolerance(idx.edge(idx.edges[e])) for e in free}
    lo = np.array([P[e].min(0) for e in free])
    hi = np.array([P[e].max(0) for e in free])
    match: dict[int, list[tuple[int, float]]] = {}
    for i, e in enumerate(free):
        for j in range(i + 1, len(free)):
            f, limit = free[j], max(tol[e], tol[free[j]])
            if max(np.abs(lo[i] - lo[j]).max(), np.abs(hi[i] - hi[j]).max()) > 2.0 * limit:
                continue
            ends = min(np.linalg.norm(P[e][[0, -1]] - q, axis=1).max()
                       for q in (P[f][[0, -1]], P[f][[-1, 0]]))  # fmt: skip
            # the chords leave their curves alike; the ends decide between arcs of one circle
            gap = float(max(ends, _to_chain(P[e], P[f]), _to_chain(P[f], P[e])))
            if gap <= limit:
                match.setdefault(e, []).append((f, gap))
                match.setdefault(f, []).append((e, gap))
    pairs = [(e, m[0][0], m[0][1]) for e, m in sorted(match.items())
             if len(m) == 1 and e < m[0][0] and len(match[m[0][0]]) == 1]  # fmt: skip
    used = {e for p in pairs for e in p[:2]}
    return pairs, [e for e in free if e not in used]


def _solid_of(shape):
    """``shape`` with its single closed shell made a solid, material inside."""
    shells = TopExp_Explorer(shape, TopAbs_SHELL)
    if not shells.More() or TopExp_Explorer(shape, TopAbs_SOLID).More():
        return shape
    shell = topods.Shell(shells.Current())
    shells.Next()
    if shells.More() or not BRep_Tool.IsClosed(shell):
        return shape
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    breplib.OrientClosedSolid(solid)
    return solid


def join_open_edges(handle: ShapeHandle) -> tuple[ShapeHandle, dict[str, Any]]:
    """``(handle, report)``: the reference with its doubled edges shared, or the same handle when
    there is nothing to join or the joined shape is not better in every respect checked here:
    the same faces, a closed shell, valid, no larger entity tolerance."""
    idx = handle.index
    n_open = len(open_edges(handle))
    report: dict[str, Any] = {"open_edges": n_open, "joined": [], "left_open": []}
    if not n_open:
        return handle, report
    pairs, others = same_curve_pairs(handle)
    report["left_open"] = [idx.edges[e] for e in others[:50]]
    if not pairs or others:
        report["note"] = "open edges without a counterpart: the reference has an opening"
        return handle, report
    gap = max(g for *_, g in pairs)
    with occ_guard("join_open_edges"):
        sew = BRepBuilderAPI_Sewing(max(1.5 * gap, 1e-6))
        sew.SetSameParameterMode(False)
        sew.Add(handle.copy_for_update().shape)  # the given shape is never changed
        sew.Perform()
        shape = _solid_of(sew.SewedShape())
    new = ShapeHandle.from_shape(shape, f"joined:{handle.origin}", prefix=idx.prefix)
    before, after = tolerance_report(handle), tolerance_report(new)
    same = (
        len(new.index.faces) == len(idx.faces)
        and new.index.surface_type_counts() == idx.surface_type_counts()
        and bool(np.allclose(bounding_box(new).lo, bounding_box(handle).lo, atol=1e-6))
        and bool(np.allclose(bounding_box(new).hi, bounding_box(handle).hi, atol=1e-6))
    )
    closure = closure_report(new)
    closed = not closure.free_edges and not closure.non_manifold_edges
    raised = after.max_mm > before.max_mm * (1 + 1e-9) + 1e-9
    if not same or not closed or raised or not analyzer_report(new).valid:
        report["note"] = "joining the doubled edges does not close the reference"
        return handle, report
    report["joined"] = [
        {"edges": [idx.edges[a], idx.edges[b]], "distance_mm": g} for a, b, g in pairs
    ]
    return new, report


__all__ = ["join_open_edges", "open_edges", "same_curve_pairs"]
