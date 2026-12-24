"""Tolerances that say what was proven (report 39, priority 5).

An edge's tolerance states how far its 3D curve and its pcurves may be from one another. The
kernel sets it from 23 points of the edge and never lowers it again: an edge could state 0.28 mm
after a projection that had been corrected since (0.02 mm proven), and another 0.039 mm with a gap
of 0.050 mm between the points. ``stated`` gives every edge whose distance is bounded over
its whole length (``certify.boundary_spans``) that bound as its tolerance, up or down, and every
vertex the ball that holds the ends of its edges and the whole image of a degenerate one. No
geometry changes and no gap is closed or hidden: the number is the proven one. An edge without a
proof on every one of its faces keeps its tolerance, unless more than that was shown on one."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.ShapeFix import ShapeFix_ShapeTolerance
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .certify import MAX_PIECES, EdgeUse, boundary_spans
from .checks import analyzer_report
from .guard import occ_guard
from .shapes import ShapeHandle

CONFUSION_MM = 1e-7  # the kernel's smallest tolerance
SAME = 0.01  # a tolerance larger than the proven one by less than this share is left as it is
ROUNDING = 1e-9  # ... and one as large, computed twice
NOISE_MM = 1e-11  # an edge that ends this close to its vertex ends there: the coordinates of a part
# of some metres say no more, and a tolerance larger by 1e-15 mm is no change


def _other(was: float, proven: float) -> bool:
    """Does the tolerance ``was`` state less than was proven, or needlessly more?"""
    return proven > was * (1.0 + ROUNDING) or was > proven * (1.0 + SAME)


def stated(
    handle: ShapeHandle,
    *,
    max_pieces: int = MAX_PIECES,
    spans: tuple[list[EdgeUse], int] | None = None,
) -> tuple[ShapeHandle, dict[str, Any]]:
    """``handle`` with proven tolerances and what changed (``lowered``, ``raised`` and ``kept``
    count edges, the two maxima are theirs); ``handle`` itself when nothing does or when the
    kernel's check refuses the result. ``spans``: its ``boundary_spans``, if known."""
    uses, left = spans or boundary_spans(handle, max_pieces=max_pieces)
    proven: dict[str, float] = {}
    shown: dict[str, float] = {}  # on one of its faces at least
    for u in uses:
        upper = u.bound.upper_mm if math.isfinite(u.bound.upper_mm) else math.inf
        proven[u.edge] = max(proven.get(u.edge, CONFUSION_MM), upper)
        known = upper if math.isfinite(upper) else u.bound.lower_mm
        shown[u.edge] = max(shown.get(u.edge, 0.0), known)
    if left:  # the faces of an edge that was left out are not all examined
        n_uses = {str(handle.index.edges[e]): len(dict.fromkeys(f))
                  for e, f in enumerate(handle.index.edge_faces)}  # fmt: skip
        seen: dict[str, set[str]] = {}
        for u in uses:
            seen.setdefault(u.edge, set()).add(u.face)
        proven = {e: x for e, x in proven.items() if len(seen[e]) == n_uses[e]}
    out = handle.copy_for_update()
    idx, fix = out.index, ShapeFix_ShapeTolerance()
    info: dict[str, Any] = {"lowered": 0, "raised": 0, "kept": 0, "vertices": 0,
                            "max_before_mm": 0.0, "max_after_mm": 0.0}  # fmt: skip
    with occ_guard("stated"):
        balls = TopTools_IndexedMapOfShape()
        need: dict[int, float] = {}
        fixed: set[int] = set()  # vertices with an edge that has no proof
        for name in idx.edges:
            edge = idx.edge(name)
            was = tol = float(BRep_Tool.Tolerance(edge))
            bound, point = proven.get(str(name), math.inf), BRep_Tool.Degenerated(edge)
            sure = math.isfinite(bound)
            if not sure:
                bound = max(was, shown.get(str(name), 0.0))
            if point and sure:
                tol = max(was, bound)  # its vertex has to hold the image; it states nothing
            elif not point and _other(was, bound):
                fix.SetTolerance(edge, bound, TopAbs_EDGE)
                tol = bound
                info["lowered" if bound < was else "raised"] += 1
            else:
                info["kept"] += 1
            info["max_before_mm"] = max(info["max_before_mm"], was)
            info["max_after_mm"] = max(info["max_after_mm"], tol)
            for vertex, end in _ends(edge):
                k = balls.Add(vertex)
                p = np.array(BRep_Tool.Pnt(vertex).Coord())
                gap = 0.0 if end is None else float(np.linalg.norm(p - end))
                need[k] = max(need.get(k, CONFUSION_MM), tol + (gap if gap > NOISE_MM else 0.0))
                if not sure:
                    fixed.add(k)
        for k, r in need.items():
            vertex = balls.FindKey(k)
            was = float(BRep_Tool.Tolerance(topods.Vertex(vertex)))
            r = max(r, was) if k in fixed else r
            if _other(was, r):
                fix.SetTolerance(vertex, r, TopAbs_VERTEX)
                info["vertices"] += 1
    if not (info["lowered"] or info["raised"] or info["vertices"]):
        return handle, info
    if analyzer_report(handle).valid and not analyzer_report(out).valid:
        return handle, {**info, "lowered": 0, "raised": 0, "vertices": 0,
                        "max_after_mm": info["max_before_mm"],
                        "refused": "the kernel's check does not accept them"}  # fmt: skip
    return ShapeHandle.from_shape(out.shape, handle.origin, prefix=idx.prefix), info


def _ends(edge) -> list[tuple[Any, np.ndarray | None]]:
    """The edge's vertices and the ends of its 3D curve there (none on a degenerate edge)."""
    a, b = topexp.FirstVertex(edge), topexp.LastVertex(edge)
    if BRep_Tool.Degenerated(edge):
        return [(v, None) for v in (a, b) if not v.IsNull()]
    c = BRepAdaptor_Curve(edge)
    ends = ((a, c.FirstParameter()), (b, c.LastParameter()))
    return [(v, np.array(c.Value(t).Coord())) for v, t in ends if not v.IsNull()]


__all__ = ["stated"]
