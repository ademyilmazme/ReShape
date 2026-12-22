"""Consistency of a kernel shape as a stage of a surface network (``surfnet.diagnose``, report 39).

``shape_stage`` reads what the kernel's own check says about a shape and sorts it: edges with a
wrong number of uses are the topology, loops that do not close or that cross in the parameter plane
are the trimming, points and curves off their surfaces by more than the stated tolerance are the
realization. For a loop that does not close the gap is measured where it opens, in the parameter
plane and in space: a gap in the plane alone means a collapsed or nearly collapsed side."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods

from ..surfnet.diagnose import Finding, Kind, Stage
from .checks import analyzer_report, closure_report, tolerance_report
from .guard import occ_guard
from .shapes import ShapeHandle

UV_SHARE = 1e-3  # of the parameter range of the face: a smaller step in the plane is closed
_TRIMMING = {
    "NotClosed", "SelfIntersectingWire", "IntersectingWires", "InvalidImbricationOfWires",
    "NoCurveOnSurface", "EmptyWire", "RedundantWire", "RedundantEdge", "UnorientableShape",
    "InvalidDegeneratedFlag",
}  # fmt: skip
_TOPOLOGY = {
    "FreeEdge", "BadOrientation", "BadOrientationOfSubshape", "NotConnected", "EmptyShell",
    "RedundantFace", "InvalidMultiConnexity", "SubshapeNotInShape", "EnclosedRegion",
    "InvalidImbricationOfShells", "NoSurface",
}  # fmt: skip


def _kind(entity: str, status: str) -> Kind:
    name = status.partition(" ")[0]
    if name in _TOPOLOGY or (entity.startswith("S") and name == "NotClosed"):
        return Kind.TOPOLOGY
    return Kind.TRIMMING if name in _TRIMMING else Kind.REALIZATION


def loop_gaps(handle: ShapeHandle, k: int) -> list[tuple[str, float, float]]:
    """Where the loops of face ``k`` (0-based) open in the parameter plane: ``(vertex id, gap as a
    share of the parameter range, gap in space)``. Every use of an edge is followed to the use
    that starts at the same vertex, by orientation and not by the order they are stored in."""
    idx = handle.index
    face = idx.face(idx.faces[k])
    surf = BRep_Tool.Surface(face)
    vmap = idx._maps["V"]
    out: list[tuple[str, float, float]] = []
    with occ_guard("loop_gaps"):
        wires = TopExp_Explorer(face.Oriented(TopAbs_FORWARD), TopAbs_WIRE)
        loops, ends = [], []
        while wires.More():
            uses = []
            ex = TopExp_Explorer(wires.Current(), TopAbs_EDGE)
            while ex.More():
                edge = topods.Edge(ex.Current())
                pc, a, b = BRep_Tool.CurveOnSurface(edge, face)
                if pc is not None:
                    p, q = (np.array(pc.Value(x).Coord()) for x in (a, b))
                    v = [vmap.FindIndex(w) for w in (topexp.FirstVertex(edge),
                                                    topexp.LastVertex(edge))]  # fmt: skip
                    if edge.Orientation() == TopAbs_REVERSED:
                        p, q, v = q, p, v[::-1]
                    uses.append((v[0], v[1], p, q))
                    ends += [p, q]
                ex.Next()
            loops.append(uses)
            wires.Next()
        if not ends:
            return out
        size = np.maximum(np.ptp(np.array(ends), axis=0), 1e-12)
        for uses in loops:
            for _, v1, _, q in uses:
                starts = [p for v0, _, p, _ in uses if v0 == v1]
                name = idx.vertices[v1 - 1] if v1 > 0 else "?"
                if not starts:
                    out.append((name, 1.0, float("inf")))
                    continue
                p = min(starts, key=lambda s: float((np.abs(s - q) / size).max()))
                share = float((np.abs(p - q) / size).max())
                if share > UV_SHARE:
                    a, b = surf.Value(*map(float, p)), surf.Value(*map(float, q))
                    out.append((name, share, a.Distance(b)))
    return out


def shape_stage(name: str, handle: ShapeHandle) -> Stage:
    """The ``Stage`` of a kernel shape (module docstring). An edge finding names its faces."""
    idx = handle.index
    prefix = f"{idx.prefix}:"
    closure = closure_report(handle)
    tol = tolerance_report(handle)
    measured = {"vertex_tolerance_mm": tol.vertex_max, "edge_tolerance_mm": tol.edge_max}
    found = [Finding(Kind.TOPOLOGY, e.removeprefix(prefix), why, faces=_faces(handle, e))
             for edges, why in ((closure.free_edges, "an open edge: one face uses it"),
                                (closure.non_manifold_edges, "more than two faces use this edge"))
             for e in edges]  # fmt: skip
    report = analyzer_report(handle)
    for entity, statuses in report.statuses.items():
        short = entity.removeprefix(prefix)
        gap, text = None, ", ".join(dict.fromkeys(s for s in statuses))
        kind = _kind(short, statuses[0])
        if kind == Kind.TRIMMING and short[0] == "F":
            gaps = loop_gaps(handle, int(short[1:]) - 1)
            if gaps:
                v, share, gap = max(gaps, key=lambda g: g[1])
                text += (f"; the loop opens at {v.removeprefix(prefix)} by {100 * share:.3g} % of "
                         f"the parameter range, {gap:.3g} mm in space")  # fmt: skip
        found.append(Finding(kind, short, text, gap, faces=_faces(handle, entity)))
    return Stage(name, measured, tuple(found))


def _faces(handle: ShapeHandle, entity: str) -> tuple[str, ...]:
    idx = handle.index
    short = entity.removeprefix(f"{idx.prefix}:")
    if short[0] != "E" or not short[1:].isdigit():
        return ()
    return tuple(f"F{k + 1}" for k in idx.edge_faces[int(short[1:]) - 1])


__all__ = ["loop_gaps", "shape_stage"]
