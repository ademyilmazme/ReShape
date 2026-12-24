"""Consistency of a kernel shape as a stage of a surface network (``surfnet.diagnose``, report 39).

``shape_stage`` reads what the kernel's own check says about a shape and sorts it: edges with a
wrong number of uses and vertices where separate corners touch are the topology, loops that do not
close or that cross in the parameter plane are the trimming, points and curves off their surfaces
by more than the stated tolerance are the realization. The check accepts any tolerance, so one that
grew since the shape before is a finding of its own. For a loop that does not close the gap is
measured where it opens, in the parameter plane and in space: a gap in the plane alone means a
collapsed or nearly collapsed side.

A stated tolerance is a claim, and files make false ones: an edge of SimJEB 473 lies 0.87 mm from
its face and states 0.006. ``reference_stages`` therefore measures the edges of the file and of what
was made of it first (``edges_off``), the B-spline copy of a morph or the moved solid of a rigid
motion: an edge farther off than it states is a finding, and one of the file is resolved when the
copy has closed the gap (``kernel.settle``)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods

from ..surfnet.diagnose import Finding, Kind, Stage
from .certify import curve_form, pcurve_form
from .checks import (
    analyzer_report,
    closure_report,
    entity_tolerances,
    tolerance_report,
    topology_signature,
)
from .convert import stored_pcurves
from .guard import occ_guard
from .pinch import pinched_ids
from .shapes import ShapeHandle

UV_SHARE = 1e-3  # of the parameter range of the face: a smaller step in the plane is closed
LOOK, LOOK_CLOSER = 4, 32  # steps between two knots at which an edge is compared with a face
CLOSER = 0.25  # share of the limit from which on the finer ones are taken
CLAIM = 0.01  # a distance more than stated by less than this share is what the tolerance says: who
# writes a file takes it at some points of the edge, and between them there is a little more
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
    that starts at the same vertex, by orientation and not by the order they are stored in. The
    face is taken forward throughout: a reversed one swaps the two pcurves of its seam."""
    idx = handle.index
    face = topods.Face(idx.face(idx.faces[k]).Oriented(TopAbs_FORWARD))
    surf = BRep_Tool.Surface(face)
    vmap = idx._maps["V"]
    out: list[tuple[str, float, float]] = []
    with occ_guard("loop_gaps"):
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        loops = []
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
                ex.Next()
            loops.append(uses)
            wires.Next()
        u0, u1, v0, v1 = breptools.UVBounds(face)
        size = np.maximum([u1 - u0, v1 - v0], 1e-12)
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


def _distance(curve, pcurve, surface, knots: np.ndarray, n: int) -> float:
    """The largest distance of an edge from the points its trimming curve gives, at ``n`` steps
    between two ``knots``: curves of a file may run apart between two of them only."""
    t = (knots[:-1, None] + np.diff(knots)[:, None] * np.arange(n) / n).ravel()
    worst = 0.0
    for x in [*t.tolist(), float(knots[-1])]:
        q = pcurve.Value(x)
        worst = max(worst, curve.Value(x).Distance(surface.Value(q.X(), q.Y())))
    return worst


def _knots(forms, a: float, b: float) -> np.ndarray:
    """Where the pieces of the curves ``forms`` (``kernel.certify``) begin and end on ``[a, b]``."""
    x = np.concatenate([np.array([a, b]), *(f.breaks() for f in forms if f is not None)])
    return np.unique(np.clip(x, a, b))


def edges_off(
    handle: ShapeHandle, limit_mm: float
) -> tuple[float, dict[tuple[int, int], tuple[float, float]]]:
    """How far the edges of a shape lie from their faces: the largest distance, and for every
    ``(edge, face)`` (numbers from 0) farther apart than ``limit_mm`` the distance and what the
    edge states. It is read at points of every piece of the stored curves, a fraction of the work
    of a proof along the whole edge (``kernel.certify``: 2 to 12 s for a part): what is found is
    there, and between the points there may be a little more."""
    idx, worst = handle.index, 0.0
    off: dict[tuple[int, int], tuple[float, float]] = {}
    with occ_guard("edges_off"):
        surfaces = [BRep_Tool.Surface(topods.Face(idx.face(f))) for f in idx.faces]
        for e, name in enumerate(idx.edges):
            edge = topods.Edge(idx.edge(name))
            got = () if BRep_Tool.Degenerated(edge) else BRep_Tool.Curve(edge)
            if len(got) != 3 or got[0] is None:
                continue
            form = curve_form(got[0])
            for k in dict.fromkeys(idx.edge_faces[e]):
                pcs, (a, b) = stored_pcurves(edge, idx.face(idx.faces[k]))
                for pc in (pc for pc in pcs if pc is not None):
                    knots = _knots((form, pcurve_form(pc)), a, b)
                    gap = _distance(got[0], pc, surfaces[k], knots, LOOK)
                    if gap > CLOSER * limit_mm:
                        gap = max(gap, _distance(got[0], pc, surfaces[k], knots, LOOK_CLOSER))
                    worst = max(worst, gap)
                    if gap > max(limit_mm, off.get((e, k), (0.0, 0.0))[0]):
                        off[(e, k)] = gap, float(BRep_Tool.Tolerance(edge))
    return worst, off


def reference_stages(
    reference: ShapeHandle, copy: ShapeHandle, limit_mm: float, name: str = "converted"
) -> list[Stage]:
    """The first two stages of a run, with the measured distances of the edges from their faces:
    the shape as its file has it and the ``copy`` made of it. An edge that is farther off than it
    states and than ``limit_mm`` is a finding, resolved when the copy is within it."""
    worst, off = edges_off(reference, limit_mm)
    after, left = edges_off(copy, limit_mm)
    return [
        _with_edges(shape_stage("reference", reference), worst, off, left),
        _with_edges(shape_stage(name, copy, reference, limit_mm), after, left, left),
    ]


def _with_edges(stage: Stage, worst: float, off, left) -> Stage:
    """``stage`` with what ``edges_off`` found (``worst``, ``off``); of these ``left`` are still
    open."""
    found = tuple(
        Finding(Kind.TRIMMING, f"E{e + 1}", f"it lies {gap:.3g} mm from F{k + 1} and states "
                f"{tol:.3g} mm", gap, tol, (e, k) not in left, (f"F{k + 1}",))
        for (e, k), (gap, tol) in sorted(off.items(), key=lambda x: -x[1][0])
        if gap > (1.0 + CLAIM) * tol)  # fmt: skip
    measured = {**stage.measured, "edge_gap_mm": worst}
    return replace(stage, measured=measured, findings=(*stage.findings, *found))


def shape_stage(
    name: str, handle: ShapeHandle, before: ShapeHandle | None = None, limit_mm: float = math.inf
) -> Stage:
    """The ``Stage`` of a kernel shape (module docstring). ``before``: the shape it was made from
    (same entities in the same order), whose tolerances it may exceed by ``limit_mm``. A finding on
    an edge or a vertex names its faces."""
    idx = handle.index
    prefix = f"{idx.prefix}:"
    closure = closure_report(handle)
    tol = tolerance_report(handle)
    measured = {"vertex_tolerance_mm": tol.vertex_max, "edge_tolerance_mm": tol.edge_max}
    pinched = pinched_ids(handle)
    found = [Finding(Kind.TOPOLOGY, e.removeprefix(prefix), why, faces=entity_faces(handle, e))
             for names, why in ((closure.free_edges, "an open edge: one face uses it"),
                                (closure.non_manifold_edges, "more than two faces use this edge"),
                                (pinched, "separate corners of the shape touch at this vertex"))
             for e in names]  # fmt: skip
    if before is not None:
        old = {k.partition(":")[2]: v for k, v in entity_tolerances(before).items()}
        grown = sorted(((v - old.get(k.partition(":")[2], v), k, v)
                        for k, v in entity_tolerances(handle).items()), reverse=True)  # fmt: skip
        found += [Finding(Kind.REALIZATION, k.removeprefix(prefix), f"its tolerance grew by "
                          f"{more:.3g} mm: its curves and surfaces moved apart", v, limit_mm,
                          faces=entity_faces(handle, k)) for more, k, v in grown
                  if more > limit_mm]  # fmt: skip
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
        found.append(Finding(kind, short, text, gap, faces=entity_faces(handle, entity)))
    return Stage(name, measured, tuple(found))


def entity_faces(handle: ShapeHandle, entity: str) -> tuple[str, ...]:
    """The faces that meet at an edge or a vertex (``"E3"``, with or without the shape's prefix);
    none for another entity."""
    idx = handle.index
    short = entity.rpartition(":")[2]
    if short[:1] not in ("E", "V") or not short[1:].isdigit():
        return ()
    k = int(short[1:]) - 1
    edges = [k]
    if short[0] == "V":
        edges = [e for e, vs in enumerate(topology_signature(handle).edge_vertices) if k in vs]
    return tuple(f"F{f + 1}" for f in sorted({f for e in edges for f in idx.edge_faces[e]}))


__all__ = ["edges_off", "entity_faces", "loop_gaps", "reference_stages", "shape_stage"]
