"""Realization: a solved network built in the kernel exactly as solved, and read back (report 39).

``realize`` puts given surfaces, 3D edge curves and vertex positions into a copy of the converted
reference. It solves nothing: the geometry comes from the prediction (``kernel.update``) or from
the surface network (``surfnet``). What it derives is representation only: the trimming curves of
analytic faces (closed form from the 3D edge, ``kernel.analytic``) and the tolerances, which are
the measured deviations and are never raised to make a check pass; a vertex covers the edges that
end there, as the kernel expects it to. ``read_back`` compares the surfaces, curves, trimming
curves and points stored in the shape with the ones that were asked for, as they were before they
were handed over: a kernel call that changes geometry on the way is an error, not a warning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_BSplineCurve, Geom_BSplineSurface, Geom_Curve
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_Curve
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array1OfPnt2d
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from ..core.errors import KernelError
from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace
from .analytic import degenerate_pcurves, derive_pcurves, to_geom
from .convert import (
    NurbsModel,
    box_shift,
    distinct_knots,
    geom_to_patch,
    patch_to_geom,
    set_tolerance,
    stored_pcurves,
)
from .guard import check_done, occ_guard
from .shapes import ShapeHandle

MIN_TOL = 1e-7  # Precision::Confusion
MARGIN = 1.02  # 2 % above the measured deviation (BRepCheck samples differently)
TOL_GRID_MM = 1e-9  # measured tolerances are rounded up to this grid (``_up``)


def fail(msg: str) -> KernelError:
    return KernelError.create("KERNEL.BAD_STATUS", f"topology-preserving update: {msg}")


class Entry:
    """One face use of an edge: its stored pcurves (two for a seam) and their samples."""

    __slots__ = ("face", "fk", "pcs", "uv")

    def __init__(self, fk: int, face) -> None:
        self.fk, self.face = fk, face
        self.pcs: list = []
        self.uv: list[np.ndarray] = []


@dataclass(frozen=True, slots=True, eq=False)
class Record:
    """One edge of the working copy, forward, with its uses."""

    e: int
    edge: Any
    degenerate: bool
    a: float
    b: float
    v0: int
    v1: int
    t: np.ndarray
    entries: list[Entry]


@dataclass(frozen=True, slots=True, eq=False)
class Working:
    """A verified copy of the converted reference whose geometry is about to be replaced."""

    handle: ShapeHandle
    records: list[Record]


@dataclass(frozen=True, slots=True, eq=False)
class Measured:
    """The tolerances set, and the largest distances they come from, per face: that of a face
    from the curve of its edge (``edge_gap[(e, k)]``) and of the ends of its trimming curves from
    their vertex (``vertex_gap[(v, k)]``). They tell which face an open edge is due to."""

    edge: dict[int, float]
    vertex: np.ndarray
    edge_gap: dict[tuple[int, int], float]
    vertex_gap: dict[tuple[int, int], float]


def curve_to_geom(c: Curve) -> Geom_BSplineCurve:
    vals, mults = distinct_knots(c.knots)
    P = TColgp_Array1OfPnt(1, c.n)
    W = TColStd_Array1OfReal(1, c.n)
    for i in range(c.n):
        P.SetValue(i + 1, gp_Pnt(*map(float, c.poles[i])))
        W.SetValue(i + 1, float(c.weights[i]))
    K, M = TColStd_Array1OfReal(1, len(vals)), TColStd_Array1OfInteger(1, len(vals))
    for i, (k, m) in enumerate(zip(vals, mults, strict=True)):
        K.SetValue(i + 1, float(k))
        M.SetValue(i + 1, int(m))
    if float(np.ptp(c.weights)) > 0:
        return Geom_BSplineCurve(P, W, K, M, c.p)
    return Geom_BSplineCurve(P, K, M, c.p)


def trim_to_geom(c: Curve) -> Geom2d_BSplineCurve:
    """A trimming curve, given as a curve whose third coordinate is not used."""
    vals, mults = distinct_knots(c.knots)
    P = TColgp_Array1OfPnt2d(1, c.n)
    W = TColStd_Array1OfReal(1, c.n)
    for i, p in enumerate(c.poles.tolist()):
        P.SetValue(i + 1, gp_Pnt2d(p[0], p[1]))
        W.SetValue(i + 1, float(c.weights[i]))
    K, M = TColStd_Array1OfReal(1, len(vals)), TColStd_Array1OfInteger(1, len(vals))
    for i, (k, m) in enumerate(zip(vals, mults, strict=True)):
        K.SetValue(i + 1, float(k))
        M.SetValue(i + 1, int(m))
    if float(np.ptp(c.weights)) > 0:
        return Geom2d_BSplineCurve(P, W, K, M, c.p)
    return Geom2d_BSplineCurve(P, K, M, c.p)


def working_copy(model: NurbsModel, morphed: tuple[Patch, ...], params) -> Working:
    """Copy of the converted reference and its edge uses, sampled at ``params(e, a, b)``."""
    conv = model.handle
    with occ_guard("brep_update_copy"):
        cp = BRepBuilderAPI_Copy(conv.shape, True, False)
        check_done(cp, "brep_update_copy")
        W = ShapeHandle.from_shape(cp.Shape(), f"update:{conv.origin}", prefix=conv.index.prefix)
    idx = W.index
    if idx.counts != conv.index.counts or idx.edge_faces != conv.index.edge_faces:
        raise fail("the working copy differs from the converted shape")
    if not W.shape.Location().IsIdentity():
        raise fail("shape carries a non-identity location")
    if len(morphed) != len(idx.faces):
        raise fail("one morphed patch per face is required")
    for k, (p0, p1) in enumerate(zip(model.patches, morphed, strict=True)):
        # the morph may extend a face's box to cover its trimming curves (same surface inside)
        (a0, a1), (b0, b1) = p0.u_range, p0.v_range
        (c0, c1), (d0, d1) = p1.u_range, p1.v_range
        if c0 > a0 + 1e-9 or c1 < a1 - 1e-9 or d0 > b0 + 1e-9 or d1 < b1 - 1e-9:
            raise fail(f"face {k + 1}: morphed patch box does not contain the converted face's")
    vmap = idx._maps["V"]
    records = []
    with occ_guard("brep_update_collect"):
        for e in range(len(idx.edges)):
            ef = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            a, b = BRep_Tool.Range(ef)
            v0 = vmap.FindIndex(topexp.FirstVertex(ef)) - 1
            v1 = vmap.FindIndex(topexp.LastVertex(ef)) - 1
            if v0 < 0 or v1 < 0:  # index -1 would silently name the last vertex
                raise fail(f"edge {e + 1}: an end vertex is missing")
            T = params(e, a, b)
            entries = []
            for fk in idx.edge_faces[e]:
                ent = Entry(fk, idx.face(idx.faces[fk]))
                pcs, (f1, l1) = stored_pcurves(ef, ent.face)
                if abs(f1 - a) > 1e-9 or abs(l1 - b) > 1e-9:
                    raise fail(f"edge {e + 1}: pcurve range differs from the edge range")
                for pc in pcs:
                    uv = np.array([pc.Value(float(t)).Coord() for t in T])
                    shift = box_shift(uv, model.patches[fk], model.periods[fk])
                    if shift.any():
                        pc = Geom2d_Curve.DownCast(pc.Copy())
                        pc.Translate(gp_Vec2d(float(shift[0]), float(shift[1])))
                        uv = uv + shift
                    ent.pcs.append(pc)
                    ent.uv.append(uv)
                entries.append(ent)
            records.append(Record(e, ef, bool(BRep_Tool.Degenerated(ef)), a, b, v0, v1, T, entries))
    return Working(W, records)


def _analytic_pcurves(work: Working, curves, A: Mapping[int, AnalyticFace], tol: float) -> dict:
    """Pcurves of the analytic faces from the final 3D edge curves, closed form."""
    out: dict[tuple[int, int], list] = {}
    corners: dict[int, list] = {}
    with occ_guard("analytic_pcurves"):
        for r in work.records:
            if r.degenerate:
                continue
            pts = np.array([curves[r.e].Value(float(t)).Coord() for t in r.t])
            for ent in r.entries:
                if ent.fk not in A:
                    continue
                pcs, uvs = derive_pcurves(ent.fk, A[ent.fk], r.t, pts, ent.uv, ent.pcs, tol)
                out[(r.e, ent.fk)] = pcs
                for old, new in zip(ent.uv, uvs, strict=True):
                    corners.setdefault(ent.fk, []).extend(
                        [(old[0].copy(), new[0].copy()), (old[-1].copy(), new[-1].copy())]
                    )
        for r in work.records:
            if not r.degenerate:
                continue
            for ent in r.entries:
                if ent.fk in A:
                    ends = [np.array([uv[0], uv[-1]]) for uv in ent.uv]
                    out[(r.e, ent.fk)] = degenerate_pcurves(
                        ent.fk, A[ent.fk], r.a, r.b, ends, corners.get(ent.fk, [])
                    )
    return out


def realize(
    work: Working,
    morphed: tuple[Patch, ...],
    analytic: Mapping[int, AnalyticFace],
    vertices: np.ndarray,
    curves: Mapping[int, Any],
    pcurve_tol_mm: float,
) -> tuple[Measured, dict[str, Any]]:
    """Put the solved geometry into ``work``, measure the tolerances and read the shape back."""
    W, idx = work.handle, work.handle.index
    pcurves = _analytic_pcurves(work, curves, analytic, pcurve_tol_mm)
    pcurves |= {(r.e, ent.fk): ent.pcs for r in work.records for ent in r.entries
                if (r.e, ent.fk) not in pcurves}  # fmt: skip
    bld = BRep_Builder()
    loc = TopLoc_Location()
    with occ_guard("brep_update_mutate"):
        want_curves = {r.e: Geom_Curve.DownCast(curves[r.e].Copy()) for r in work.records
                       if not r.degenerate}  # fmt: skip
        want_pcurves = {use: [Geom2d_Curve.DownCast(pc.Copy()) for pc in pcs]
                        for use, pcs in pcurves.items()}  # fmt: skip
        surfaces = [to_geom(analytic[k]) if k in analytic else patch_to_geom(p)
                    for k, p in enumerate(morphed)]  # fmt: skip
        for v in range(len(idx.vertices)):
            bld.UpdateVertex(idx.vertex(idx.vertices[v]), gp_Pnt(*map(float, vertices[v])), MIN_TOL)
        for k in range(len(idx.faces)):
            bld.UpdateFace(idx.face(idx.faces[k]), surfaces[k], loc, MIN_TOL)
        for r in work.records:
            if not r.degenerate:
                bld.UpdateEdge(r.edge, curves[r.e], loc, MIN_TOL)
            for ent in r.entries:
                pcs = pcurves[(r.e, ent.fk)]
                if len(pcs) == 2:
                    bld.UpdateEdge(r.edge, pcs[0], pcs[1], surfaces[ent.fk], loc, MIN_TOL)
                else:
                    bld.UpdateEdge(r.edge, pcs[0], surfaces[ent.fk], loc, MIN_TOL)
            bld.Range(r.edge, r.a, r.b)
            bld.SameRange(r.edge, True)
            bld.SameParameter(r.edge, True)
        breptools.RemoveUnusedPCurves(W.shape)
    measured = _set_tolerances(work, vertices)
    want = [to_geom(analytic[k]) if k in analytic else p for k, p in enumerate(morphed)]
    return measured, read_back(work, want, vertices, want_curves, want_pcurves)


def _same_surface(got, want) -> bool:
    """The stored surface against the requested one: a patch by all its poles, weights and knots,
    an analytic surface by its type and its points."""
    if isinstance(want, Patch):
        if got.DynamicType().Name() != "Geom_BSplineSurface":
            return False
        q, periods = geom_to_patch(Geom_BSplineSurface.DownCast(got))
        knots = ((q.uknots, want.uknots), (q.vknots, want.vknots))
        return (periods == (None, None) and (q.p, q.q) == (want.p, want.q)
                and np.array_equal(q.poles, want.poles)
                and _same_weights(q.weights, want.weights)
                and all(len(a) == len(b) and np.abs(a - b).max() <= 1e-12 * max(1.0, np.ptp(b))
                        for a, b in knots))  # fmt: skip
    if got.DynamicType().Name() != want.DynamicType().Name():
        return False
    u0, u1, v0, v1 = (float(np.clip(x, -10.0, 10.0)) for x in want.Bounds())
    uv = [(u0 + a * (u1 - u0), v0 + b * (v1 - v0)) for a in (0.1, 0.5, 0.8) for b in (0.2, 0.7)]
    return all(got.Value(*x).Distance(want.Value(*x)) == 0.0 for x in uv)


def _same_weights(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal up to a common factor: the kernel stores equal weights as none."""
    return a.shape == b.shape and bool(np.allclose(a / a.flat[0], b / b.flat[0], 1e-15, 1e-15))


def _same_curve(got, want, a: float, b: float) -> bool:
    """Two curves (3D or in the parameter plane): type, points and, of a spline, its poles and
    knots."""
    if got.DynamicType().Name() != want.DynamicType().Name():
        return False
    if any(got.Value(float(t)).Distance(want.Value(float(t))) > 0.0 for t in np.linspace(a, b, 9)):
        return False
    kind = {"Geom_BSplineCurve": Geom_BSplineCurve, "Geom2d_BSplineCurve": Geom2d_BSplineCurve}
    spline = kind.get(got.DynamicType().Name())
    if spline is None:
        return True
    p, q = spline.DownCast(got), spline.DownCast(want)
    return (
        (p.NbPoles(), p.NbKnots(), p.Degree()) == (q.NbPoles(), q.NbKnots(), q.Degree())
        and all(
            p.Pole(i).Distance(q.Pole(i)) == 0.0 and p.Weight(i) == q.Weight(i)
            for i in range(1, p.NbPoles() + 1)
        )
        and all(
            p.Knot(i) == q.Knot(i) and p.Multiplicity(i) == q.Multiplicity(i)
            for i in range(1, p.NbKnots() + 1)
        )
    )


def read_back(work: Working, surfaces, vertices: np.ndarray, curves, pcurves) -> dict[str, Any]:
    """The shape's own surfaces, curves, trimming curves, ranges and points against the requested
    ones: ``surfaces`` as patches or analytic surfaces, the curves as copies made before they were
    stored. Raises if the kernel changed one of them."""
    idx = work.handle.index
    changed: list[str] = []
    with occ_guard("brep_update_readback"):
        for k, want in enumerate(surfaces):
            if not _same_surface(BRep_Tool.Surface(idx.face(idx.faces[k])), want):
                changed.append(idx.faces[k])
        for r in work.records:
            name = idx.edges[r.e]
            if not r.degenerate:
                got, a, b = BRep_Tool.Curve(r.edge)
                if (a, b) != (r.a, r.b) or not _same_curve(got, curves[r.e], a, b):
                    changed.append(name)
            for ent in r.entries:
                want = pcurves[(r.e, ent.fk)]
                pcs, (a, b) = stored_pcurves(r.edge, ent.face)
                same = (a, b) == (r.a, r.b) and len(pcs) == len(want)
                if not same or not all(
                    _same_curve(p, w, a, b) for p, w in zip(pcs, want, strict=True)
                ):
                    changed.append(f"{name}/{idx.faces[ent.fk]}")
        for v in range(len(idx.vertices)):
            p = np.array(BRep_Tool.Pnt(idx.vertex(idx.vertices[v])).Coord())
            if np.abs(p - vertices[v]).max() > 0.0:
                changed.append(idx.vertices[v])
    if changed:
        raise fail(f"the kernel changed the geometry of {len(changed)} entities while storing it: "
                   f"{', '.join(changed[:10])}")  # fmt: skip
    return {"surfaces": len(surfaces), "vertices": len(vertices), "curves": len(curves),
            "trimming_curves": sum(len(p) for p in pcurves.values()), "changed": 0}  # fmt: skip


def _up(tol: float) -> float:
    """A measured tolerance rounded *up* to ``TOL_GRID_MM`` (P5.2, determinism): the threaded
    BLAS leaves last-digit noise in the morph, so two symmetric edges with the same deviation
    swapped places as the "worst entity" between identical runs; on the grid they tie exactly."""
    return float(np.ceil(tol / TOL_GRID_MM) * TOL_GRID_MM)


def _end_gap(work: Working, r: Record, ent: Entry, v: int, t: float, V: np.ndarray) -> float:
    """Distance of a face's surface at the end ``t`` of its trimming curves from the vertex."""
    S = BRep_Tool.Surface(ent.face)
    out = 0.0
    for pc in stored_pcurves(r.edge, ent.face)[0]:
        uv = pc.Value(float(t))
        out = max(out, S.Value(uv.X(), uv.Y()).Distance(gp_Pnt(*map(float, V[v]))))
    return out


def _set_tolerances(work: Working, V: np.ndarray) -> Measured:
    idx = work.handle.index
    sae = ShapeAnalysis_Edge()
    out = Measured({}, np.full(len(idx.vertices), MIN_TOL), {}, {})
    with occ_guard("brep_update_tolerances"):
        for r in work.records:
            at_curve = 0.0
            for ent in r.entries:
                if r.degenerate:
                    dev = max(_end_gap(work, r, ent, r.v0, t, V) for t in np.linspace(r.a, r.b, 17))
                else:  # BRepCheck samples 23 points
                    dev = max(float(sae.CheckSameParameter(r.edge, ent.face, n)[1])
                              for n in (23, 47, 101, 257))  # fmt: skip
                out.edge_gap[(r.e, ent.fk)] = dev
            worst = max((out.edge_gap[(r.e, ent.fk)] for ent in r.entries), default=0.0)
            tol = _up(max(MIN_TOL, worst * MARGIN + 1e-8))
            set_tolerance(r.edge, tol)  # measured: set, not only raised
            out.edge[r.e] = tol
            for v, t in ((r.v0, r.a), (r.v1, r.b)):
                if not r.degenerate:
                    at_curve = BRep_Tool.Curve(r.edge)[0].Value(float(t)).Distance(
                        gp_Pnt(*map(float, V[v])))  # fmt: skip
                need = at_curve
                for ent in r.entries:
                    d = _end_gap(work, r, ent, v, t, V)
                    out.vertex_gap[(v, ent.fk)] = max(out.vertex_gap.get((v, ent.fk), 0.0), d)
                    need = max(need, d)
                out.vertex[v] = max(out.vertex[v], tol, _up(need * MARGIN + 1e-8))
        for v in range(len(idx.vertices)):
            set_tolerance(idx.vertex(idx.vertices[v]), float(out.vertex[v]))
    return out


def invalid_faces(handle: ShapeHandle, faces) -> list[int]:
    """The listed faces (0-based) that ``BRepCheck_Analyzer`` rejects on their own, with their
    wires in the face's context (P5.2, SimJEB 192: the pcurves re-derived on a kept analytic
    face crossed in the parameter plane, ``SelfIntersectingWire``). The pipeline reverts such
    a kept face; nothing is relaxed."""
    idx = handle.index
    out = []
    with occ_guard("kept_face_check"):
        for k in sorted(faces):
            if not BRepCheck_Analyzer(idx.face(idx.faces[k])).IsValid():
                out.append(int(k))
    return out


__all__ = [
    "MARGIN",
    "MIN_TOL",
    "Measured",
    "Record",
    "Working",
    "curve_to_geom",
    "fail",
    "invalid_faces",
    "read_back",
    "realize",
    "working_copy",
]
