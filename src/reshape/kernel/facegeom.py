"""Per-face geometry queries of the relative S4 check (P5.1).

- ``face_boxes``: an axis-aligned box per face that **contains** the face. It is computed from
  the geometry, never from a triangulation (``BRepBndLib.Add`` with ``useTriangulation=False``:
  closed-form boxes of analytic surfaces over the face's (u, v) bounds, the convex hull of the
  poles of a B-spline segment), enlarged by the face tolerance;
- ``face_distances``: ``BRepExtrema_DistShapeShape`` between two faces (the query the frozen
  rule of the S4 study uses as its "exact distance"; a numerical global minimisation);
- ``edge_points``: 3D points of edges at given edge parameters (the morph keeps edge ranges);
- ``surface_deviation``: per face, how far the surface of one shape lies from the same face's
  surface in another shape with the same entity order (STEP round trip): the maximum pole
  difference when both are B-splines with equal knots, degrees and weights (exact by the convex
  hull property), else the maximum over a grid of the face's (u, v) box (sampled);
- ``face_pair_deviation``: two-sided distance between a face of one shape and a face of another
  at the nodes of each face's own tessellation (exact point-to-face distances there; any
  parametrisation: report 35, a torus re-imported as a surface of revolution).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepTools import breptools
from OCC.Core.Extrema import Extrema_ExtFlag_MIN
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from .guard import occ_guard
from .shapes import ShapeHandle

KNOT_REL = 1e-9  # knots equal up to the decimal rounding of a STEP file
_ANALYTIC = {
    GeomAbs_Plane: lambda s: s.Plane(),
    GeomAbs_Cylinder: lambda s: s.Cylinder(),
    GeomAbs_Cone: lambda s: s.Cone(),
    GeomAbs_Sphere: lambda s: s.Sphere(),
    GeomAbs_Torus: lambda s: s.Torus(),
}


def face_boxes(handle: ShapeHandle) -> np.ndarray:
    """``(n_faces, 2, 3)`` boxes (lo, hi) that contain each face (geometry, not mesh)."""
    idx = handle.index
    out = np.zeros((len(idx.faces), 2, 3))
    with occ_guard("face_boxes"):
        for k, fid in enumerate(idx.faces):
            box = Bnd_Box()
            brepbndlib.Add(idx.face(fid), box, False)
            x0, y0, z0, x1, y1, z1 = box.Get()
            out[k] = ((x0, y0, z0), (x1, y1, z1))
    return out


def face_uv_bounds(handle: ShapeHandle) -> np.ndarray:
    """``(n_faces, 4)``: ``u0, u1, v0, v1`` of each face's trimming domain (``UVBounds``)."""
    idx = handle.index
    with occ_guard("face_uv_bounds"):
        return np.array([breptools.UVBounds(idx.face(f)) for f in idx.faces], float).reshape(-1, 4)


def face_is_plane(handle: ShapeHandle) -> np.ndarray:
    idx = handle.index
    with occ_guard("face_types"):
        return np.array([BRepAdaptor_Surface(idx.face(f), True).GetType() == GeomAbs_Plane
                         for f in idx.faces])  # fmt: skip


def face_distance(handle: ShapeHandle, i: int, j: int) -> float | None:
    """``BRepExtrema_DistShapeShape`` between faces ``i`` and ``j`` (``None`` if not done)."""
    idx = handle.index
    with occ_guard("selfint_exact_distance"):
        d = BRepExtrema_DistShapeShape(idx.face(idx.faces[i]), idx.face(idx.faces[j]), 1e-7,
                                       Extrema_ExtFlag_MIN)  # fmt: skip
        if not d.IsDone() or d.NbSolution() == 0:
            return None
        return float(d.Value())


def edge_points(handle: ShapeHandle, e: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Edge parameters ``t`` (``n`` evenly spaced over the range) and the 3D points there."""
    idx = handle.index
    with occ_guard("edge_points"):
        c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
        t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
        return t, np.array([c.Value(float(x)).Coord() for x in t])


def edge_points_at(handle: ShapeHandle, e: int, t: np.ndarray) -> np.ndarray:
    idx = handle.index
    with occ_guard("edge_points"):
        c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
        return np.array([c.Value(float(x)).Coord() for x in t])


def _bspline(face) -> Geom_BSplineSurface | None:
    if BRepAdaptor_Surface(face, False).GetType() != GeomAbs_BSplineSurface:
        return None
    return Geom_BSplineSurface.DownCast(BRep_Tool.Surface(face))


def _rel_close(x: np.ndarray, y: np.ndarray, rel: float) -> bool:
    return x.shape == y.shape and bool(np.all(np.abs(x - y) <= rel * np.maximum(1.0, np.abs(x))))


def _same_structure(a: Geom_BSplineSurface, b: Geom_BSplineSurface) -> bool:
    """Same degrees, pole counts and multiplicities, knots equal up to the decimal rounding of
    a STEP file (relative 1e-9) and weights equal (relative 1e-12; a surface written rational
    with unit weights may come back non-rational)."""
    if (a.NbUPoles(), a.NbVPoles(), a.UDegree(), a.VDegree()) != (
        b.NbUPoles(), b.NbVPoles(), b.UDegree(), b.VDegree()
    ):  # fmt: skip
        return False
    ka = np.r_[list(a.UKnots()), list(a.VKnots())]
    kb = np.r_[list(b.UKnots()), list(b.VKnots())]
    if not _rel_close(ka, kb, KNOT_REL):
        return False
    ma = list(a.UMultiplicities()) + list(a.VMultiplicities())
    mb = list(b.UMultiplicities()) + list(b.VMultiplicities())
    if ma != mb:
        return False
    for i in range(1, a.NbUPoles() + 1):
        for j in range(1, a.NbVPoles() + 1):
            wa, wb = a.Weight(i, j), b.Weight(i, j)
            if wa <= 0 or abs(wa - wb) > 1e-12 * wa:
                return False
    return True


def _poles(s: Geom_BSplineSurface) -> np.ndarray:
    return np.array([[s.Pole(i, j).Coord() for j in range(1, s.NbVPoles() + 1)]
                     for i in range(1, s.NbUPoles() + 1)])  # fmt: skip


def _knot_term(a: Geom_BSplineSurface, b: Geom_BSplineSurface, P: np.ndarray) -> float:
    """Bound of the effect of the knot rounding: the largest knot change times a bound of the
    parametric derivative in that direction (degree times the largest pole step over the
    smallest non-zero knot span)."""
    out = 0.0
    for knots_a, knots_b, deg, axis in ((a.UKnots(), b.UKnots(), a.UDegree(), 0),
                                        (a.VKnots(), b.VKnots(), a.VDegree(), 1)):  # fmt: skip
        ka, kb = np.array(list(knots_a)), np.array(list(knots_b))
        dk = float(np.abs(ka - kb).max()) if len(ka) else 0.0
        if dk == 0.0:
            continue
        spans = np.diff(ka)
        spans = spans[spans > 0]
        step = np.linalg.norm(np.diff(P, axis=axis), axis=-1).max() if P.shape[axis] > 1 else 0.0
        out += dk * deg * step / (spans.min() if len(spans) else 1.0)
    return out


def _analytic_bound(fa, fb) -> float | None:
    """Bound of ``|S_a(u, v) - S_b(u, v)|`` over face ``a``'s (u, v) box for two analytic
    surfaces of the same type: the frame origin change, the radius changes and twice the
    largest axis change times the reach (largest distance of a face point from the origin,
    sampled on a 5 x 5 grid plus the radii). ``None`` for other types."""
    A, B = BRepAdaptor_Surface(fa, True), BRepAdaptor_Surface(fb, True)
    t = A.GetType()
    if t != B.GetType() or t not in _ANALYTIC:
        return None
    ga, gb = _ANALYTIC[t](A), _ANALYTIC[t](B)
    pa, pb = ga.Position(), gb.Position()
    d_loc = pa.Location().Distance(pb.Location())
    d_ax = max(
        _dir_diff(pa.XDirection(), pb.XDirection()),
        _dir_diff(pa.YDirection(), pb.YDirection()),
        _dir_diff(pa.Direction(), pb.Direction()),
    )
    radii = {GeomAbs_Plane: lambda g: (),
             GeomAbs_Cylinder: lambda g: (g.Radius(),),
             GeomAbs_Cone: lambda g: (g.RefRadius(), g.SemiAngle()),
             GeomAbs_Sphere: lambda g: (g.Radius(),),
             GeomAbs_Torus: lambda g: (g.MajorRadius(), g.MinorRadius())}[t]  # fmt: skip
    ra, rb = np.array(radii(ga), float), np.array(radii(gb), float)
    u0, u1, v0, v1 = breptools.UVBounds(fa)
    origin = pa.Location()
    reach = max(A.Value(float(u), float(v)).Distance(origin)
                for u in np.linspace(u0, u1, 5) for v in np.linspace(v0, v1, 5))  # fmt: skip
    reach += float(np.abs(ra).sum())
    d_rad = float(np.abs(ra - rb).sum()) * max(1.0, reach)  # a semi-angle change moves by reach
    return float(d_loc + d_rad + 2.0 * reach * d_ax)


def _dir_diff(a, b) -> float:
    return float(np.linalg.norm(np.array(a.Coord()) - np.array(b.Coord())))


def surface_deviation(a: ShapeHandle, b: ShapeHandle, n_grid: int = 9) -> list[tuple[float, str]]:
    """Per face ``(deviation mm, basis)`` of the surface of ``b`` from that of ``a`` (same entity
    order). ``basis`` is ``exact``: B-splines of the same structure up to STEP rounding (the
    largest pole difference plus a bound of the knot rounding's effect), or analytic surfaces of
    the same type (frame and radius bound); else ``sampled`` (grid over the face's (u, v) box,
    both evaluated at the same (u, v))."""
    out: list[tuple[float, str]] = []
    ia, ib = a.index, b.index
    with occ_guard("surface_deviation"):
        for fa_id, fb_id in zip(ia.faces, ib.faces, strict=True):
            fa, fb = ia.face(fa_id), ib.face(fb_id)
            sa, sb = _bspline(fa), _bspline(fb)
            if sa is not None and sb is not None and _same_structure(sa, sb):
                Pa, Pb = _poles(sa), _poles(sb)
                d = float(np.linalg.norm(Pa - Pb, axis=-1).max()) + _knot_term(sa, sb, Pa)
                out.append((d, "exact"))
                continue
            bound = _analytic_bound(fa, fb) if sa is None and sb is None else None
            if bound is not None:
                out.append((bound, "exact"))
                continue
            u0, u1, v0, v1 = breptools.UVBounds(fa)
            Sa, Sb = BRep_Tool.Surface(fa), BRep_Tool.Surface(fb)
            d = 0.0
            for u in np.linspace(u0, u1, n_grid):
                for v in np.linspace(v0, v1, n_grid):
                    d = max(d, Sa.Value(float(u), float(v)).Distance(Sb.Value(float(u), float(v))))
            out.append((float(d), "sampled"))
    return out


def trim_deviation(a: ShapeHandle, b: ShapeHandle, edge_map=None, n: int = 17) -> np.ndarray:
    """Per face, how far the trimming curves of ``b`` run from those of ``a`` (same faces; edge
    ``e`` of ``a`` is ``edge_map[e]`` of ``b``): the largest distance on the surfaces at ``n``
    parameters of each edge. Sampled, so it can show that they differ, not that they do not."""
    ia, ib = a.index, b.index
    out = np.zeros(len(ia.faces))
    t = np.linspace(0.0, 1.0, n)

    def run(ix, e: int, f: int):
        c, t0, t1 = _pcurve(ix.edge(ix.edges[e]), ix.face(ix.faces[f]))
        surf = BRep_Tool.Surface(ix.face(ix.faces[f]))
        pts = (c.Value(float(t0 + x * (t1 - t0))) for x in t)
        return np.array([surf.Value(q.X(), q.Y()).Coord() for q in pts])

    with occ_guard("trim_deviation"):
        for e, fs in enumerate(ia.edge_faces):
            for f in set(fs):
                x, y = run(ia, e, f), run(ib, e if edge_map is None else edge_map[e], f)
                out[f] = max(out[f], float(np.linalg.norm(x - y, axis=1).max()))
    return out


def _pcurve(edge, face):
    got = BRep_Tool.CurveOnSurface(edge, face)
    if got is None or got[0] is None:
        raise RuntimeError("an edge without a trimming curve")
    return got


__all__ = [
    "edge_points",
    "edge_points_at",
    "face_boxes",
    "face_distance",
    "face_is_plane",
    "face_pair_deviation",
    "face_uv_bounds",
    "surface_deviation",
    "trim_deviation",
]


MAX_NODES = 1500  # tessellation nodes per face used by ``face_pair_deviation``


def _nodes(face, deflection_mm: float) -> np.ndarray:
    cp = topods.Face(BRepBuilderAPI_Copy(face, True, False).Shape())
    BRepMesh_IncrementalMesh(cp, float(deflection_mm), False, 0.3, False)
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation(cp, loc)
    if tri is None:
        return np.zeros((0, 3))
    trsf = loc.Transformation()
    P = np.array([tri.Node(i).Transformed(trsf).Coord() for i in range(1, tri.NbNodes() + 1)])
    step = max(1, len(P) // MAX_NODES)
    return P[::step]


def face_pair_deviation(a: ShapeHandle, ka: int, b: ShapeHandle, kb: int,
                        deflection_mm: float) -> float:  # fmt: skip
    """Largest exact distance from the tessellation nodes of face ``ka`` of ``a`` to face ``kb``
    of ``b`` and back (``inf`` if a face has no tessellation or a query fails)."""
    fa, fb = a.index.face(a.index.faces[ka]), b.index.face(b.index.faces[kb])
    worst = 0.0
    with occ_guard("face_pair_deviation"):
        for x, y in ((fa, fb), (fb, fa)):
            P = _nodes(x, deflection_mm)
            if not len(P):
                return float("inf")
            for p in P:
                v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
                d = BRepExtrema_DistShapeShape(v, y, 1e-9, Extrema_ExtFlag_MIN)
                if not d.IsDone() or d.NbSolution() == 0:
                    return float("inf")
                worst = max(worst, float(d.Value()))
    return worst
