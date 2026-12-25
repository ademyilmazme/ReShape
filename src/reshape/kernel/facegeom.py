"""Per-face geometry queries of the validation (P5.1).

- ``face_boxes``: an axis-aligned box per face that **contains** the face, enlarged by the face
  tolerance. It is computed from the geometry, never from a triangulation: OpenCascade's closed
  form for planes (from their edges), cylinders, cones and spheres, the control points of the
  Bezier patches for all others;
- ``edge_points``: 3D points of an edge at evenly spaced parameters;
- ``surface_deviation``: per face, how far the surface of one shape lies from the same face's
  surface in another shape (STEP round trip): a bound for B-splines of equal knots, degrees and
  weights (the largest pole difference, by the convex hull property), for elementary surfaces of
  one type and for swept ones with profiles of one form, else the maximum over a grid of the
  face's (u, v) box (sampled);
- ``trim_change``: per face, how far the trimming curves of one shape leave those of another
  sideways, and how far their ends slipped along them;
- ``face_pair_deviation``: two-sided distance between a face of one shape and a face of another
  at the nodes of each face's own tessellation (exact point-to-face distances there; any
  parametrisation: report 35, a torus re-imported as a surface of revolution).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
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
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from ..core.errors import KernelError
from . import splines
from .bezier import face_patches
from .certify import pcurve_form, surface_form
from .convert import stored_pcurves
from .curvegeom import KNOT_REL, compared, curve_bound, nearest, weight_term
from .extent import parabola
from .guard import occ_guard
from .offsetgeom import offset_bound
from .ownperiod import begun_at_face, uv_bounds
from .shapes import ShapeHandle
from .torusgeom import torus_bound

SAME_PLACE_MM = 1e-9  # closer points of two trimming curves need no search
_CLOSED_BOX = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere)
_ANALYTIC = {
    GeomAbs_Plane: lambda s: s.Plane(),
    GeomAbs_Cylinder: lambda s: s.Cylinder(),
    GeomAbs_Cone: lambda s: s.Cone(),
    GeomAbs_Sphere: lambda s: s.Sphere(),
    GeomAbs_Torus: lambda s: s.Torus(),
}


def face_boxes(handle: ShapeHandle) -> np.ndarray:
    """``(n_faces, 2, 3)`` boxes (lo, hi) that contain each face (geometry, not mesh); infinite
    where nothing is known. The kernel's own boxes are too small for tori (a polygon around the
    tube, up to 0.076 of its radius), for spline faces that leave the range of their surface or
    cross the end of its period (it samples them; up to 0.6 mm on imported parts, report 39) and
    for flat faces with a parabola among their edges (``extent.parabola``)."""
    idx = handle.index
    out, rest = np.zeros((len(idx.faces), 2, 3)), []
    with occ_guard("face_boxes"):
        for k, fid in enumerate(idx.faces):
            face = idx.face(fid)
            if BRepAdaptor_Surface(face, False).GetType() not in _CLOSED_BOX:
                rest.append((k, BRep_Tool.Tolerance(face)))
                continue
            box = Bnd_Box()
            brepbndlib.Add(face, box, False)
            own = TopTools_IndexedMapOfShape()
            topexp.MapShapes(face, TopAbs_EDGE, own)
            for edge in map(topods.Edge, (own.FindKey(i + 1) for i in range(own.Size()))):
                if (arc := parabola(edge)) is not None:
                    more = Bnd_Box()
                    brepbndlib.AddOptimal(arc, more, False, False)
                    more.Enlarge(max(BRep_Tool.Tolerance(edge), BRep_Tool.Tolerance(face)))
                    box.Add(more)
            x0, y0, z0, x1, y1, z1 = box.Get()
            out[k] = ((x0, y0, z0), (x1, y1, z1))
    for k, tol in rest:
        try:
            C = face_patches(handle, k).ctrl
        except KernelError:
            C = None
        if C is None or not (C[..., 3] > 0.0).all():  # a point outside the hull is possible
            out[k] = np.full(3, -np.inf), np.full(3, np.inf)
            continue
        X = (C[..., :3] / C[..., 3:]).reshape(-1, 3)
        out[k] = X.min(0) - tol, X.max(0) + tol
    return out


def edge_points(handle: ShapeHandle, e: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Edge parameters ``t`` (``n`` evenly spaced over the range) and the 3D points there."""
    idx = handle.index
    with occ_guard("edge_points"):
        c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
        t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
        return t, np.array([c.Value(float(x)).Coord() for x in t])


def face_centre(handle: ShapeHandle, k: int) -> np.ndarray:
    """The centre of the area of face ``k``, roughly: it tells two parts of one surface apart."""
    idx, props = handle.index, GProp_GProps()
    with occ_guard("face_centre"):
        brepgprop.SurfaceProperties(idx.face(idx.faces[k]), props, False)
        return np.array(props.CentreOfMass().Coord())


def _bspline(face) -> Geom_BSplineSurface | None:
    if BRepAdaptor_Surface(face, False).GetType() != GeomAbs_BSplineSurface:
        return None
    return Geom_BSplineSurface.DownCast(splines.untrimmed(BRep_Tool.Surface(face)))


def _rel_close(x: np.ndarray, y: np.ndarray, rel: float) -> bool:
    return x.shape == y.shape and bool(np.all(np.abs(x - y) <= rel * np.maximum(1.0, np.abs(x))))


def _flat_knots(s: Geom_BSplineSurface, way: str) -> np.ndarray:
    """The knots on which a point of the surface depends: of an open one not the first and the
    last."""
    t = splines.knots(s, way)
    return t if getattr(s, f"Is{way}Periodic")() else t[1:-1]


def _same_structure(a: Geom_BSplineSurface, b: Geom_BSplineSurface) -> bool:
    """Same degrees, pole counts and multiplicities, knots equal up to the decimal rounding of
    a STEP file (relative 1e-9)."""
    if (a.NbUPoles(), a.NbVPoles(), a.UDegree(), a.VDegree()) != (
        b.NbUPoles(), b.NbVPoles(), b.UDegree(), b.VDegree()
    ):  # fmt: skip
        return False
    return all(_rel_close(_flat_knots(a, w), _flat_knots(b, w), KNOT_REL) for w in "UV")


def _knot_term(a: Geom_BSplineSurface, b: Geom_BSplineSurface, P: np.ndarray) -> float:
    """Bound of the effect of the knot rounding: the largest knot change times a bound of the
    parametric derivative in that direction, degree times the largest pole step over the smallest
    range of as many spans as the degree (of a rational surface over the smallest span): the
    derivative's own poles are the steps over these ranges, and a knot inserted right beside another
    one makes none of them short."""
    out = 0.0
    w = splines.weights(a)
    plain = float(w.max()) == float(w.min())
    for way, deg, axis in (("U", a.UDegree(), 0), ("V", a.VDegree(), 1)):
        ka, kb = _flat_knots(a, way), _flat_knots(b, way)
        dk = float(np.abs(ka - kb).max()) if len(ka) else 0.0
        if dk == 0.0:
            continue
        n, over = P.shape[axis], getattr(a, f"Is{way}Periodic")()
        steps = np.diff(P, axis=axis, append=np.take(P, [0] if over else [-1], axis=axis))
        if plain:
            if over:  # on into the next periods
                ka = np.concatenate([ka[:n] + k * (ka[-1] - ka[0]) for k in range(deg // n + 2)])
                ka = ka[: n + deg]
            wide = float((ka[deg:] - ka[:-deg]).min()) - 2.0 * dk  # (on the way to ``kb``)
        else:
            spans = np.diff(ka)
            wide = float(spans[spans > 0].min()) if (spans > 0).any() else 1.0
        if wide <= 0.0:
            return float("inf")
        out += dk * deg * float(np.linalg.norm(steps, axis=-1).max()) / wide
    return out


def _opened(s: Geom_BSplineSurface) -> Geom_BSplineSurface:
    """The same surface without a period."""
    s = Geom_BSplineSurface.DownCast(s.Copy())
    s.SetUNotPeriodic()
    s.SetVNotPeriodic()
    return s


def _spline_bound(fa, fb) -> float | None:
    """Bound of ``|S_a(u, v) - S_b(u, v)|`` for two B-splines of the same structure. In a file a
    closed wall begins where its face does (``stepfile.writable``), so the two are also compared
    begun there; the other one as it is first, since the rounding of a file can leave a face a
    hair before its surface."""
    if _bspline(fa) is None or _bspline(fb) is None:
        return None
    begun = begun_at_face(fa)
    for a, b in ((begun, fb), (begun, begun_at_face(fb)), (fa, fb)):
        if (off := _alike_bound(a, b)) is not None:
            return off
    return None


def _alike_bound(fa, fb) -> float | None:
    """The same for the two as they are. A STEP reader makes a closed surface periodic."""
    sa, sb = _bspline(fa), _bspline(fb)
    if any(getattr(sa, x)() != getattr(sb, x)() for x in ("IsUPeriodic", "IsVPeriodic")):
        box, ends = np.array(uv_bounds(fa)), np.array(sa.Bounds())
        room = KNOT_REL * np.repeat(ends[1::2] - ends[::2], 2)
        if (np.abs(np.clip(box, *np.repeat(ends.reshape(2, 2).T, 2, axis=1)) - box) > room).any():
            return None  # they go on differently past their ends
        sa, sb = _opened(sa), _opened(sb)
    if not _same_structure(sa, sb):
        return None
    Pa, Pb = splines.poles(sa), splines.poles(sb)
    # (a surface written rational with unit weights may come back without any)
    off = weight_term(splines.weights(sa), splines.weights(sb), Pa)
    if off is None:
        return None
    return off + float(np.linalg.norm(Pa - Pb, axis=-1).max()) + _knot_term(sa, sb, Pa)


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
    u0, u1, v0, v1 = uv_bounds(fa)
    origin = pa.Location()
    reach = max(A.Value(float(u), float(v)).Distance(origin)
                for u in np.linspace(u0, u1, 5) for v in np.linspace(v0, v1, 5))  # fmt: skip
    reach += float(np.abs(ra).sum())
    d_rad = float(np.abs(ra - rb).sum()) * max(1.0, reach)  # a semi-angle change moves by reach
    return float(d_loc + d_rad + 2.0 * reach * d_ax)


def _whatever_frame(fa, fb) -> float | None:
    """Bound of the distance of the points of face ``a`` from the surface of face ``b`` for two
    analytic surfaces of one type, whose frames may be turned, moved along the surface or of
    another hand: shift of the axis (the plane, the centre, the apex), its angle times the reach
    of the face from there, and the change of the radii. ``None`` for other types."""
    A, B = BRepAdaptor_Surface(fa, True), BRepAdaptor_Surface(fb, True)
    t = A.GetType()
    if t != B.GetType() or t not in _ANALYTIC:
        return None
    ga, gb = _ANALYTIC[t](A), _ANALYTIC[t](B)
    za, zb = (np.array(g.Position().Direction().Coord()) for g in (ga, gb))
    oa, ob = (np.array((g.Apex() if t == GeomAbs_Cone else g.Position().Location()).Coord())
              for g in (ga, gb))  # fmt: skip
    turned = 2.0 * np.arcsin(0.5 * min(np.linalg.norm(za - zb), np.linalg.norm(za + zb)))
    along = float((oa - ob) @ zb)
    shift = np.linalg.norm(oa - ob - along * zb) if t == GeomAbs_Cylinder else (
        abs(along) if t == GeomAbs_Plane else np.linalg.norm(oa - ob))  # fmt: skip
    if t in (GeomAbs_Sphere, GeomAbs_Torus):
        size = abs(ga.Radius() - gb.Radius()) if t == GeomAbs_Sphere else (
            abs(ga.MajorRadius() - gb.MajorRadius()) + abs(ga.MinorRadius() - gb.MinorRadius())
        )  # fmt: skip
        reach = 0.0 if t == GeomAbs_Sphere else ga.MajorRadius() + ga.MinorRadius()
        return float(shift + reach * turned + size)
    u0, u1, v0, v1 = uv_bounds(fa)  # the farthest points lie at the ends of v
    reach = max(np.linalg.norm(np.array(A.Value(float(u), float(v)).Coord()) - oa)
                for u in np.linspace(u0, u1, 5) for v in (v0, v1))  # fmt: skip
    size = 0.0 if t == GeomAbs_Plane else (
        abs(ga.Radius() - gb.Radius()) if t == GeomAbs_Cylinder else
        reach * abs(abs(ga.SemiAngle()) - abs(gb.SemiAngle())))  # fmt: skip
    return float(shift + reach * turned + size)


def _dir_diff(a, b) -> float:
    return float(np.linalg.norm(np.array(a.Coord()) - np.array(b.Coord())))


def _swept_bound(fa, fb) -> float | None:
    """Bound of ``|S_a(u, v) - S_b(u, v)|`` over face ``a``'s (u, v) box for two extrusions or two
    surfaces of revolution: that of their profiles, and the change of the direction times the way
    along it; or twice the shift of the axis beside itself and twice its change times the reach of
    the profile from it. ``None`` for others and for profiles without a bound."""
    A, B = (surface_form(BRep_Tool.Surface(f)) for f in (fa, fb))
    if A is None or B is None or A.kind != B.kind or A.curve is None:
        return None
    bounds = uv_bounds(fa)
    along, way = (bounds[2:], bounds[:2]) if A.kind == "revolution" else (bounds[:2], bounds[2:])
    off = curve_bound(A.curve, B.curve, *along)
    if off is None:
        return None
    turned = float(np.linalg.norm(A.z - B.z))
    if A.kind == "extrusion":
        return off + turned * max(map(abs, way))
    if A.curve.kind == "bspline":
        reach = float(np.linalg.norm(A.curve.poles - A.o, axis=1).max())
    else:
        lo, hi = A.curve.reach(*along)
        reach = float(np.linalg.norm(np.maximum(np.abs(lo - A.o), np.abs(hi - A.o))))
    shift = A.o - B.o
    return off + 2.0 * float(np.linalg.norm(shift - shift @ B.z * B.z)) + 2.0 * turned * reach


def _same_parameters(fa, fb) -> float | None:
    """The bound of ``|S_a(u, v) - S_b(u, v)|`` over face ``a``'s (u, v) box, if there is one."""
    for bound in (_spline_bound, _analytic_bound, _swept_bound):
        if (off := bound(fa, fb)) is not None:
            return off
    return None


def surface_deviation(a: ShapeHandle, b: ShapeHandle, n_grid: int = 9,
                      match: Sequence[int] | None = None) -> list[tuple[float, str]]:  # fmt: skip
    """Per face ``(deviation mm, basis)`` of the surface of ``b`` from that of ``a`` (same entity
    order, or face ``k`` of ``a`` is ``match[k]`` of ``b``; negative: there is none, infinitely far
    and ``none``). ``basis`` is ``exact``: B-splines of the same structure up to STEP rounding (the
    largest pole difference plus a bound of what the rounding of knots and weights does), analytic
    surfaces of the same type (frame and radius bound), swept ones (``_swept_bound``) or offsets of
    these (``offsetgeom``); else ``sampled`` (grid over the face's (u, v) box, both evaluated at the
    same (u, v)): that proves nothing about the places between."""
    out: list[tuple[float, str]] = []
    ia, ib = a.index, b.index
    there = range(len(ib.faces)) if match is None else match
    with occ_guard("surface_deviation"):
        for fa_id, k in zip(ia.faces, there, strict=True):
            if k < 0:
                out.append((float("inf"), "none"))
                continue
            fa, fb = ia.face(fa_id), ib.face(ib.faces[k])
            bound = _same_parameters(fa, fb)
            if bound is None:
                bound = offset_bound(fa, fb, _same_parameters)
            if bound is not None:
                out.append((bound, "exact"))
                continue
            u0, u1, v0, v1 = uv_bounds(fa)
            Sa, Sb = BRep_Tool.Surface(fa), BRep_Tool.Surface(fb)
            d = 0.0
            for u in np.linspace(u0, u1, n_grid):
                for v in np.linspace(v0, v1, n_grid):
                    d = max(d, Sa.Value(float(u), float(v)).Distance(Sb.Value(float(u), float(v))))
            out.append((float(d), "sampled"))
    return out


def trim_change(a: ShapeHandle, b: ShapeHandle, edge_map=None, face_map=None
                ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Per face, in mm on the surface: how far the trimming curves of ``b`` leave those of ``a``
    sideways, and how far their ends lie from the ends of those (edge ``e`` of ``a`` is
    ``edge_map[e]`` of ``b``, face ``k`` is ``face_map[k]``; infinitely far where that is negative:
    there is none). A curve that was only parametrised anew does neither: it bounds the same part
    of the surface. One that lies whole periods of a closed surface away is not sideways, its
    points are the same; its ends are that far off. Compared at one point more than the degree, at
    least four, of every span
    between the knots of either curve (``compared``; report 39: at two for each pole a bulge of
    0.015 mm between two of them was missed): two of one parametrisation that agree there are the
    same; for others these are samples."""
    ia, ib = a.index, b.index
    aside, slipped = np.zeros((2, len(ia.faces)))
    with occ_guard("trim_change"):
        for e, fs in enumerate(ia.edge_faces):
            for f in dict.fromkeys(fs):
                k = e if edge_map is None else edge_map[e]
                there = f if face_map is None else face_map[f]
                if k < 0 or there < 0:
                    aside[f] = slipped[f] = np.inf
                    continue
                ours = _forms(ia.edge(ia.edges[e]), ia.face(ia.faces[f]))
                for curve in _forms(ib.edge(ib.edges[k]), ib.face(ib.faces[there])):
                    on = [BRep_Tool.Surface(x.face(x.faces[i])) for x, i in ((ia, f), (ib, there))]
                    got = [_apart(on, old, curve) for old in ours]  # two along a seam
                    off, end = min(got, key=max)
                    aside[f], slipped[f] = max(aside[f], off), max(slipped[f], end)
    return aside, slipped


def trimming(handle: ShapeHandle, k: int) -> tuple[Any, dict[int, list[tuple]]]:
    """The surface of face ``k`` as ``surfnet.span`` takes it (``None``: of another kind), and per
    edge its trimming curves there with the edge's range (``_forms``; two along a seam)."""
    ix, out = handle.index, {}
    face = ix.face(ix.faces[k])
    with occ_guard("trimming"):
        for e, fs in enumerate(ix.edge_faces):
            if k in fs and not ix.flags[(e, k)].degenerate:
                out[e] = _forms(ix.edge(ix.edges[e]), face)
        return surface_form(BRep_Tool.Surface(face)), out


def _forms(edge, face) -> list[tuple]:
    """``(curve, first, last)`` of the edge's trimming curves on the face."""
    curves, (t0, t1) = stored_pcurves(edge, face)
    forms = [(None if c is None else pcurve_form(c), t0, t1) for c in curves]
    if any(form is None for form, *_ in forms):
        raise RuntimeError("an edge without a trimming curve, or one of an unknown kind")
    return forms


def _apart(surfaces, old, new) -> tuple[float, float]:
    """Largest distance of points of the curve ``new`` from the curve ``old``, and of its ends
    from the ends of that one, in mm on the first one of the two surfaces they belong to."""
    (co, a0, a1), (cn, b0, b1) = old, new
    x = compared(old, new)
    Q, s = cn.at(b0 + x * (b1 - b0))[0], a0 + x * (a1 - a0)
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    size = np.zeros(2)  # mm for a unit of u and of v: the largest at some points
    for u, v in Q[:: max(1, len(Q) // 8)].tolist():
        surfaces[0].D1(u, v, p, du, dv)
        size = np.maximum(size, [du.Magnitude(), dv.Magnitude()])
    P = co.at(s)[0]
    d = np.linalg.norm((Q - P) * size, axis=1)
    ends = float(max(d[0], d[-1]))
    if d.max() > SAME_PLACE_MM:
        if (turns := _turns(surfaces, (Q - P).mean(axis=0))).any():
            Q = Q - turns
            d = np.linalg.norm((Q - P) * size, axis=1)
        d = np.minimum(d, nearest(co, a0, a1, Q, s, size))
    return float(d.max()), ends


def _turns(surfaces, step: np.ndarray) -> np.ndarray:
    """The whole periods nearest to a step in the parameters, where one of the surfaces is closed
    (a STEP reader may close the other one)."""
    out = np.zeros(2)
    for s in map(splines.untrimmed, surfaces):
        u0, u1, v0, v1 = s.Bounds()
        for i, closed, period in ((0, s.IsUClosed(), u1 - u0), (1, s.IsVClosed(), v1 - v0)):
            if closed and not out[i]:
                out[i] = round(step[i] / period) * period
    return out


__all__ = [
    "edge_points",
    "face_boxes",
    "face_centre",
    "face_pair_deviation",
    "surface_deviation",
    "surface_distance",
    "trim_change",
    "trimming",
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


def surface_distance(a: ShapeHandle, ka: int, b: ShapeHandle, kb: int,
                     deflection_mm: float) -> tuple[float, str]:  # fmt: skip
    """How far the surfaces of face ``ka`` of ``a`` and face ``kb`` of ``b`` are from each other,
    whatever parameters they have (a STEP reader returns a plane of the other hand, and its (u, v)
    then names another point): ``exact``, a bound (two splines of the same structure, two analytic
    surfaces of one type, a torus and a surface of revolution), or ``points``,
    ``face_pair_deviation``."""
    fa, fb = a.index.face(a.index.faces[ka]), b.index.face(b.index.faces[kb])
    with occ_guard("surface_distance"):
        bounds = [_spline_bound(fa, fb), _whatever_frame(fa, fb), _whatever_frame(fb, fa),
                  torus_bound(fa, fb)]  # fmt: skip
    known = [x for x in bounds if x is not None]
    if known:
        return max(known), "exact"
    return face_pair_deviation(a, ka, b, kb, deflection_mm), "points"


def face_pair_deviation(a: ShapeHandle, ka: int, b: ShapeHandle, kb: int,
                        deflection_mm: float) -> float:  # fmt: skip
    """Largest exact distance from the tessellation nodes of face ``ka`` of ``a`` to face ``kb``
    of ``b`` and back (``inf`` if a face has no tessellation or a query fails). At the rim the
    nodes lie on the edges, which belong to the faces."""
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
