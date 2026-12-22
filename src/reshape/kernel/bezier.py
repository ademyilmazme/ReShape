"""Bezier patches of faces and polylines of edges for the exact hull test of S4 (1.1).

``face_patches`` converts a face's surface over its (u, v) bounds into a B-spline (the
surface itself when it already is one; ``GeomConvert`` for analytic surfaces: an exact
rational representation) and splits it into its Bezier patches
(``GeomConvert_BSplineSurfaceToBezierSurface``,
exact knot insertion). Each patch lies in the convex hull of its control points when every
weight is positive (convex hull property of rational Bezier patches); the caller checks the
weights. The face location is applied (``BRep_Tool.Surface`` with one argument).

The trimmed domain is described by polylines of the face's pcurves in (u, v) with a bound of
the pcurves' distance from them (``curvehull``): the caller keeps a patch when a point of its
(u, v) rectangle lies inside the polygon (even-odd rule) or a segment, grown by its bound, meets
it. It only decides which patches are examined, never a distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepTools import BRepTools_WireExplorer, breptools
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.Geom import Geom_BSplineSurface, Geom_RectangularTrimmedSurface
from OCC.Core.GeomConvert import GeomConvert_BSplineSurfaceToBezierSurface, geomconvert
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_REVERSED, TopAbs_VERTEX, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from ..core.errors import KernelError
from ..geometry.bernstein import restricted
from .curvehull import pcurve_chords
from .guard import _kernel_error, occ_guard
from .shapes import ShapeHandle

PCURVE_SAMPLES = 768  # of a pcurve without a Bezier form, uniform in its parameter
TRIM_SAG_REL = 2e-5  # largest distance of the trimming polygon, of the (u, v) ranges
# ... and in mm: the domain test grows the polygon by its sag, so two faces that continue each
# other overlap by as much, which must stay well below ``sharedband.TIGHT_MM``
TRIM_SAG_MM = 5e-5
PIECE = 0.125 * math.pi  # largest periodic piece converted at once (positive weights)
PARAM_SAMPLES = 33  # per direction, measuring the conversion's parametrisation error
PARAM_SAFETY = 1.5
CLOSE_GAP_REL = 1e-3  # largest gap between consecutive pcurves closed, of the (u, v) ranges
FLAT_WEIGHT = 1e-12  # weights equal to this are one: moves a surface by as little of its size
EXTEND_REL = 0.5  # a trimming curve beyond a spline surface's range, of the end patch's width
COVER_TOL_REL = 1e-4  # pcurve overshoot of the patch cover accepted, of the (u, v) span
ARC_ERROR = 1e-9  # radians or mm: rounding of the closed form of a rational arc's angle
PARAM_DEGENERATE_REL = 1e-4  # a parameter direction this much slower than its fastest collapses


@dataclass(frozen=True, slots=True)
class FacePatches:
    """Bezier patches of one face: homogeneous control points ``(n, du + 1, dv + 1, 4)``
    (``w x, w y, w z, w``), their (u, v) rectangles ``(n, 4)`` (u0, u1, v0, v1), the sampled
    trimming boundary as segments ``(m, 2, 2)`` with their sag, and the face's (u, v) bounds.

    Rectangles of a B-spline face are exact in its own parameters (de Casteljau at 0.5 splits
    at the parameter midpoint). The rational conversion of a periodic direction of an analytic
    surface is not linear in the angle: ``perr`` bounds that position error (1 % of the
    piece is measured (``_param_error``)."""

    ctrl: np.ndarray
    rect: np.ndarray
    trim: np.ndarray
    bounds: tuple[float, float, float, float]
    perr: np.ndarray  # (n, 2): bound of the error of a rectangle's (u, v) position
    tsag: np.ndarray  # (m,): distance of each trimming segment from its pcurve
    # per direction: the ends of the arcs that were converted one by one, where the parameter
    # is an angle and each arc one rational Bezier piece (``None``: the parameter is linear)
    arcs: tuple[np.ndarray | None, np.ndarray | None] = (None, None)

    def native(self, rect: np.ndarray) -> np.ndarray:
        """Rectangles in the face's own parameters. Subdivision halves a rational arc at the
        middle of its Bezier parameter ``t``, which is not the middle of the angle: the point
        of the arc of opening ``2 h`` at ``t`` is at the angle ``2 atan(t sin h / (1 - t + t cos
        h))`` (its half-angle form ``(1 - t) + t e^{ih}``, squared). Exact, where the linear
        map was off by up to ``perr`` and kept cells outside the face (SimJEB 417, 0.06 mm)."""
        if self.arcs[0] is None and self.arcs[1] is None:
            return rect
        out = np.array(rect, float)
        for c, ends in ((0, self.arcs[0]), (2, self.arcs[1])):
            if ends is None:
                continue
            mid = 0.5 * (rect[:, c] + rect[:, c + 1])
            k = np.clip(np.searchsorted(ends, mid, side="right") - 1, 0, len(ends) - 2)
            a, w = ends[k], ends[k + 1] - ends[k]
            for col in (c, c + 1):
                t = np.clip((rect[:, col] - a) / w, 0.0, 1.0)
                h = 0.5 * w
                out[:, col] = a + 2.0 * np.arctan2(t * np.sin(h), 1.0 - t + t * np.cos(h))
        return out


def _bspline_over_bounds(surface, u0: float, u1: float, v0: float, v1: float):
    try:
        bs = Geom_BSplineSurface.DownCast(surface)
    except TypeError:  # pythonocc raises on a type mismatch
        bs = None
    if bs is not None:
        bs = Geom_BSplineSurface.DownCast(bs.Copy())
        su0, su1, sv0, sv1 = bs.Bounds()
        a0, a1 = max(u0, su0), min(u1, su1)
        b0, b1 = max(v0, sv0), min(v1, sv1)
        if a1 > a0 and b1 > b0 and (a0 > su0 or a1 < su1 or b0 > sv0 or b1 < sv1):
            bs.Segment(a0, a1, b0, b1)
        return bs
    trimmed = Geom_RectangularTrimmedSurface(surface, u0, u1, v0, v1)
    return geomconvert.SurfaceToBSplineSurface(trimmed)


def _sampled_pcurve(c2d, f: float, last: float, tol: np.ndarray):
    """Segments ``a -> b`` of a pcurve within ``tol`` (per direction) and, per segment, how far
    the pcurve may lie from it, in (u, v) units: a bound (``curvehull``), or the measured
    midpoint deviation, doubled, of a pcurve that has no Bezier form with positive weights."""
    try:
        return pcurve_chords(c2d, f, last, tol)
    except (ValueError, RuntimeError):
        t = np.linspace(f, last, 2 * PCURVE_SAMPLES + 1)
        x = np.array([[q.X(), q.Y()] for q in (c2d.Value(float(s)) for s in t)])
        a, b = x[:-2:2], x[2::2]
        return a, b, 2.0 * np.linalg.norm(x[1::2] - 0.5 * (a + b), axis=1)


def _trim_tolerance(surface, bounds) -> np.ndarray:
    """``TRIM_SAG_MM`` in units of u and of v (by the fastest parameter speed of a grid of
    points), at most ``TRIM_SAG_REL`` of the ranges."""
    u0, u1, v0, v1 = bounds
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    speed = np.zeros(2)
    for u in np.linspace(u0, u1, 7):
        for v in np.linspace(v0, v1, 7):
            surface.D1(float(u), float(v), p, du, dv)
            speed = np.maximum(speed, (du.Magnitude(), dv.Magnitude()))
    rel = TRIM_SAG_REL * np.array([max(u1 - u0, 1e-12), max(v1 - v0, 1e-12)])
    return np.minimum(rel, TRIM_SAG_MM / np.maximum(speed, 1e-12))


def _wire_polygons(face, scale: np.ndarray, tol: np.ndarray) -> tuple[list, list] | None:
    """Sampled pcurves wire by wire in traversal order (``BRepTools_WireExplorer``), each wire
    closed in the parameter plane (R7): consecutive pcurves of a valid wire meet at their vertex
    only within its tolerance, and a STEP re-import leaves such gaps (SimJEB 515, face 78: the
    end of one pcurve and the start of the next 1e-4 apart in v). The even-odd rule of an open
    polygon is undefined; it classified the whole strip between the two ends as inside, so
    patches 0.046 mm beyond the trimmed face were examined as part of it and the hull test of
    S4 could not separate them from the neighbouring face. A gap is closed by its segment (sag
    0) when it is below ``CLOSE_GAP_REL`` of the (u, v) ranges, the vertex scale; a larger gap
    (a period shift, an unsewn wire) returns ``None`` and the pcurves are taken edge by edge as
    before. A closing segment lies on the boundary of the region the wire bounds within the
    vertex tolerance, so the test stays conservative (it only selects patches)."""
    segs, sags = [], []
    wires = TopExp_Explorer(face, TopAbs_WIRE)
    n_wire_edges = 0
    while wires.More():
        wire = topods.Wire(wires.Current())
        wires.Next()
        ends: list[tuple[np.ndarray, np.ndarray]] = []
        ex = BRepTools_WireExplorer(wire, face)
        while ex.More():
            edge = ex.Current()
            ex.Next()
            n_wire_edges += 1
            c2d, f, last = BRep_Tool.CurveOnSurface(edge, face)
            if c2d is None:
                return None
            a, b, sag = _sampled_pcurve(c2d, f, last, tol)
            if edge.Orientation() == TopAbs_REVERSED:
                a, b, sag = b[::-1], a[::-1], sag[::-1]
            segs.append(np.stack([a, b], axis=1))
            sags.append(sag)
            ends.append((a[0], b[-1]))
        for (_, end), (start, _) in zip(ends, ends[1:] + ends[:1], strict=True):
            gap = (start - end) / scale
            if np.abs(gap).max() > CLOSE_GAP_REL:
                return None
            if np.abs(gap).max() > 0.0:
                segs.append(np.stack([end, start])[None])
                sags.append(np.zeros(1))
    n_edges = 0
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        n_edges += 1
        exp.Next()
    if n_wire_edges != n_edges:  # the explorer skipped edges (an unordered wire)
        return None
    return segs, sags


def _trim_segments(face, bounds) -> tuple[np.ndarray, np.ndarray]:
    u0, u1, v0, v1 = bounds
    scale = np.array([max(u1 - u0, 1e-12), max(v1 - v0, 1e-12)])
    tol = _trim_tolerance(BRep_Tool.Surface(face), bounds)
    try:
        closed = _wire_polygons(face, scale, tol)
    except RuntimeError:
        closed = None
    if closed is not None and closed[0]:
        return np.concatenate(closed[0]), np.concatenate(closed[1])
    segs, sags = [], []
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        try:
            c2d, f, last = BRep_Tool.CurveOnSurface(edge, face)
        except RuntimeError:
            continue
        if c2d is None:
            continue
        a, b, sag = _sampled_pcurve(c2d, f, last, tol)
        segs.append(np.stack([a, b], axis=1))
        sags.append(sag)
    if not segs:
        return np.zeros((0, 2, 2)), np.zeros(0)
    return np.concatenate(segs), np.concatenate(sags)


def _fail(k: int, what: str):
    return _kernel_error(
        "KERNEL.NOT_DONE", "bezier_patches", f"face {k}: {what}", (), stage="kernel"
    )


def _pieces(lo: float, hi: float, periodic: bool) -> list[tuple[float, float]]:
    """Split a periodic direction into pieces of at most a sixteenth of a turn (positive weights,
    nearly linear parametrisation of the rational conversion)."""
    if not periodic or hi - lo <= PIECE:
        return [(lo, hi)]
    n = int(np.ceil((hi - lo) / PIECE - 1e-9))
    t = np.linspace(lo, hi, n + 1)
    return list(zip(t[:-1], t[1:], strict=True))


def _ends(pieces: list[tuple[float, float]]) -> np.ndarray:
    return np.array([pieces[0][0], *(b for _a, b in pieces)])


def _bezier(bs, k: int, max_patches: int) -> tuple[np.ndarray, np.ndarray]:
    conv = GeomConvert_BSplineSurfaceToBezierSurface(bs)
    nu, nv = conv.NbUPatches(), conv.NbVPatches()
    if nu * nv > max_patches:
        raise _fail(k, f"{nu * nv} patches")
    uk = np.array(list(bs.UKnots()), float)
    vk = np.array(list(bs.VKnots()), float)
    du, dv = bs.UDegree(), bs.VDegree()
    ctrl = np.empty((nu * nv, du + 1, dv + 1, 4))
    rect = np.empty((nu * nv, 4))
    n = 0
    for i in range(1, nu + 1):
        for j in range(1, nv + 1):
            patch = conv.Patch(i, j)
            if patch.UDegree() != du or patch.VDegree() != dv:
                raise _fail(k, "patch degree")
            for a in range(du + 1):
                for b in range(dv + 1):
                    p = patch.Pole(a + 1, b + 1)
                    w = patch.Weight(a + 1, b + 1)
                    ctrl[n, a, b] = (w * p.X(), w * p.Y(), w * p.Z(), w)
            rect[n] = (uk[i - 1], uk[i], vk[j - 1], vk[j])
            n += 1
    w = ctrl[..., 3:]
    if np.ptp(w) <= FLAT_WEIGHT * np.abs(w).max():  # polynomial but for rounding
        ctrl = np.concatenate([ctrl[..., :3] / w, np.ones_like(w)], axis=-1)
    return ctrl, rect


def _extended(ctrl: np.ndarray, rect: np.ndarray, bounds):
    """The patches of a spline surface over ``bounds``, where a trimming curve leaves the
    surface's range: a STEP reader that projects an edge anew overshoots by the edge's
    tolerance (SimJEB 148, face 108: 0.6 % in v). OpenCascade evaluates the surface there with the
    polynomials of its last span, so the end patches go on, up to ``EXTEND_REL`` of their width.
    Until report 37 such a face was examined without its trimming."""
    for c, sign in ((0, -1), (1, 1), (2, -1), (3, 1)):
        last = sign * (sign * rect[:, c]).max()
        over = sign * (bounds[c] - last)
        end = np.flatnonzero(rect[:, c] == last)
        w = rect[end, c | 1] - rect[end, c & 2]
        if not over > 1e-12 * abs(bounds[c | 1] - bounds[c & 2]) or (over > EXTEND_REL * w).any():
            continue
        t, one = over / w, np.ones(len(end))
        a, b = (-t, one) if sign < 0 else (0.0 * one, one + t)
        ext = restricted(ctrl[end], 1 + c // 2, a, b)
        if (ext[..., 3] > 0.0).all():
            ctrl, rect = ctrl.copy(), rect.copy()
            ctrl[end], rect[end, c] = ext, bounds[c]
    return ctrl, rect


def face_patches(handle: ShapeHandle, k: int, max_patches: int = 40000) -> FacePatches:
    """Bezier patches of face ``k`` (index order). ``KernelError`` when the surface cannot be
    converted or has more than ``max_patches`` patches. Patches of an analytic surface come
    from conversions of quarter-turn pieces of the (u, v) bounds; they all have the same
    degrees (the conversion of one surface type)."""
    idx = handle.index
    with occ_guard("bezier_patches"):
        face = idx.face(idx.faces[k])
        u0, u1, v0, v1 = breptools.UVBounds(face)
        surface = BRep_Tool.Surface(face)
        try:
            bspline = Geom_BSplineSurface.DownCast(surface) is not None
        except TypeError:  # pythonocc raises on a type mismatch
            bspline = False
        arcs: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
        if bspline:
            c, r = _bezier(_bspline_over_bounds(surface, u0, u1, v0, v1), k, max_patches)
            if not (surface.IsUPeriodic() or surface.IsVPeriodic()):
                own = _trim_segments(face, (u0, u1, v0, v1))[0]
                if len(own):  # ``UVBounds`` cuts some curves off at the surface's range
                    (a0, b0), (a1, b1) = own.min((0, 1)), own.max((0, 1))
                    u0, u1, v0, v1 = (float(x) for x in (min(u0, a0), max(u1, a1), min(v0, b0),
                                                         max(v1, b1)))  # fmt: skip
                c, r = _extended(c, r, (u0, u1, v0, v1))
            parts = [(c, r, np.zeros((len(r), 2)))]
        else:
            parts = []
            # R7: a sphere's v is an angle too (not periodic): up to a half turn in one rational
            # piece, whose parametrisation error (0.024 rad over a quarter turn, SimJEB 22, face
            # 476) grew every rectangle beyond the trimmed face
            sphere = surface.IsKind("Geom_SphericalSurface")
            v_angle = surface.IsVPeriodic() or sphere
            # a sphere's v ends at the poles; a STEP re-import gave v1 = pi/2 + 1e-13, which the
            # conversion rejects (SimJEB 446 round trip, face 305): the range is the surface's
            w0, w1 = (max(v0, -0.5 * math.pi), min(v1, 0.5 * math.pi)) if sphere else (v0, v1)
            pu, pv = _pieces(u0, u1, surface.IsUPeriodic()), _pieces(w0, w1, v_angle)
            exact = surface.IsKind("Geom_ElementarySurface")
            for a0, a1 in pu:
                for b0, b1 in pv:
                    bs = _bspline_over_bounds(surface, a0, a1, b0, b1)
                    if bs is None:
                        raise _fail(k, "no B-spline form")
                    c, r = _bezier(bs, k, max_patches)
                    # the conversion may shift a periodic range by whole periods: map the
                    # piece's knot range back onto the piece (a0, a1) x (b0, b1)
                    one = len(c) == 1  # each arc one Bezier piece: its angle is known
                    exact = exact and one
                    err = _param_error(surface, bs, (a0, a1, b0, b1))
                    parts.append((c, _remap(r, (a0, a1, b0, b1)), np.tile(err, (len(r), 1))))
            if exact:
                arcs = (_ends(pu) if surface.IsUPeriodic() else None,
                        _ends(pv) if v_angle else None)  # fmt: skip
                parts = [(c, r, np.full_like(e, ARC_ERROR)) for c, r, e in parts]
        shapes = {p[0].shape[1:] for p in parts}
        if len(shapes) != 1:
            raise _fail(k, "mixed patch degrees")
        ctrl = np.concatenate([p[0] for p in parts])
        rect = np.concatenate([p[1] for p in parts])
        perr = np.concatenate([p[2] for p in parts])
        trim, tsag = _trim_segments(face, (u0, u1, v0, v1))
        # the trimming test is only used when the rectangles cover the face's (u, v) bounds in
        # the pcurves' own parametrisation (a pcurve in another period would drop patches the
        # face holds); otherwise every patch is examined. R7: a pcurve may overshoot the
        # B-spline's box by a tolerance-level amount (SimJEB 348, face 6: 7.8e-6 in u of a
        # 1.57 range), which switched the test off and left the untrimmed surface near the
        # neighbouring face to the hull test. The points beyond the box are not patches either
        # way; the cover is checked to ``COVER_TOL_REL`` of the span, far below any period.
        span = max(u1 - u0, v1 - v0, 1e-12)
        tol = COVER_TOL_REL * span
        covered = (
            rect[:, 0].min() <= u0 + tol
            and rect[:, 1].max() >= u1 - tol
            and rect[:, 2].min() <= v0 + tol
            and rect[:, 3].max() >= v1 - tol
        )
        if not covered or not len(trim):
            trim, tsag = np.zeros((0, 2, 2)), np.zeros(0)
    return FacePatches(ctrl, rect, trim, (u0, u1, v0, v1), perr, tsag, arcs)


def _param_error(surface, bs, piece) -> tuple[float, float]:
    """Measured position error of the linear map between the conversion's parameters and the
    surface's own (u, v) over one piece: B-spline points at a grid of its parameters, inverted
    on the analytic surface (``ShapeAnalysis_Surface.ValueOfUV``), against the linear map;
    times ``PARAM_SAFETY``. Zero in a direction the conversion keeps linear."""
    a0, a1, b0, b1 = piece
    su0, su1, sv0, sv1 = bs.Bounds()
    sa = ShapeAnalysis_Surface(surface)
    g = np.linspace(0.0, 1.0, PARAM_SAMPLES)
    grid = [(x, y) for x in g for y in g]
    if surface.IsKind("Geom_ElementarySurface"):
        # R7 (speed): the conversion of a plane, cylinder, cone, sphere or torus is a tensor
        # product of circle-arc (or linear) maps, so the u error depends on u only and the v
        # error on v only: three rows and three columns measure what the full grid does
        cut = (0.25, 0.5, 0.75)
        grid = [(x, y) for x in g for y in cut] + [(x, y) for x in cut for y in g]
    rows = []
    p, d1u, d1v = gp_Pnt(), gp_Vec(), gp_Vec()
    for x, y in grid:
        pnt = bs.Value(su0 + x * (su1 - su0), sv0 + y * (sv1 - sv0))
        uv = sa.ValueOfUV(pnt, 1e-9)
        du = uv.X() - (a0 + x * (a1 - a0))
        dv = uv.Y() - (b0 + y * (b1 - b0))
        if surface.IsUPeriodic():
            per = surface.UPeriod()
            du -= per * round(du / per)
        if surface.IsVPeriodic():
            per = surface.VPeriod()
            dv -= per * round(dv / per)
        surface.D1(uv.X(), uv.Y(), p, d1u, d1v)
        rows.append((abs(du), abs(dv), d1u.Magnitude(), d1v.Magnitude()))
    # R7: a parameter is undefined where its direction collapses (a sphere's pole: every u is
    # the same point, and the inversion returned u 4.7 off, which grew every rectangle of the
    # face over its whole range; SimJEB 22, face 476). Such samples carry no position error in
    # that parameter; the conversion of a surface of revolution maps u independently of v (and
    # v of u), so the other samples measure it.
    arr = np.array(rows)
    err = [0.0, 0.0]
    for c in (0, 1):
        speed = arr[:, 2 + c]
        ok = speed > PARAM_DEGENERATE_REL * float(speed.max(initial=0.0))
        err[c] = float(arr[ok, c].max(initial=0.0)) if ok.any() else float(arr[:, c].max())
    tol = 1e-9 * max(a1 - a0, b1 - b0, 1.0)
    return (PARAM_SAFETY * err[0] + tol, PARAM_SAFETY * err[1] + tol)


def _remap(rect: np.ndarray, target: tuple[float, float, float, float]) -> np.ndarray:
    out = rect.copy()
    for c in (0, 2):
        lo, hi = rect[:, c].min(), rect[:, c + 1].max()
        t0, t1 = target[c], target[c + 1]
        scale = (t1 - t0) / (hi - lo) if hi > lo else 1.0
        out[:, c] = t0 + (rect[:, c] - lo) * scale
        out[:, c + 1] = t0 + (rect[:, c + 1] - lo) * scale
    return out


def _normals_on_edge(face, edge, t: np.ndarray) -> np.ndarray:
    c2d, _f, _l = BRep_Tool.CurveOnSurface(edge, face)
    surf = BRep_Tool.Surface(face)
    out = np.full((len(t), 3), np.nan)
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    for n, x in enumerate(t):
        uv = c2d.Value(float(x))
        surf.D1(uv.X(), uv.Y(), p, du, dv)
        nv = du.Crossed(dv)
        m = nv.Magnitude()
        if m > 1e-12:
            out[n] = (nv.X() / m, nv.Y() / m, nv.Z() / m)
    return -out if face.Orientation() == TopAbs_REVERSED else out


def edge_wedge_deg(handle: ShapeHandle, e: int, i: int, j: int, n: int = 33) -> float | None:
    """Smallest angle between faces ``i`` and ``j`` along their shared edge ``e``: 180 deg minus
    the angle between their oriented normals at ``n`` edge points (pcurve parameters); ``None``
    where it cannot be evaluated."""
    idx = handle.index
    try:
        with occ_guard("edge_wedge"):
            edge = idx.edge(idx.edges[e])
            curve = BRepAdaptor_Curve(edge)
            t = np.linspace(curve.FirstParameter(), curve.LastParameter(), n)
            na = _normals_on_edge(idx.face(idx.faces[i]), edge, t)
            nb = _normals_on_edge(idx.face(idx.faces[j]), edge, t)
    except KernelError:
        return None
    ok = np.isfinite(na).all(1) & np.isfinite(nb).all(1)
    if not ok.any():
        return None
    cos = np.clip(np.einsum("ij,ij->i", na[ok], nb[ok]), -1.0, 1.0)
    return float(180.0 - np.degrees(np.arccos(cos)).max())


def shared_vertex_points(handle: ShapeHandle, i: int, j: int) -> list[np.ndarray]:
    """Coordinates of the vertices that faces ``i`` and ``j`` share (this shape's geometry)."""
    idx = handle.index
    with occ_guard("shared_vertices"):
        sets = []
        for k in (i, j):
            m = TopTools_IndexedMapOfShape()
            topexp.MapShapes(idx.face(idx.faces[k]), TopAbs_VERTEX, m)
            sets.append([m.FindKey(n) for n in range(1, m.Size() + 1)])
        out = []
        for va in sets[0]:
            if any(va.IsSame(vb) for vb in sets[1]):
                out.append(np.array(BRep_Tool.Pnt(topods.Vertex(va)).Coord()))
    return out


def sharp_edge_samples(
    handle: ShapeHandle, spacing: float, max_wedge_deg: float = 150.0
) -> tuple[np.ndarray, np.ndarray]:
    """Points about ``spacing`` apart and unit tangents along the edges between two faces that
    meet at less than ``max_wedge_deg`` (sharp edges; Mode 2 edge anchors)."""
    idx = handle.index
    pts, tans = [], []
    for e, faces in enumerate(idx.edge_faces):
        fs = sorted(set(faces))
        if len(fs) != 2:
            continue
        w = edge_wedge_deg(handle, e, fs[0], fs[1], n=9)
        if w is None or w >= max_wedge_deg:
            continue
        with occ_guard("sharp_edge_samples"):
            c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
            t0, t1 = c.FirstParameter(), c.LastParameter()
            n = max(2, int(np.ceil(GCPnts_AbscissaPoint.Length(c) / spacing)) + 1)
            p, v = gp_Pnt(), gp_Vec()
            for t in np.linspace(t0, t1, n):
                c.D1(float(t), p, v)
                if v.Magnitude() > 1e-12:
                    pts.append(p.Coord())
                    tans.append(
                        (v.X() / v.Magnitude(), v.Y() / v.Magnitude(), v.Z() / v.Magnitude())
                    )
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(pts, float), np.asarray(tans, float)


__all__ = [
    "FacePatches",
    "edge_wedge_deg",
    "face_patches",
    "shared_vertex_points",
    "sharp_edge_samples",
]
