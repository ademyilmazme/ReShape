"""The Bezier patches of a face hold all of it, whatever its trimming curves look like, and its box
holds it too (S4, 1.5). What is in no patch, or outside the outline, is compared with nothing: a
pin through that part of a face used to pass unseen."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeTorus
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import (
    Geom_BezierSurface,
    Geom_BSplineSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_RectangularTrimmedSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.Geom2d import Geom2d_Line
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_INTERNAL
from OCC.Core.TopoDS import TopoDS_Vertex, TopoDS_Wire

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import edge_frames, edge_wedge_deg, face_patches
from reshape.kernel.facegeom import face_boxes
from reshape.validation.trimdomain import domain_state

TURN = 2.0 * math.pi


def _bent(n: int = 4):
    """A curved surface over [0, 1] x [0, 1], 9 x 9 mm."""
    P = TColgp_Array2OfPnt(1, n, 1, n)
    for i in range(n):
        for j in range(n):
            x, y = 9.0 * i / (n - 1), 9.0 * j / (n - 1)
            P.SetValue(i + 1, j + 1, gp_Pnt(x, y, (x / 3 - 1.5) ** 2 - x * y / 30))
    return Geom_BezierSurface(P)


def _tube():
    """A cylinder of 1 mm height as a periodic B-spline surface."""
    ax = gp_Ax3(gp_Pnt(1.0, 2.0, 3.0), gp_Dir(0.3, 0.2, 1.0))
    s = Geom_RectangularTrimmedSurface(Geom_CylindricalSurface(ax, 5.0), 0.0, TURN, 0.0, 1.0)
    bs = geomconvert.SurfaceToBSplineSurface(s)
    assert bs.IsUPeriodic()
    return bs


def _wavy(n: int = 8, m: int = 5):
    """A cubic tube of simple knots, periodic over [0, 1]."""
    a, r = TURN * np.arange(n) / n, 3.0 + 0.3 * np.cos(2.0 * np.arange(n))
    P = TColgp_Array2OfPnt(1, n, 1, m)
    for i in range(n):
        for j in range(m):
            xy = r[i] * math.cos(a[i]), r[i] * math.sin(a[i])
            P.SetValue(i + 1, j + 1, gp_Pnt(*map(float, xy), 12.0 * j / (m - 1)))
    ku, mu = _knots(np.linspace(0.0, 1.0, n + 1), [1] * (n + 1))
    kv, mv = _knots([0.0, 0.5, 1.0], [4, 1, 4])
    return Geom_BSplineSurface(P, ku, kv, mu, mv, 3, 3, True, False)


def _knots(knots, mults):
    K, M = TColStd_Array1OfReal(1, len(knots)), TColStd_Array1OfInteger(1, len(knots))
    for i, (k, m) in enumerate(zip(knots, mults, strict=True), start=1):
        K.SetValue(i, float(k))
        M.SetValue(i, m)
    return K, M


def _polygon(surface, corners, *, begins=(), tol: float = 1e-7, inner=None) -> ShapeHandle:
    """The face of ``surface`` inside a polygon of (u, v) points. ``begins``: where the sides begin
    and end instead of at their corners, by number; ``inner``: an edge inside that bounds
    nothing."""
    bld, wire = BRep_Builder(), TopoDS_Wire()
    face = BRepBuilderAPI_MakeFace(surface, 1e-7).Face().EmptyCopied()
    made = []
    for c in corners:
        v = TopoDS_Vertex()
        bld.MakeVertex(v, surface.Value(*map(float, c)), tol)
        made.append(v)

    def side(a, b, va, vb):
        d = np.subtract(b, a)
        line = Geom2d_Line(gp_Pnt2d(*map(float, a)), gp_Dir2d(*map(float, d)))
        e = BRepBuilderAPI_MakeEdge(line, surface, va, vb, 0.0, float(np.linalg.norm(d))).Edge()
        breplib.BuildCurves3d(e)
        return e

    bld.MakeWire(wire)
    own = dict(begins)
    for n, a in enumerate(corners):
        m = (n + 1) % len(corners)
        bld.Add(wire, side(*own.get(n, (a, corners[m])), made[n], made[m]))
    bld.Add(face, wire)
    if inner is not None:
        ends = []
        for c in inner:
            v = TopoDS_Vertex()
            bld.MakeVertex(v, surface.Value(*c), 1e-7)
            ends.append(v)
        extra = TopoDS_Wire()
        bld.MakeWire(extra)
        bld.Add(extra, side(*inner, *ends).Oriented(TopAbs_INTERNAL))
        bld.Add(face, extra.Oriented(TopAbs_INTERNAL))
    return ShapeHandle.from_shape(face, "face")


def _over(surface, u0: float, u1: float, v0: float, v1: float) -> ShapeHandle:
    return ShapeHandle.from_shape(
        BRepBuilderAPI_MakeFace(surface, u0, u1, v0, v1, 1e-7).Face(), "face"
    )


def _value(P: np.ndarray, s: float, t: float) -> np.ndarray:
    """A point of a rational Bezier patch."""
    for x in (s, t):
        while len(P) > 1:
            P = (1.0 - x) * P[:-1] + x * P[1:]
        P = P[0]
    return P[:3] / P[3]


def _missed(h: ShapeHandle, uv: np.ndarray) -> list[tuple[float, float]]:
    """The points ``uv`` of face 0 that are in no patch, not where the surface has them, or that
    the outline puts outside."""
    fp = face_patches(h, 0)
    surface = BRep_Tool.Surface(h.index.face(h.index.faces[0]))
    out = []
    for u, v in uv:
        r = fp.rect
        at = np.flatnonzero((r[:, 0] <= u) & (u <= r[:, 1]) & (r[:, 2] <= v) & (v <= r[:, 3]))
        cell = np.array([[u, u, v, v]])
        here = len(at) and domain_state(cell, np.zeros((1, 2)), fp)[0][0]
        if here:
            k = at[0]
            s, t = (u - r[k, 0]) / (r[k, 1] - r[k, 0]), (v - r[k, 2]) / (r[k, 3] - r[k, 2])
            p = np.array(surface.Value(float(u), float(v)).Coord())
            here = np.linalg.norm(_value(fp.ctrl[k], s, t) - p) < 1e-8
        if not here:
            out.append((float(u), float(v)))
    return out


def _grid(u0, u1, v0, v1, n: int = 13) -> np.ndarray:
    u, v = (a + (b - a) * (np.arange(n) + 0.5) / n for a, b in ((u0, u1), (v0, v1)))
    return np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)


@pytest.mark.parametrize("make", [_tube, _wavy])
@pytest.mark.parametrize(
    ("first", "last"),
    [
        (0.76, 1.22),  # across the end of the period
        (-0.16, 0.11),
        (9e-18, 1.0),  # the whole turn, off the period's end by rounding
        (1e-13, 1.0),
        (0.16, 1.16),  # the whole turn from somewhere inside
        (0.0, 1.0),
        (0.32, 0.48),
    ],
)
def test_a_face_of_a_periodic_spline_surface_is_in_its_patches(make, first, last):
    surface = make()
    period = surface.UPeriod()
    h = _over(surface, first * period, last * period, 0.15, 0.85)
    a0, a1, b0, b1 = breptools.UVBounds(h.index.face(h.index.faces[0]))
    assert a1 - a0 == pytest.approx((last - first) * period, abs=1e-9)
    assert not _missed(h, _grid(a0, a1, b0, b1))


def test_a_bezier_surface_is_the_spline_it_is():
    h = _over(_bent(), 0.2, 0.9, 0.0, 1.0)
    fp = face_patches(h, 0)
    assert np.array_equal(fp.perr, np.zeros_like(fp.perr))  # known without any error
    assert not _missed(h, _grid(0.2, 0.9, 0.0, 1.0))


def _sheet(*knots, degree: int = 1, length: float = 4.0):
    """A curved sheet 9 mm wide, degree 1 across and ``degree`` along the simple knots ``knots``."""
    n = len(knots) + degree - 1
    P = TColgp_Array2OfPnt(1, 2, 1, n)
    for i in (0, 1):
        for j in range(n):
            y = length * j / (n - 1)
            P.SetValue(i + 1, j + 1, gp_Pnt(9.0 * i, y, 0.1 * y * (length - y) * (1 + i)))
    ku, mu = _knots([0.0, 1.0], [2, 2])
    kv, mv = _knots(knots, [degree + 1] + [1] * (len(knots) - 2) + [degree + 1])
    return Geom_BSplineSurface(P, ku, kv, mu, mv, 1, degree)


def test_a_spline_surface_of_nearly_no_range_is_in_its_patches():
    # 4 mm in 1e-10 of the parameter: the kernel makes no pieces of it, and then there was a
    # ValueError (SimJEB 259, a broken file)
    h = _over(_sheet(0.5, 0.5 + 1e-10), 0.0, 1.0, 0.5, 0.5 + 1e-10)
    ((u0, u1, v0, v1),) = face_patches(h, 0).rect
    assert (u0, u1, v0, v1) == (0.0, 1.0, 0.5, 0.5 + 1e-10)
    assert not _missed(h, _grid(0.0, 1.0, 0.5, 0.5 + 1e-10))


@pytest.mark.parametrize("off", [-3e-11, 0.0, 3e-11])
def test_a_tube_of_a_short_period_is_in_its_patches(off):
    # the range misses the ends of the period by rounding: ``Segment`` wrote poles 34 mm beside the
    # surface into the first and the last piece (ABC 1353, 1060)
    s = _wavy()
    assert s.IsUPeriodic()
    ku, mu = _knots(0.02 * np.linspace(0.0, 1.0, 9) - 0.0209, [1] * 9)
    kv, mv = _knots([0.0, 0.5, 1.0], [4, 1, 4])
    s = Geom_BSplineSurface(s.Poles(), ku, kv, mu, mv, 3, 3, True, False)
    lo, hi = -0.0209 + off, -0.0009 + off
    h = _over(s, lo, hi, 0.0, 1.0)
    assert not _missed(h, _grid(lo, hi, 0.0, 1.0))
    assert _far(h, 0) < 1e-9


def test_a_face_far_past_a_short_first_span_has_its_patches():
    # SimJEB 248, face 4: the first span is 3e-5 wide, a trimming curve goes 0.022 past it
    s = _sheet(-3e-5, 0.0, 1.0, degree=3)
    h = _polygon(s, [(0.1, -0.022), (1.0, -0.022), (1.0, 1.0), (0.1, 1.0)], tol=1e-3)
    fp = face_patches(h, 0)
    n = int(fp.rect[:, 2].argmin())
    u0, _, v0, _ = fp.rect[n]
    assert (u0, v0) == pytest.approx((0.1, -0.022), abs=1e-9)
    # the polynomial of the first span there, in exact numbers; the kernel is 1e-5 mm off it
    P = [[Fraction(float(x)) for x in s.Pole(i, j).Coord()] for i in (1, 2) for j in range(1, 5)]
    k0, k1, k2, x, u = (Fraction(float(t)) for t in (*s.VKnots(), v0, u0))
    for c in range(3):
        rows = [_de_boor([P[4 * i + j][c] for j in range(4)], [k0] * 4 + [k1, k2, k2, k2], x)
                for i in (0, 1)]  # fmt: skip
        want = (1 - u) * rows[0] + u * rows[1]
        off = abs(Fraction(float(fp.ctrl[n, 0, 0, c])) - want)
        assert off <= Fraction(1, 10**12) * (1 + abs(want))


def _de_boor(d, t, x):
    """The cubic with the poles ``d`` over its span ``t[3] .. t[4]``."""
    for r in (1, 2, 3):
        for j in range(3, r - 1, -1):
            a = (x - t[j]) / (t[j + 4 - r] - t[j])
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[3]


def test_an_edge_inside_a_face_bounds_nothing():
    square = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    h = _polygon(_bent(), square, inner=((0.2, 0.5), (0.8, 0.6)))
    assert len(h.index.edges) == 5
    assert not _missed(h, _grid(0.1, 0.9, 0.1, 0.9))
    fp = face_patches(h, 0)
    beyond = np.array([[0.02, 0.03, 0.5, 0.51]])
    assert not domain_state(beyond, np.zeros((1, 2)), fp)[0][0]


@pytest.mark.parametrize("gap", [0.0, 5e-4, 2.2e-3, 2e-2])
def test_trimming_curves_that_do_not_meet_leave_no_strip_out(gap):
    """The sides begin ``gap`` above the lower corners, within the tolerance of the vertices."""
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    begins = [(1, ((1.0, gap), (1.0, 1.0))), (3, ((0.0, 1.0), (0.0, gap)))]
    h = _polygon(_bent(), square, begins=begins, tol=max(12.0 * gap, 1e-6))
    low = _grid(0.0, 1.0, 0.0, max(gap, 1e-3))
    assert not _missed(h, low)
    assert not _missed(h, _grid(0.0, 1.0, 0.0, 1.0))


def _far(h: ShapeHandle, k: int, n: int = 60) -> float:
    """How far points of face ``k`` lie outside its box, at most."""
    face = h.index.face(h.index.faces[k])
    u0, u1, v0, v1 = breptools.UVBounds(face)
    surface = BRep_Tool.Surface(face)
    P = np.array([surface.Value(float(u), float(v)).Coord() for u, v in _grid(u0, u1, v0, v1, n)])
    lo, hi = face_boxes(h)[k]
    return float(np.maximum(lo - P, P - hi).max())


def test_the_box_of_a_torus_holds_it():
    """The kernel's own box is that of a polygon around the tube."""
    rng = np.random.default_rng(3)
    for _ in range(6):
        ax = gp_Ax2(gp_Pnt(1.0, 2.0, 3.0), gp_Dir(*rng.normal(size=3)))
        ring = BRepPrimAPI_MakeTorus(ax, 5.0, 1.5).Shape()
        assert _far(ShapeHandle.from_shape(ring, "ring"), 0) <= 0.0
        u0, v0 = rng.uniform(0.0, 5.0, 2)
        part = Geom_ToroidalSurface(gp_Ax3(ax), 5.0, 1.5)
        h = _over(part, u0, u0 + rng.uniform(0.3, 1.2), v0, v0 + rng.uniform(0.3, 1.2))
        assert _far(h, 0) <= 0.0


def test_the_box_of_a_spline_face_across_the_period_or_past_its_range_holds_it():
    assert _far(_over(_tube(), 4.8, 7.7, 0.1, 0.8), 0) <= 0.0
    past = _polygon(_bent(), [(0.1, 0.1), (0.9, 0.1), (0.1, 1.3)])
    surface = BRep_Tool.Surface(past.index.face(past.index.faces[0]))
    tip = np.array(surface.Value(0.1, 1.3).Coord())
    lo, hi = face_boxes(past)[0]
    assert (tip >= lo).all()
    assert (tip <= hi).all()


def test_faces_on_both_sides_of_a_seam_each_have_their_own_curve():
    """The upper and the lower half of the outside of a ring meet at the seam of their one
    surface; the kernel gives the first of the edge's two curves for both when asked for one."""
    ring = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0, 1.5).Shape()
    slab = BRepPrimAPI_MakeBox(gp_Pnt(5.0, 0.5, -1.0), gp_Pnt(10.0, 9.0, 1.0)).Shape()
    h = ShapeHandle.from_shape(BRepAlgoAPI_Common(ring, slab).Shape(), "band")
    halves = [k for k, t in enumerate(h.index.surface_types) if t == "torus"]
    assert len(halves) == 2
    (e,) = [e for e, fs in enumerate(h.index.edge_faces) if sorted(set(fs)) == halves]
    got = edge_frames(h, e, halves, 5)
    for k, uv in zip(halves, got.uv, strict=True):
        v0, v1 = breptools.UVBounds(h.index.face(h.index.faces[k]))[2:]
        assert (uv[:, 1] > v0 - 1e-9).all()
        assert (uv[:, 1] < v1 + 1e-9).all()
    assert abs(got.uv[0, 0, 1] - got.uv[1, 0, 1]) == pytest.approx(TURN)
    assert np.degrees(got.wedge()) == pytest.approx(np.full(5, 180.0))


def test_the_corner_a_face_runs_to_a_point_at_has_no_angle():
    """There the first derivative is rounding noise. Taken for one it gave any angle, as small as
    0.05 degrees, and with it a band 229 times as wide as the tolerance for the whole edge."""
    rng = np.random.default_rng(5)
    lean = math.radians(60.0)
    for _ in range(20):
        P = np.zeros((3, 3, 3))
        for i in range(3):
            for j in range(3):  # u away from the edge, v along it: all of v = 1 is one point
                w = 3.0 * i * (2 - j) / 2
                P[i, j] = w * math.cos(lean), 5.0 * j, w * math.sin(lean)
        P[:, 2] += rng.normal(scale=1e-13, size=(3, 3))
        A = TColgp_Array2OfPnt(1, 3, 1, 3)
        for i in range(3):
            for j in range(3):
                A.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[i, j])))
        floor = Geom_Plane(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)))
        sew = BRepBuilderAPI_Sewing(1e-6)
        sew.Add(BRepBuilderAPI_MakeFace(Geom_BezierSurface(A), 1e-7).Face())
        sew.Add(BRepBuilderAPI_MakeFace(floor, 0.0, 9.0, 0.0, 10.0, 1e-7).Face())
        sew.Perform()
        h = ShapeHandle.from_shape(sew.SewedShape(), "tip")
        (e,) = [e for e, fs in enumerate(h.index.edge_faces) if len(set(fs)) == 2]
        w = np.degrees(edge_frames(h, e, (0, 1), 33).wedge())
        assert np.isnan(w).sum() == 1
        assert np.nanmin(w) == pytest.approx(60.0, abs=1e-6)
        assert edge_wedge_deg(h, e, 0, 1) == pytest.approx(60.0, abs=1e-6)
