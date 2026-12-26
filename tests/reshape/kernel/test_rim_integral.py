"""The area of a face from an integral round its wires (``facearea.rim_integral``, report 39): where
the kernel's two integrals disagree it decides, so it has to be right by itself."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.GCE2d import GCE2d_MakeSegment
from OCC.Core.Geom import (
    Geom_BezierCurve,
    Geom_BSplineCurve,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_RectangularTrimmedSurface,
    Geom_SphericalSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
)
from OCC.Core.Geom2d import Geom2d_Circle
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2d, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_EXTERNAL, TopAbs_INTERNAL
from OCC.Core.TopoDS import TopoDS_Wire, topods

from reshape.geometry.bspline import Patch
from reshape.kernel import facearea
from reshape.kernel.convert import geom_to_patch, patch_to_geom
from reshape.kernel.facearea import face_area, rim_integral

AX = gp_Ax3(gp_Pnt(3.0, -2.0, 5.0), gp_Dir(1.0, 2.0, 2.0))
QUARTER = 0.25 * np.pi


def _arch() -> Geom_BezierCurve:
    """The parabola ``z = 4 - x^2 / 4`` from x = 2 to 6, in the plane y = 0."""
    p = TColgp_Array1OfPnt(1, 3)
    for i, (x, z) in enumerate(((2.0, 3.0), (4.0, 1.0), (6.0, -5.0))):
        p.SetValue(i + 1, gp_Pnt(x, 0.0, z))
    return Geom_BezierCurve(p)


def _arch_integral(f) -> float:
    x, w = np.polynomial.legendre.leggauss(40)
    x = 4.0 + 2.0 * x
    return float((2.0 * w) @ (f(x) * np.sqrt(1.0 + 0.25 * x**2)))


Z = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
# surface, parameter range (u0, u1, v0, v1), exact area
SURFACES = {
    "plane": (Geom_Plane(AX), (-1.0, 3.0, 2.0, 2.5), 2.0),
    "cylinder": (Geom_CylindricalSurface(AX, 3.0), (5.0, 7.5, -4.0, 6.0), 75.0),
    "cone": (Geom_ConicalSurface(AX, QUARTER, 2.0), (0.5, 1.5, 1.0, 3.0),
             4.0 + 4.0 * math.sin(QUARTER)),
    "sphere": (Geom_SphericalSurface(AX, 2.0), (6.0, 8.0, -0.4, 1.2),
               8.0 * (math.sin(1.2) + math.sin(0.4))),
    "torus": (Geom_ToroidalSurface(AX, 5.0, 2.0), (1.0, 2.0, 2.0, 8.0),
              2.0 * (30.0 + 2.0 * (math.sin(8.0) - math.sin(2.0)))),
    "extrusion": (Geom_SurfaceOfLinearExtrusion(_arch(), gp_Dir(0, 1, 0)), (0.0, 1.0, -2.0, 5.0),
                  7.0 * _arch_integral(np.ones_like)),
    "revolution": (Geom_SurfaceOfRevolution(_arch(), Z), (0.3, 1.8, 0.0, 1.0),
                   1.5 * _arch_integral(lambda x: x)),
}  # fmt: skip


@pytest.mark.parametrize("name", SURFACES)
def test_the_area_of_a_face_between_parameter_lines(name):
    surface, box, area = SURFACES[name]
    face = BRepBuilderAPI_MakeFace(surface, *box, 1e-7).Face()
    assert rim_integral(face) == pytest.approx(area, rel=1e-9)
    assert rim_integral(topods.Face(face.Reversed())) == pytest.approx(area, rel=1e-9)
    trimmed = Geom_RectangularTrimmedSurface(surface, *box)
    face = BRepBuilderAPI_MakeFace(trimmed, *box, 1e-7).Face()
    assert rim_integral(face) == pytest.approx(area, rel=1e-9)


@pytest.mark.parametrize("name", [n for n in SURFACES if n != "plane"])
def test_the_same_faces_as_rational_splines(name):
    surface, box, area = SURFACES[name]
    s = geomconvert.SurfaceToBSplineSurface(Geom_RectangularTrimmedSurface(surface, *box))
    face = BRepBuilderAPI_MakeFace(s, 1e-7).Face()
    assert rim_integral(face) == pytest.approx(area, rel=1e-3)  # five points on 120 degrees


@pytest.mark.parametrize("start", [0.2, 0.9, 1.0, 2.7, -1.4])
def test_a_face_in_any_period_of_a_closed_spline(start):
    """The kernel's adaptive integral returned 0 for an edge in the second period."""
    whole = Geom_RectangularTrimmedSurface(Geom_CylindricalSurface(AX, 3.0), 0.0, 2 * np.pi, 0, 8)
    s = geomconvert.SurfaceToBSplineSurface(whole)
    s.SetUPeriodic()
    u0, u1, v0, v1 = s.Bounds()
    turn = u1 - u0
    face = BRepBuilderAPI_MakeFace(s, u0 + start * turn, u0 + (start + 1.0) * turn,
                                   v0 + 0.25 * (v1 - v0), v1, 1e-7).Face()  # fmt: skip
    assert rim_integral(face) == pytest.approx(2.0 * np.pi * 3.0 * 6.0, rel=1e-4)


@pytest.mark.parametrize("side", [TopAbs_INTERNAL, TopAbs_EXTERNAL])
def test_an_edge_inside_the_face_bounds_nothing(side):
    """It was counted as if the face lay on its left: 2.1 of 100 mm^2 were missing."""
    surface = Geom_CylindricalSurface(AX, 5.0)
    face = BRepBuilderAPI_MakeFace(surface, 0.0, 2.0, 0.0, 10.0, 1e-7).Face()
    line = GCE2d_MakeSegment(gp_Pnt2d(0.5, 2.0), gp_Pnt2d(0.9, 7.0)).Value()
    edge = BRepBuilderAPI_MakeEdge(line, surface).Edge()
    breplib.BuildCurves3d(edge)
    build, wire = BRep_Builder(), TopoDS_Wire()
    build.MakeWire(wire)
    build.Add(wire, edge.Oriented(side))
    build.Add(face, wire.Oriented(side))
    assert rim_integral(face) == pytest.approx(100.0, rel=1e-9)


@pytest.mark.parametrize("start", [2, 3, -1])
def test_a_face_in_any_period_across_a_closed_spline(start):
    """The same the other way: v was cut off at the seam, and 18.5 % of a face of ABC 00004693
    were missing. Its parameters are the angles at the knots, every 120 degrees."""
    s = geomconvert.SurfaceToBSplineSurface(Geom_ToroidalSurface(AX, 10.0, 3.0))
    third = 2.0 * np.pi / 3.0
    assert s.IsVPeriodic()
    assert s.VKnot(2) == pytest.approx(third)
    v = third * np.array([start, start + 2])
    face = BRepBuilderAPI_MakeFace(s, 0.0, third, *v.tolist(), 1e-7).Face()
    area = 3.0 * third * (10.0 * np.ptp(v) + 3.0 * float(np.diff(np.sin(v))[0]))
    assert rim_integral(face) == pytest.approx(area, rel=1e-4)


def _profile(n: int, degree: int) -> tuple[Geom_BSplineCurve, np.ndarray]:
    """A curve in the plane y = 0 through ``n`` poles that lie closer and closer to its start, one
    knot span between them, and these knots."""
    rng = np.random.default_rng(n)
    x = 60.0 * np.sort(rng.uniform(0.0, 1.0, n)) ** 3
    poles, knots = TColgp_Array1OfPnt(1, n), np.linspace(0.0, 1.0, n - degree + 1)
    for i, z in enumerate(3.0 * rng.uniform(-1.0, 1.0, n)):
        poles.SetValue(i + 1, gp_Pnt(10.0 + float(x[i]), 0.0, float(z)))
    k, m = TColStd_Array1OfReal(1, len(knots)), TColStd_Array1OfInteger(1, len(knots))
    for i, t in enumerate(knots.tolist()):
        k.SetValue(i + 1, t)
        m.SetValue(i + 1, degree + 1 if i in (0, len(knots) - 1) else 1)
    return Geom_BSplineCurve(poles, k, m, degree), knots


@pytest.mark.parametrize(("n", "degree"), [(51, 1), (201, 1), (121, 3)])
def test_a_swept_face_with_a_long_profile(n, degree):
    """``|S_u x S_v|`` changes at every knot of the profile. Looked at without them the area of an
    extrusion of 201 poles was 15.6 % off."""
    curve, knots = _profile(n, degree)
    x, w = np.polynomial.legendre.leggauss(12)
    half = 0.5 * np.diff(knots)
    t = (0.5 * (knots[1:] + knots[:-1])[:, None] + half[:, None] * x).ravel()
    p, d = gp_Pnt(), gp_Vec()
    speed, radius = [], []
    for s in t.tolist():
        curve.D1(s, p, d)
        speed.append(d.Magnitude())
        radius.append(p.X())
    ds = (half[:, None] * w).ravel() * speed
    for surface, box, area in (
        (Geom_SurfaceOfLinearExtrusion(curve, gp_Dir(0, 1, 0)), (0.0, 1.0, 0.0, 5.0),
         5.0 * float(ds.sum())),
        (Geom_SurfaceOfRevolution(curve, Z), (0.3, 1.8, 0.0, 1.0), 1.5 * float(ds @ radius)),
    ):  # fmt: skip
        face = BRepBuilderAPI_MakeFace(surface, *box, 1e-7).Face()
        assert rim_integral(face) == pytest.approx(area, rel=1e-3)
        assert face_area(face) == pytest.approx(area, rel=1e-3)


def _uneven(n: int = 11, seed: int = 0) -> Patch:
    """A square of 10 mm in the plane z = 0 whose parameter lines are bent and unevenly spaced."""
    rng = np.random.default_rng(seed)
    knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, n - 2), [1.0] * 3]
    g = np.linspace(0.0, 10.0, n) ** 1.6 / 10.0**0.6
    P = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((n, n))], axis=-1)
    P[1:-1, 1:-1, :2] += 0.15 * rng.uniform(-1.0, 1.0, (n - 2, n - 2, 2))
    return Patch(P, np.ones((n, n)), knots, knots, 3, 3)


@pytest.mark.parametrize("box", [(0.0, 1.0, 0.0, 1.0), (0.13, 0.71, 0.32, 0.88),
                                 (0.83, 0.8303, 0.05, 0.95)])  # fmt: skip
def test_an_uneven_spline_face_and_a_sliver_of_it(box):
    """In its plane the area is that inside the image of the four sides, whatever the
    parameters do."""
    patch = _uneven()
    u0, u1, v0, v1 = box
    t = np.linspace(0.0, 1.0, 4001)
    U = np.r_[u0 + t * (u1 - u0), np.full(4001, u1), u1 - t * (u1 - u0), np.full(4001, u0)]
    W = np.r_[np.full(4001, v0), v0 + t * (v1 - v0), np.full(4001, v1), v1 - t * (v1 - v0)]
    x, y = patch.evaluate(U, W)[:, :2].T
    inside = 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    face = BRepBuilderAPI_MakeFace(patch_to_geom(patch), *box, 1e-9).Face()
    assert rim_integral(face) == pytest.approx(inside, rel=1e-3)
    assert face_area(face) == pytest.approx(inside, rel=facearea.AGREE)


def test_a_ring_on_a_surface_that_is_folded_in_its_hole():
    """Nobody sees the surface there, but the integral of each of the two circles crosses it."""
    g = np.linspace(-1.0, 1.0, 6)
    P = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((6, 6))], axis=-1)
    P[2:4, 2:4, :2] *= -30.0
    knots = np.r_[np.full(6, -1.0), np.full(6, 1.0)]
    patch = Patch(P, np.ones((6, 6)), knots, knots, 5, 5)
    r, th = np.meshgrid([0.4, 0.5, 0.80, 0.85, 0.9, 0.95], np.linspace(0.0, 2 * np.pi, 400))
    _, su, sv = patch.derivatives((r * np.cos(th)).ravel(), (r * np.sin(th)).ravel())
    turned = np.cross(su, sv)[:, 2].reshape(r.shape)
    assert turned[:, :2].max() < 0.0 < turned[:, 2:].min()

    surface, axis = patch_to_geom(patch), gp_Ax2d(gp_Pnt2d(0.0, 0.0), gp_Dir2d(1.0, 0.0))
    wires, area = [], 0.0
    for radius, sign in ((0.95, 1.0), (0.8, -1.0)):
        edge = BRepBuilderAPI_MakeEdge(Geom2d_Circle(axis, radius, sign > 0), surface).Edge()
        breplib.BuildCurves3d(edge)
        wires.append(BRepBuilderAPI_MakeWire(edge).Wire())
        t = np.linspace(0.0, 2 * np.pi, 20001)
        x, y = patch.evaluate(radius * np.cos(t), radius * np.sin(t))[:, :2].T
        area += sign * 0.5 * float(x[:-1] @ y[1:] - y[:-1] @ x[1:])
    maker = BRepBuilderAPI_MakeFace(surface, wires[0], True)
    maker.Add(wires[1])
    assert rim_integral(maker.Face()) == pytest.approx(area, rel=1e-4)
    assert face_area(maker.Face()) == pytest.approx(area, rel=1e-4)  # (the kernel's: 8 % off)


@pytest.mark.parametrize("turns", [None, 3.0])
def test_the_integrals_of_many_points_come_from_polynomials(turns, monkeypatch):
    """The wall of a cooled blade has 306 openings, 66 000 points on its wires and 122 x 45 spans:
    the integral to each of them alone took two hours."""
    if turns is None:
        patch, periods = _uneven(30), (None, None)
    else:  # a vase, closed round
        whole = Geom_SurfaceOfRevolution(_profile(30, 3)[0], Z)
        s = geomconvert.SurfaceToBSplineSurface(whole)
        assert s.IsUPeriodic()
        patch, periods = geom_to_patch(s)
        assert periods[0] is not None
    rng = np.random.default_rng(1)
    (a, b), (c, d) = patch.u_range, patch.v_range
    u = a + (b - a) * (turns or 1.0) * rng.uniform(0.0, 1.0, 3000)
    v = np.r_[c + (d - c) * rng.uniform(0.0, 1.0, 3000 - 30), np.linspace(c, d, 30)]
    each = facearea._running(patch, periods, u, v, 3, 3)
    monkeypatch.setattr(facearea, "AT_MOST", 0.0)
    many = facearea._running(patch, periods, u, v, 3, 3)
    off = np.abs(many - each) / np.abs(each).max()
    assert 0.0 < np.median(off) < 1e-7
    assert off.max() < facearea.SAME  # (at folds of the first, sharp bends of the second)


@pytest.mark.parametrize("start", [0.2, 2.7, -1.4])
def test_the_area_of_a_closed_wall_with_many_points(start, monkeypatch):
    monkeypatch.setattr(facearea, "AT_MOST", 0.0)
    test_a_face_in_any_period_of_a_closed_spline(start)


def test_a_round_that_takes_too_long_is_not_made(monkeypatch):
    patch = _uneven(30)
    face = BRepBuilderAPI_MakeFace(patch_to_geom(patch), 1e-9).Face()
    rounds, running = [], facearea._running

    def counted(*args):
        rounds.append(args[-2:])
        return running(*args)

    monkeypatch.setattr(facearea, "_running", counted)
    monkeypatch.setattr(facearea, "SAME", 0.0)
    assert rim_integral(face) == pytest.approx(100.0, rel=1e-2)
    assert rounds == list(facearea.ROUNDS)
    rounds.clear()
    monkeypatch.setattr(facearea, "MOST", facearea._effort(patch, 10**9, *facearea.ROUNDS[1]))
    assert rim_integral(face) == pytest.approx(100.0, rel=1e-2)
    assert rounds == list(facearea.ROUNDS[:2])


def test_it_decides_where_the_kernels_integrals_disagree(monkeypatch):
    surface, box, area = SURFACES["torus"]
    face = BRepBuilderAPI_MakeFace(surface, *box, 1e-7).Face()
    for lies in ((0.9 * area, 0.0), (1.5 * area, 1.2 * area), (math.nan, 0.3 * area),
                 (0.987 * area, 0.981 * area)):  # (a plane of ABC 00001471)  # fmt: skip
        monkeypatch.setattr(facearea, "integral",
                            lambda f, eps=None, lies=lies: lies[eps is not None])  # fmt: skip
        assert face_area(face) == pytest.approx(area, rel=1e-9)


def test_an_offset_surface_has_no_integral_of_its_own():
    from OCC.Core.Geom import Geom_OffsetSurface

    s = Geom_OffsetSurface(SURFACES["extrusion"][0], 0.5)
    face = BRepBuilderAPI_MakeFace(s, 0.1, 0.9, 0.0, 2.0, 1e-7).Face()
    assert math.isnan(rim_integral(face))
    assert 0.0 < face_area(face) < math.inf  # the kernel's
