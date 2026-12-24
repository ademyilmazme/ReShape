"""Volume and area of solids swept or turned from a spline, and of flat ends with a late edge."""

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
)
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel.ownperiod import measurable, uv_bounds
from reshape.kernel.queries import area, volume
from reshape.kernel.swept import on_splines


def spline(poles, knots, counts, weights=None, periodic=False):
    P, W = TColgp_Array1OfPnt(1, len(poles)), TColStd_Array1OfReal(1, len(poles))
    for i, p in enumerate(poles, 1):
        P.SetValue(i, gp_Pnt(*map(float, p)))
        W.SetValue(i, 1.0 if weights is None else float(weights[i - 1]))
    K, M = TColStd_Array1OfReal(1, len(knots)), TColStd_Array1OfInteger(1, len(knots))
    for i, (k, m) in enumerate(zip(knots, counts, strict=True), 1):
        K.SetValue(i, float(k))
        M.SetValue(i, int(m))
    return Geom_BSplineCurve(P, W, K, M, 3, periodic)


def over_x(n=40):
    """An uneven spline above the x axis, from (0, 10) to (100, 10), with graded knots."""
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, n)
    y = 12 + 4 * np.sin(11 * t) + 2 * rng.standard_normal(n)
    y[[0, -1]] = 10.0
    knots = np.linspace(0, 1, n - 2) ** 3
    return spline(np.c_[100 * t**3, y, 0 * t], knots, [4] + [1] * (n - 4) + [4])


def along(curve, f, n=20):
    """The integral of ``f(point, tangent)`` over the curve's parameter, from knot to knot."""
    x, w = np.polynomial.legendre.leggauss(n)
    total, knots = 0.0, [curve.Knot(i) for i in range(1, curve.NbKnots() + 1)]
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        for xi, wi in zip(x, w, strict=True):
            p, d = gp_Pnt(), gp_Vec()
            curve.D1(0.5 * (a + b) + 0.5 * (b - a) * xi, p, d)
            total += 0.5 * (b - a) * wi * f(np.array(p.Coord()), np.array(d.Coord()))
    return total


def under(curve):
    """The face between the curve and the x axis."""
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve).Edge())
    a, b = gp_Pnt(100, 0, 0), gp_Pnt(0, 0, 0)
    for p, q in ((curve.EndPoint(), a), (a, b), (b, curve.StartPoint())):
        wire.Add(BRepBuilderAPI_MakeEdge(p, q).Edge())
    return BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()


def faces(shape):
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        yield topods.Face(ex.Current())
        ex.Next()


X_AXIS = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0))


@pytest.mark.parametrize("n", [12, 40])
def test_a_prism_over_a_spline(n):
    curve = over_x(n)
    prism = BRepPrimAPI_MakePrism(under(curve), gp_Vec(0, 0, 7.0)).Shape()
    below = along(curve, lambda p, d: p[1] * d[0])
    length = along(curve, lambda p, d: float(np.linalg.norm(d)))
    assert volume(prism) == pytest.approx(7.0 * below, rel=1e-9)
    assert area(prism) == pytest.approx(2 * below + 7.0 * (length + 120.0), rel=1e-4)


def test_a_prism_cut_at_a_slant_keeps_its_trimming():
    curve = over_x()
    prism = BRepPrimAPI_MakePrism(under(curve), gp_Vec(0, 0, 40.0)).Shape()
    outline = BRepBuilderAPI_MakePolygon()  # everything above z = 5 + 0.1 x goes
    for x, z in ((-50.0, 0.0), (300.0, 35.0), (300.0, 90.0), (-50.0, 90.0)):
        outline.Add(gp_Pnt(x, -50.0, z))
    outline.Close()
    tool = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(outline.Wire()).Face(), gp_Vec(0, 200, 0))
    left = BRepAlgoAPI_Cut(prism, tool.Shape()).Shape()
    want = along(curve, lambda p, d: (5.0 + 0.1 * p[0]) * p[1] * d[0])
    assert volume(left) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("angle", [2.0, 2 * math.pi])
def test_a_solid_turned_from_a_spline(angle):
    curve = over_x()
    turned = BRepPrimAPI_MakeRevol(under(curve), X_AXIS, angle).Shape()
    assert volume(turned) == pytest.approx(
        0.5 * angle * along(curve, lambda p, d: p[1] ** 2 * d[0]), rel=2e-6)  # fmt: skip
    ends = 0.0 if angle > 6 else 2 * along(curve, lambda p, d: p[1] * d[0])
    wall = angle * along(curve, lambda p, d: p[1] * float(np.linalg.norm(d)))
    assert area(turned) == pytest.approx(wall + ends + angle * 100.0, rel=1e-4)


def closed_profile(n=9):
    """A closed periodic curve in z = 0, and its area."""
    t = 2 * np.pi * np.arange(n) / n
    knots = np.linspace(0, 1, n + 1)
    poles = np.c_[30 * np.cos(t), 8 * np.sin(t) + 3 * np.cos(2 * t), 0 * t]
    c = spline(poles, knots, [1] * (n + 1), periodic=True)
    return c, abs(along(c, lambda p, d: 0.5 * (p[0] * d[1] - p[1] * d[0])))


@pytest.mark.parametrize("begin", [0.0, 0.3, 0.95, 0.9999996])
def test_a_closed_edge_that_begins_late_on_its_curve(begin):
    """OpenCascade's box of the curve ends with the period, and the flat ends went missing."""
    curve, inside = closed_profile()
    edge = BRepBuilderAPI_MakeEdge(curve, begin, begin + 1.0).Edge()
    cap = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(edge).Wire(), True).Face()
    assert area(cap) == pytest.approx(inside, rel=1e-6)
    u0, u1, v0, v1 = uv_bounds(cap)
    assert (u1 - u0) * (v1 - v0) > inside
    if begin == 0.9999996:  # the reason for all this
        a, b, c, d = breptools.UVBounds(cap)
        assert (b - a) * (d - c) < 1e-3 * inside
    prism = BRepPrimAPI_MakePrism(cap, gp_Vec(0, 0, 50.0)).Shape()
    assert volume(prism) == pytest.approx(50.0 * inside, rel=1e-6)


def test_a_rational_profile():
    """An ellipse as a rational cubic: 4 arcs, exact."""
    from OCC.Core.Geom import Geom_Ellipse
    from OCC.Core.GeomConvert import geomconvert
    from OCC.Core.gp import gp_Ax2

    ellipse = Geom_Ellipse(gp_Ax2(gp_Pnt(3, 4, 0), gp_Dir(0, 0, 1)), 20.0, 5.0)
    curve = geomconvert.CurveToBSplineCurve(ellipse)
    assert curve.IsRational()
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve).Edge()).Wire()
    face = BRepBuilderAPI_MakeFace(wire, True).Face()
    prism = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 9.0)).Shape()
    assert volume(prism) == pytest.approx(math.pi * 20 * 5 * 9, rel=1e-6)


def test_only_such_faces_are_replaced_and_the_solid_stays():
    curve = over_x()
    turned = BRepPrimAPI_MakeRevol(under(curve), X_AXIS, 2.0).Shape()
    assert [on_splines(f) is not f for f in faces(turned)].count(True) == 1  # of 5
    kinds = [BRep_Tool.Surface(f).DynamicType().Name() for f in faces(turned)]
    assert measurable(turned) is not turned
    assert kinds == [BRep_Tool.Surface(f).DynamicType().Name() for f in faces(turned)]
    box = BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape()
    assert measurable(box) is box


def test_the_new_surface_is_the_old_one():
    curve = over_x()
    turned = BRepPrimAPI_MakeRevol(under(curve), X_AXIS, 2.0).Shape()
    for face in faces(turned):
        new = on_splines(face)
        if new is face:
            continue
        a, b = BRep_Tool.Surface(face), BRep_Tool.Surface(new)
        u0, u1, v0, v1 = breptools.UVBounds(face)
        for x in np.linspace(0.01, 0.99, 9):
            for y in np.linspace(0.01, 0.99, 9):
                u, v = u0 + x * (u1 - u0), v0 + y * (v1 - v0)
                assert a.Value(u, v).Distance(b.Value(u, v)) < 1e-7
