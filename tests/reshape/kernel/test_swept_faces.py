"""Volume and area of solids swept, turned or offset from a spline, and of flat ends with a late
edge."""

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
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
)
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_Ellipse,
    Geom_OffsetSurface,
    Geom_Plane,
    Geom_SurfaceOfLinearExtrusion,
)
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle
from reshape.kernel.ownperiod import measurable, uv_bounds
from reshape.kernel.queries import area, volume
from reshape.kernel.splines import untrimmed
from reshape.kernel.swept import OFFSET_OFF, on_splines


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


# -- offset ----------------------------------------------------------------------------------
def rippled(n=24):
    """A cubic surface of 100 x 60 mm, uneven along x, with knots that crowd at its beginning."""
    t = np.linspace(0, 1, n)
    z = 3.0 * np.sin(9 * t) + 0.5 * np.random.default_rng(5).standard_normal(n)
    net = TColgp_Array2OfPnt(1, n, 1, 4)
    for i in range(n):
        for j in range(4):
            net.SetValue(i + 1, j + 1, gp_Pnt(float(100 * t[i] ** 2), 20.0 * j, float(z[i] + j)))

    def filled(kind, values):
        out = kind(1, len(values))
        for i, v in enumerate(values, 1):
            out.SetValue(i, v)
        return out

    reals, counts = TColStd_Array1OfReal, TColStd_Array1OfInteger
    along_x = (np.linspace(0, 1, n - 2) ** 2).tolist()
    return Geom_BSplineSurface(net, filled(reals, along_x), filled(reals, [0.0, 1.0]),
                               filled(counts, [4] + [1] * (n - 4) + [4]), filled(counts, [4, 4]),
                               3, 3)  # fmt: skip


def over_spans(surface, knots, n=16):
    """The area of a surface, and that of its shadow along z, from knot to knot."""
    x, w = np.polynomial.legendre.leggauss(n)
    size = shadow = 0.0
    y, wy = 0.5 + 0.5 * x, 0.5 * w
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        for xi, wi in zip(0.5 * (a + b) + 0.5 * (b - a) * x, 0.5 * (b - a) * w, strict=True):
            for yj, wj in zip(y, wy, strict=True):
                p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                surface.D1(float(xi), float(yj), p, du, dv)
                across = np.cross(du.Coord(), dv.Coord())
                size += wi * wj * float(np.linalg.norm(across))
                shadow += wi * wj * float(across[2])
    return size, abs(shadow)


def test_a_wall_offset_from_a_spline_surface():
    base = rippled()
    wall = Geom_OffsetSurface(base, -1.5)
    face = BRepBuilderAPI_MakeFace(wall, 1e-7).Face()
    size, shadow = over_spans(wall, [base.UKnot(i) for i in range(1, base.NbUKnots() + 1)])
    raw = GProp_GProps()
    brepgprop.SurfaceProperties(face, raw, 1e-6)
    assert abs(raw.Mass() / size - 1.0) > 1e-3  # what the kernel says of it
    assert area(ShapeHandle.from_shape(face, "wall")) == pytest.approx(size, rel=1e-6)
    solid = ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5.0)).Shape(), "solid")
    raw = GProp_GProps()
    brepgprop.VolumeProperties(solid.shape, raw, 1e-6)
    assert abs(raw.Mass() / (5.0 * shadow) - 1.0) > 1e-2
    assert volume(solid) == pytest.approx(5.0 * shadow, rel=1e-6)
    new = untrimmed(BRep_Tool.Surface(on_splines(face)))
    assert new.DynamicType().Name() == "Geom_BSplineSurface"
    for u in np.linspace(0, 1, 60):
        for v in (0.0, 0.3, 1.0):
            assert wall.Value(float(u), v).Distance(new.Value(float(u), v)) <= OFFSET_OFF


def test_an_offset_without_knots_stays_what_it_is():
    plane = BRepBuilderAPI_MakeFace(Geom_OffsetSurface(Geom_Plane(gp_Pnt(), gp_Dir(0, 0, 1)), 2.0),
                                    0.0, 3.0, 0.0, 5.0, 1e-7).Face()  # fmt: skip
    assert on_splines(plane) is plane
    ellipse = Geom_Ellipse(gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1)), 20.0, 9.0)
    round_ = Geom_OffsetSurface(Geom_SurfaceOfLinearExtrusion(ellipse, gp_Dir(0, 0, 1)), 0.5)
    pipe = BRepBuilderAPI_MakeFace(round_, 0.0, 5.0, 0.0, 5.0, 1e-7).Face()
    assert on_splines(pipe) is pipe
    swept = Geom_OffsetSurface(Geom_SurfaceOfLinearExtrusion(over_x(), gp_Dir(0, 0, 1)), 0.5)
    lid = BRepBuilderAPI_MakeFace(swept, 0.0, 1.0, 0.0, 5.0, 1e-7).Face()
    assert on_splines(lid) is not lid


@pytest.mark.parametrize(("first", "last"), [(-0.2, 0.2), (0.85, 1.25), (0.1, 0.6), (0.0, 1.0)])
def test_an_offset_wall_across_the_end_of_its_period(first, last):
    """What trims the surface may refuse such a range, or go on by a period; the volume of the wall
    is right in either case, or the kernel's own."""
    n = 12
    t = 2.0 * math.pi * np.arange(n) / n
    ring = spline(np.c_[20 * np.cos(t), 14 * np.sin(t) + np.cos(3 * t), 0 * t],
                  np.linspace(0, 1, n + 1), [1] * (n + 1), periodic=True)  # fmt: skip
    wall = Geom_OffsetSurface(Geom_SurfaceOfLinearExtrusion(ring, gp_Dir(0, 0, 1)), 1.5)
    face = BRepBuilderAPI_MakeFace(wall, first, last, 0.0, 4.0, 1e-7).Face()
    size = 0.0
    for a, b in zip(np.linspace(first, last, 301)[:-1], np.linspace(first, last, 301)[1:],
                    strict=True):  # fmt: skip
        size += 4.0 * wall.Value(float(a), 0.0).Distance(wall.Value(float(b), 0.0))
    assert area(ShapeHandle.from_shape(face, "wall")) == pytest.approx(size, rel=1e-3)
