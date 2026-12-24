"""How far a curve lies from another one that should be the same: of the edges of two shapes, and
of the profiles of swept surfaces (report 39)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_Circle,
    Geom_Curve,
    Geom_Ellipse,
    Geom_Hyperbola,
    Geom_Parabola,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.kernel import ShapeHandle
from reshape.kernel.certify import curve_form
from reshape.kernel.facegeom import surface_deviation, surface_distance


def _spline(P, weights=None, knots=None) -> Geom_BSplineCurve:
    n = len(P)
    t = np.arange(n - 2, dtype=float) if knots is None else knots
    A, W = TColgp_Array1OfPnt(1, n), TColStd_Array1OfReal(1, n)
    K, M = TColStd_Array1OfReal(1, n - 2), TColStd_Array1OfInteger(1, n - 2)
    for i, (p, w) in enumerate(zip(P, np.ones(n) if weights is None else weights, strict=True)):
        A.SetValue(i + 1, gp_Pnt(*map(float, p)))
        W.SetValue(i + 1, float(w))
    for i, x in enumerate(t):
        K.SetValue(i + 1, float(x))
        M.SetValue(i + 1, 4 if i in (0, n - 3) else 1)
    return Geom_BSplineCurve(A, W, K, M, 3)


def _wave(n=43, bump=0.0, tilt=0.0) -> Geom_BSplineCurve:
    x = np.linspace(0.0, 40.0, n)
    P = np.c_[x, 20.0 + 1.5 * np.sin(x / 6.0), tilt * x * (40.0 - x)]
    P[n // 2 + 1, 1] += bump
    return _spline(P)


def _swept(how: str, profile: Geom_BSplineCurve) -> ShapeHandle:
    """A solid with one wall swept from a wave."""
    p, q, a, b = profile.StartPoint(), profile.EndPoint(), gp_Pnt(0, 5, 0), gp_Pnt(40, 5, 0)
    edges = (BRepBuilderAPI_MakeEdge(*x).Edge() for x in ((profile,), (q, b), (b, a), (a, p)))
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(*edges).Wire(), True).Face()
    if how == "extrusion":
        return ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(1, 2, 12)).Shape(), "s")
    axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0))
    return ShapeHandle.from_shape(BRepPrimAPI_MakeRevol(face, axis, math.radians(80)).Shape(), "s")


@pytest.mark.parametrize("how", ["extrusion", "revolution"])
def test_a_swept_surface_is_compared_by_its_profile(how):
    """One pole of 83 moves the wall by 0.2 mm over four spans: between the lines of a grid."""
    a = _swept(how, _wave(83))
    wall = a.index.surface_types.index(how)
    same = surface_deviation(a, ShapeHandle.from_shape(BRepBuilderAPI_Copy(a.shape).Shape(), "b"))
    assert same[wall] == (0.0, "exact")
    far, basis = surface_deviation(a, _swept(how, _wave(83, bump=0.3)))[wall]
    assert basis == "exact"
    assert 0.2 <= far <= 0.31


@pytest.mark.parametrize("make", [
    lambda o, d, x: Geom_Circle(gp_Ax2(gp_Pnt(*o), gp_Dir(*d), gp_Dir(1, x, 0)), 7.0 + x),
    lambda o, d, x: Geom_Ellipse(gp_Ax2(gp_Pnt(*o), gp_Dir(*d), gp_Dir(1, x, 0)), 9.0 + x, 5.0),
    lambda o, d, x: Geom_Hyperbola(gp_Ax2(gp_Pnt(*o), gp_Dir(*d), gp_Dir(1, x, 0)), 3.0, 2.0 + x),
    lambda o, d, x: Geom_Parabola(gp_Ax2(gp_Pnt(*o), gp_Dir(*d), gp_Dir(1, x, 0)), 3.0 + x),
    lambda o, d, x: _spline([(i, d[0] * i, o[2] + math.sin(i)) for i in range(12)],
                            [1.0 + (i % 3) * (1.0 + 1e-10 * x) for i in range(12)],
                            np.arange(10.0) + np.r_[0.0, 1e-9 * x * np.ones(8), 0.0]),
])  # fmt: skip
def test_the_bound_covers_every_point(make):
    from reshape.kernel.curvegeom import curve_bound

    a = make((1.0, 2.0, 3.0), (0.0, 0.1, 1.0), 0.0)
    b = make((1.0, 2.0 + 1e-5, 3.0 + 2e-5), (1e-6, 0.1, 1.0), 1e-5)
    t0, t1 = (0.3, 2.1) if b.LastParameter() > 9.5 or b.LastParameter() < 7.0 else (0.0, 9.0)
    bound = curve_bound(curve_form(a), curve_form(b), t0, t1)
    far = max(a.Value(t).Distance(b.Value(t)) for t in np.linspace(t0, t1, 2001).tolist())
    assert far <= bound <= 6.0 * far


@pytest.mark.parametrize("off", [0.0, 1e-9, 1e-2])
@pytest.mark.parametrize(("ring", "tube"), [(9.0, 2.0), (2.0, 5.0)])
def test_a_torus_and_a_circle_turned_about_an_axis(ring, tube, off):
    """A STEP reader returns a torus whose tube is larger than its ring in this form; the
    parameters are other ones."""
    z = np.array([0.0, 0.0, 1.0])
    torus = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(*z)), ring, tube)
    axis = gp_Ax1(gp_Pnt(off, 0.0, 7.0), gp_Dir(0.0, 0.1 * off, 1.0))
    circle = Geom_Circle(gp_Ax2(gp_Pnt(0.0, ring, off), gp_Dir(-1.0, 0.1 * off, 0.0)), tube + off)
    turned = Geom_SurfaceOfRevolution(circle, axis)
    window = 0.2, 1.3, 0.3, 1.1
    a, b = (ShapeHandle.from_shape(BRepBuilderAPI_MakeFace(s, *window, 1e-7).Face(), "x")
            for s in (torus, turned))  # fmt: skip
    P = np.array([turned.Value(u, v).Coord() for u in np.linspace(0, 6.2, 60)
                  for v in np.linspace(0, 6.2, 60)])  # fmt: skip
    from_axis = np.hypot(P[:, 0], P[:, 1])
    sheets = [np.abs(np.hypot(from_axis - at, P[:, 2]) - tube) for at in (ring, -ring)]
    far = float(np.minimum(*sheets).max())
    for one, other in ((a, b), (b, a)):
        bound, basis = surface_distance(one, 0, other, 0, 0.01)
        assert basis == "exact"
        assert far <= bound + 1e-13
        assert bound <= 8.0 * far + 1e-12


def test_an_edge_beside_its_partner_and_one_that_only_ends_elsewhere():
    from reshape.kernel.curvegeom import edge_change

    a = _swept("extrusion", _wave())
    b = ShapeHandle.from_shape(BRepBuilderAPI_Copy(a.shape).Shape(), "b")
    assert {(c.sideways_mm, c.ends_mm, c.basis) for c in edge_change(a, b)} == {(0, 0, "exact")}
    at = [e for e, name in enumerate(a.index.edges)
          if BRep_Tool.Curve(a.index.edge(name))[0].IsKind("Geom_BSplineCurve")]  # fmt: skip
    assert len(at) == 2
    moved = b.index.edge(b.index.edges[at[0]])
    bent = Geom_BSplineCurve.DownCast(BRep_Tool.Curve(moved)[0].Copy())
    bent.SetPole(20, bent.Pole(20).Translated(gp_Vec(0, 0, 1e-3)))
    BRep_Builder().UpdateEdge(moved, Geom_Curve.DownCast(bent), 0.01)
    BRep_Builder().Range(b.index.edge(b.index.edges[at[1]]), 0.01, 40.0)
    got = edge_change(a, b, close_mm=1e-6)
    assert 6e-4 < got[at[0]].sideways_mm < 7e-4  # a pole of a cubic moves it by two thirds
    assert got[at[0]].ends_mm == 0.0
    assert got[at[1]].sideways_mm < 1e-9
    assert 0.02 < got[at[1]].ends_mm < 0.04
    assert all(c.sideways_mm == 0.0 for e, c in enumerate(got) if e not in at)
    lost = edge_change(a, b, [-1] * len(a.index.edges))
    assert {c.sideways_mm for c in lost} == {math.inf}
