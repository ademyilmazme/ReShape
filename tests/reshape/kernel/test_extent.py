"""``kernel.extent``: boxes that hold the whole face, and what the distance engine makes of them."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.Geom import (
    Geom_BezierSurface,
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_Hyperbola,
    Geom_OffsetCurve,
    Geom_OffsetSurface,
    Geom_Parabola,
    Geom_Plane,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from reshape.kernel.extent import boxes
from reshape.kernel.queries import BRepDistance

WINDOW = (0.21, 0.63, 0.33, 0.77)
TILT = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]


def _spline(n: int, p: int, often: int):
    """Knots of ``n`` poles of degree ``p``, the inner ones ``often`` times (``p``: a crease)."""
    inner = (n - p - 1) // often
    knots, mults = TColStd_Array1OfReal(1, inner + 2), TColStd_Array1OfInteger(1, inner + 2)
    for i, x in enumerate(np.linspace(0.0, 1.0, inner + 2)):
        knots.SetValue(i + 1, float(x))
        mults.SetValue(i + 1, p + 1 if i in (0, inner + 1) else often)
    return knots, mults


def _wavy(rng, p: int, q: int, often: int = 1) -> Geom_BSplineSurface:
    nu, nv = (3 * often + p + 1 if often > 1 else 9 for p in (p, q))
    x, y = np.meshgrid(np.linspace(0, 20, nu), np.linspace(0, 20, nv), indexing="ij")
    P = np.stack([x, y, 8.0 * rng.normal(size=x.shape)], -1) @ TILT
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    for (i, j), _ in np.ndenumerate(x):
        poles.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[i, j])))
    (ku, mu), (kv, mv) = _spline(nu, p, often), _spline(nv, q, often)
    return Geom_BSplineSurface(poles, ku, kv, mu, mv, p, q)


def _bezier(rng) -> Geom_BezierSurface:
    x, y = np.meshgrid(np.linspace(0, 20, 7), np.linspace(0, 20, 5), indexing="ij")
    P = np.stack([x, y, 8.0 * rng.normal(size=x.shape)], -1) @ TILT
    poles = TColgp_Array2OfPnt(1, 7, 1, 5)
    for (i, j), _ in np.ndenumerate(x):
        poles.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[i, j])))
    return Geom_BezierSurface(poles)


def _turned(rng) -> Geom_SurfaceOfRevolution:
    poles = TColgp_Array1OfPnt(1, 9)
    for i, x in enumerate(np.linspace(0, 20, 9)):
        poles.SetValue(i + 1, gp_Pnt(*map(float, np.array([x, 25 + 8 * rng.normal(), 0]) @ TILT)))
    axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*map(float, TILT[0])))
    return Geom_SurfaceOfRevolution(Geom_BSplineCurve(poles, *_spline(9, 1, 1), 1), axis)


def _box(face) -> np.ndarray:
    edges = TopTools_IndexedMapOfShape()
    topexp.MapShapes(face, TopAbs_EDGE, edges)
    all_ = [topods.Edge(edges.FindKey(i + 1)) for i in range(edges.Size())]
    return boxes([face], [e for e in all_ if not BRep_Tool.Degenerated(e)], 1e-6)[0][0]


def _points(surface, window, n: int = 40) -> np.ndarray:
    u, v = np.linspace(*window[:2], n), np.linspace(*window[2:], n)
    return np.array([surface.Value(float(a), float(b)).Coord() for a in u for b in v])


@pytest.mark.parametrize(
    "kind",
    ["1x1", "1x3", "2x2", "3x3", "3x3 with creases", "offset", "Bezier", "offset of a Bezier",
     "turned polyline"],
)  # fmt: skip
def test_a_wavy_face_lies_in_its_box(kind):
    """The kernel's tight box left out up to 12 mm of such a face, its safe one is too large; of a
    part of a Bezier surface that one too left out up to 0.2 mm."""
    rng, window = np.random.default_rng(1), WINDOW
    for _ in range(25):
        if kind == "turned polyline":
            surface, window = _turned(rng), (0.4, 2.1, 0.21, 0.63)
        elif "Bezier" in kind:
            surface, window = _bezier(rng), (0.05, 0.95, 0.1, 0.9)
        else:
            surface = _wavy(rng, *{"1x1": (1, 1), "1x3": (1, 3), "2x2": (2, 2)}.get(kind, (3, 3)),
                            often=3 if "creases" in kind else 1)  # fmt: skip
        if "offset" in kind:
            surface = Geom_OffsetSurface(surface, 0.3)
        face = BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face()
        P, (lo, hi) = _points(surface, window), _box(face)
        assert (P >= lo).all()
        assert (P <= hi).all()
        if "offset" not in kind and "turned" not in kind:  # and is not much larger than the face
            assert (hi - lo).sum() < 1.25 * np.ptp(P, axis=0).sum()


def _spindle(ring: float, tube: float) -> Geom_ToroidalSurface:
    return Geom_ToroidalSurface(gp_Ax3(gp_Pnt(1, 2, 3), gp_Dir(0, 0, 1)), ring, tube)


def _turned_parabola() -> Geom_SurfaceOfRevolution:
    at = gp_Ax2(gp_Pnt(4, 7, 7), gp_Dir(-1.7, 0.2, 0.3), gp_Dir(0.4, -1.2, 0.7))
    axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(-0.2, -0.7, 1.5))
    return Geom_SurfaceOfRevolution(Geom_Parabola(at, 2.7), axis)


@pytest.mark.parametrize(("surface", "window"), [
    (_spindle(2.0, 9.0), (1.63, 3.98, 1.76, 4.09)), (_spindle(4.0, 7.0), (0.32, 2.65, 2.7, 4.57)),
    (_turned_parabola(), (0.2, 1.0, -7.3, 7.6)),
])  # fmt: skip
def test_a_face_turned_about_an_axis_lies_in_its_box(surface, window):
    """The kernel's boxes left out 2.3, 0.67 and 0.46 mm, and a plate beside the face was nearest to
    a point on it."""
    face = BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face()
    P, (lo, hi) = _points(surface, window), _box(face)
    assert (P >= lo).all()
    assert (P <= hi).all()
    assert (hi - lo).sum() < 1.02 * np.ptp(P, axis=0).sum()


def test_an_extrusion_lies_in_the_box_of_its_edges():
    poles = TColgp_Array1OfPnt(1, 9)
    rng = np.random.default_rng(4)
    for i, x in enumerate(np.linspace(0, 20, 9)):
        poles.SetValue(i + 1, gp_Pnt(float(x), float(8 * rng.normal()), 0.0))
    wave = Geom_BSplineCurve(poles, *_spline(9, 3, 1), 3)
    for way in ((0, 0, 1), (0.3, 0, 1), (0.1, 0.2, -0.3)):
        basis = Geom_SurfaceOfLinearExtrusion(wave, gp_Dir(*map(float, way)))
        for surface in (basis, Geom_OffsetSurface(basis, 2.0)):
            window = (0.05, 0.93, -2.0, 3.0)
            P = _points(surface, window)
            lo, hi = _box(BRepBuilderAPI_MakeFace(surface, *window, 1e-5).Face())
            assert (P >= lo).all()
            assert (P <= hi).all()
            assert (hi - lo).sum() < 1.05 * np.ptp(P, axis=0).sum()


def test_a_folded_offset_lies_in_its_box():
    """Past its radius of curvature an offset turns back, and is lowest at the fold: its basis, half
    of a trough that sags in the middle, is level nowhere in the face. 0.08 mm were left out."""
    poles = TColgp_Array2OfPnt(1, 3, 1, 3)
    for i, (x, z) in enumerate(((0.0, 0.0), (1.0, 0.0), (2.0, 2.0))):  # z = x^2 / 2
        for j, sag in enumerate((0.2, -0.2, 0.2)):
            poles.SetValue(i + 1, j + 1, gp_Pnt(x, 1.5 * j, z + sag))
    basis = geomconvert.SurfaceToBSplineSurface(Geom_BezierSurface(poles))
    surface, window = Geom_OffsetSurface(basis, 2.0), (0.15, 0.6, 0.0, 1.0)
    P = _points(surface, window)
    lo, hi = _box(BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face())
    rim = P.reshape(40, 40, 3)[..., 2]
    assert P[:, 2].min() < min(rim[[0, -1]].min(), rim[:, [0, -1]].min()) - 0.05
    assert (P >= lo).all()
    assert (P <= hi).all()


@pytest.mark.parametrize("kind", ["cut", "pulled"])
def test_a_face_on_a_tilted_parabola_lies_in_its_box(kind):
    """The kernel takes the apex for the only extreme of a parabola: up to 1.5 mm were left out of a
    plane cut through a cone, and of a swept parabola."""
    at = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*map(float, TILT[1])), gp_Dir(*map(float, TILT[0])))
    arc, ends = Geom_Parabola(at, 2.0), (-8.0, 7.0)
    if kind == "cut":
        rim = BRepBuilderAPI_MakeEdge(arc, *ends).Edge()
        chord = BRepBuilderAPI_MakeEdge(arc.Value(ends[1]), arc.Value(ends[0])).Edge()
        face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(rim, chord).Wire(), True).Face()
    else:
        surface = Geom_SurfaceOfLinearExtrusion(arc, gp_Dir(*map(float, TILT[1])))
        face = BRepBuilderAPI_MakeFace(surface, *ends, 0.0, 0.1, 1e-7).Face()
    P = np.array([arc.Value(float(t)).Coord() for t in np.linspace(*ends, 500)])
    lo, hi = _box(face)
    assert (P >= lo).all()
    assert (P <= hi).all()
    assert (hi - lo).sum() < np.ptp(P, axis=0).sum() + 0.3


def test_a_folded_offset_curve_lies_in_its_box():
    """The kernel's tight box left out up to 0.7 mm at the folds."""
    rng, n = np.random.default_rng(2), 150
    for _ in range(40):
        poles = TColgp_Array1OfPnt(1, n)
        for i, x in enumerate(np.linspace(0, 100, n)):
            poles.SetValue(i + 1, gp_Pnt(float(x), float(rng.normal()), 0.0))
        wave = Geom_BSplineCurve(poles, *_spline(n, 3, 1), 3)
        curve = Geom_OffsetCurve(wave, 3.0, gp_Dir(0, 0, 1))
        P = np.array([curve.Value(float(t)).Coord() for t in np.linspace(0, 1, 2000)])
        lo, hi = boxes([], [BRepBuilderAPI_MakeEdge(curve).Edge()], 1e-6)[1][0]
        assert (P >= lo).all()
        assert (P <= hi).all()


def test_a_closed_spline_in_another_period():
    """The poles are those of the period the face is in."""
    poles = TColgp_Array2OfPnt(1, 8, 1, 2)
    for i in range(8):
        for j in range(2):
            a = 2 * np.pi * i / 8
            poles.SetValue(i + 1, j + 1, gp_Pnt(10 * np.cos(a), 6 * np.sin(a), 5.0 * j))
    ku, mu = TColStd_Array1OfReal(1, 9), TColStd_Array1OfInteger(1, 9)
    kv, mv = TColStd_Array1OfReal(1, 2), TColStd_Array1OfInteger(1, 2)
    for i in range(9):
        ku.SetValue(i + 1, i / 8)
        mu.SetValue(i + 1, 1)
    for i in (0, 1):
        kv.SetValue(i + 1, float(i))
        mv.SetValue(i + 1, 2)
    surface = Geom_BSplineSurface(poles, ku, kv, mu, mv, 3, 1, True, False)
    for window in ((0.9, 1.3, 0.0, 1.0), (2.05, 2.4, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)):
        P = _points(surface, window)
        lo, hi = _box(BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face())
        assert (P >= lo).all()
        assert (P <= hi).all()
        assert (hi - lo).sum() < 1.05 * np.ptp(P, axis=0).sum()


def test_a_point_on_a_wavy_face_is_nearest_to_it():
    """A plate beside the face was named: the face had been dropped for its box."""
    rng = np.random.default_rng(1)
    for _ in range(12):
        surface = _wavy(rng, 3, 3)
        face = BRepBuilderAPI_MakeFace(surface, *WINDOW, 1e-7).Face()
        P = _points(surface, WINDOW)
        for x in range(3):
            top = P[P[:, x].argmax()]
            beside = np.array(top)
            beside[x] += 0.2
            plate = Geom_Plane(gp_Pnt(*map(float, beside)), gp_Dir(*map(float, np.eye(3)[x])))
            both, bld = TopoDS_Compound(), BRep_Builder()
            bld.MakeCompound(both)
            bld.Add(both, face)
            bld.Add(both, BRepBuilderAPI_MakeFace(plate, -3.0, 3.0, -3.0, 3.0, 1e-7).Face())
            assert BRepDistance(both).distance(top[None]).distance[0] < 1e-6


@pytest.mark.parametrize("curve", ["hyperbola", "parabola"])
def test_feet_on_a_turned_curve_without_an_end(curve):
    """Every foot on the hyperbola was missed, and some on the parabola, by up to 13 mm: the kernel
    looked for them along the whole endless curve."""
    at = gp_Ax2(gp_Pnt(3.0, 1.0, 0.0), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0))
    basis = Geom_Hyperbola(at, 4.0, 3.0) if curve == "hyperbola" else Geom_Parabola(at, 2.0)
    window = (0.3, 2.5, -0.9, 1.1) if curve == "hyperbola" else (0.3, 2.5, -4.0, 7.0)
    surface = Geom_SurfaceOfRevolution(basis, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    face = BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face()
    d = BRepDistance(face).distance(_points(surface, window, 12))
    assert d.distance.max() < 1e-6


def test_a_curve_with_ends_keeps_its_own_range():
    """Only what has no end is cut to the face; a trimmed curve stays as it was."""
    curve = Geom_Parabola(gp_Ax2(gp_Pnt(3, 1, 0), gp_Dir(0, 1, 0)), 2.0)
    axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    surface = Geom_SurfaceOfRevolution(Geom_TrimmedCurve(curve, -4.0, 7.0), axis)
    window = (0.3, 2.5, -3.0, 6.0)
    d = BRepDistance(BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face())
    assert d._proj._bounds(0) == pytest.approx(surface.Bounds())
