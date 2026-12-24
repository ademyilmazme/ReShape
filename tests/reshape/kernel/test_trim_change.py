"""How far the trimming curves of two shapes with the same faces are apart: sideways, and at their
ends (reports 37 and 39)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom2d import Geom2d_BSplineCurve
from OCC.Core.gp import gp_Pnt2d, gp_Vec2d
from OCC.Core.TColgp import TColgp_Array1OfPnt2d
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.kernel import ShapeHandle
from reshape.kernel.facegeom import surface_deviation, trim_change

EDGE = 3


def _pair(shape):
    a = ShapeHandle.from_shape(shape, "a")
    return a, ShapeHandle.from_shape(BRepBuilderAPI_Copy(a.shape).Shape(), "b")


def _box():
    return _pair(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())


def _trim(h, e=EDGE):
    """The edge, one of its faces and its trimming curve there, with the ends in (u, v)."""
    ix = h.index
    f = sorted(set(ix.edge_faces[e]))[0]
    edge, face = ix.edge(ix.edges[e]), ix.face(ix.faces[f])
    curve, t0, t1 = BRep_Tool.CurveOnSurface(edge, face)
    ends = [np.array([curve.Value(t).X(), curve.Value(t).Y()]) for t in (t0, t1)]
    return f, edge, face, curve, (t0, t1), ends


def _polygon(points, knots):
    """The polygon through ``points`` at the parameters ``knots``."""
    n = len(points)
    P, K, M = TColgp_Array1OfPnt2d(1, n), TColStd_Array1OfReal(1, n), TColStd_Array1OfInteger(1, n)
    for i, (x, t) in enumerate(zip(points, knots, strict=True), 1):
        P.SetValue(i, gp_Pnt2d(*map(float, x)))
        K.SetValue(i, float(t))
        M.SetValue(i, 2 if i in (1, n) else 1)
    return Geom2d_BSplineCurve(P, K, M, 1)


def _put(edge, face, curve):
    BRep_Builder().UpdateEdge(edge, curve, face, 0.01)


def test_a_moved_trimming_curve_is_seen_where_the_surfaces_agree():
    a, b = _box()
    aside, ends = trim_change(a, b)
    assert not np.any([aside, ends])
    f, edge, face, curve, _, (p, q) = _trim(b)
    move = np.array([3e-3, 4e-3])
    along = (q - p) / np.linalg.norm(q - p)
    curve.Translate(gp_Vec2d(*move))
    _put(edge, face, curve)
    aside, ends = trim_change(a, b)
    # past the end of the written curve the way to it counts as well
    assert np.linalg.norm(move - move @ along * along) <= aside[f] <= 5.001e-3
    assert ends[f] == pytest.approx(5e-3)
    assert np.count_nonzero(aside) == np.count_nonzero(ends) == 1
    assert max(d for d, _ in surface_deviation(a, b)) == 0.0


def test_a_new_parameter_changes_nothing():
    a, b = _box()
    f, edge, face, _, (t0, t1), (p, q) = _trim(b)
    s = np.array([0.0, 0.2, 0.7, 1.0])
    x = np.array([0.0, 0.35, 0.5, 1.0])[:, None]  # up to a fifth of the edge along it
    _put(edge, face, _polygon(p + x * (q - p), t0 + s * (t1 - t0)))
    aside, ends = trim_change(a, b)
    assert max(aside[f], ends[f]) < 1e-9


@pytest.mark.parametrize("short", [0.0005, 0.0167])
def test_a_curve_that_stops_short_of_its_corner_is_seen_at_the_end_only(short):
    """What the STEP reader made of an edge of SimJEB 192: the same line, 0.0167 mm shorter."""
    a, b = _box()
    f, edge, face, _, (t0, t1), (p, q) = _trim(b)
    q = q - short * (q - p) / np.linalg.norm(q - p)
    _put(edge, face, _polygon([p, q], [t0, t1]))
    aside, ends = trim_change(a, b)
    assert aside[f] < 1e-9
    assert ends[f] == pytest.approx(short, rel=1e-6)


@pytest.mark.parametrize("half", [0.05, 5e-4])
def test_a_bump_between_the_ends_is_seen(half):
    """Also one that is much narrower than the places the curves used to be compared at."""
    a, b = _box()
    f, edge, face, _, (t0, t1), (p, q) = _trim(b)
    across = np.array([p[1] - q[1], q[0] - p[0]]) / np.linalg.norm(q - p)
    s = np.array([0.0, 0.47 - half, 0.47, 0.47 + half, 1.0])
    points = p + s[:, None] * (q - p) + np.array([0, 0, 4e-3, 0, 0])[:, None] * across
    _put(edge, face, _polygon(points, t0 + s * (t1 - t0)))
    aside, ends = trim_change(a, b)
    assert aside[f] == pytest.approx(4e-3, rel=0.2)
    assert ends[f] < 1e-9


def test_both_curves_along_a_seam_are_compared():
    a, b = _pair(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape())
    aside, ends = trim_change(a, b)
    assert not np.any([aside, ends])
    ix = b.index
    side = ix.surface_types.index("cylinder")
    face = ix.face(ix.faces[side])
    edge = next(ix.edge(e) for e in ix.edges if BRep_Tool.IsClosed(ix.edge(e), face))
    one = BRep_Tool.CurveOnSurface(edge, face)[0]
    two = BRep_Tool.CurveOnSurface(edge.Reversed(), face)[0]
    two.Translate(gp_Vec2d(1e-3, 0.0))  # rad, on a radius of 5 mm
    BRep_Builder().UpdateEdge(edge, one, two, face, 0.01)
    aside, _ = trim_change(a, b)
    assert aside[side] == pytest.approx(5e-3, rel=1e-6)


@pytest.mark.parametrize("turns", [1, -2])
def test_a_curve_whole_periods_away_is_not_sideways(turns):
    """A STEP reader puts the rims of some cylinders into another period. The points are the same:
    a move of 110 mm was reported there."""
    a, b = _pair(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape())
    ix = b.index
    side = ix.surface_types.index("cylinder")
    face = ix.face(ix.faces[side])
    edge = next(ix.edge(e) for e in ix.edges if not BRep_Tool.IsClosed(ix.edge(e), face))
    curve = BRep_Tool.CurveOnSurface(edge, face)[0]
    curve.Translate(gp_Vec2d(turns * 2.0 * np.pi, 2e-3))
    _put(edge, face, curve)
    aside, ends = trim_change(a, b)
    assert aside[side] == pytest.approx(2e-3, rel=1e-6)
    assert ends[side] == pytest.approx(abs(turns) * 10.0 * np.pi, rel=1e-6)


def test_edges_are_compared_through_the_edge_map():
    a, _ = _box()
    n = len(a.index.edges)
    assert not np.any(trim_change(a, a, tuple(range(n))))
    swapped = list(range(n))
    swapped[0], swapped[1] = 1, 0
    assert np.any(trim_change(a, a, tuple(swapped))[0] > 1.0)
