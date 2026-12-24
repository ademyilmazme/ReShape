"""Curves as rational Bezier pieces and as polylines with a proven distance (kernel.curvehull)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.Geom import (
    Geom_BezierCurve,
    Geom_BSplineCurve,
    Geom_Circle,
    Geom_Ellipse,
    Geom_Hyperbola,
    Geom_Line,
    Geom_Parabola,
    Geom_TrimmedCurve,
)
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_Circle, Geom2d_Ellipse, Geom2d_Line
from OCC.Core.Geom2dConvert import Geom2dConvert_BSplineCurveToBezierCurve
from OCC.Core.gp import gp_Ax2, gp_Ax22d, gp_Dir, gp_Dir2d, gp_Pln, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array1OfPnt2d
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

import reshape.kernel.curvehull as curvehull
from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.kernel.curvehull import (
    bezier_pieces,
    chords,
    edge_polyline,
    lines,
    parameters,
    pcurve_spline,
    spline,
)

TOL = np.array([1e-4, 3e-4])


def _curve(rng, p: int, inner: list[int], rational: bool) -> Geom2d_BSplineCurve:
    """A random curve of degree ``p`` whose inner knots have the multiplicities ``inner``."""
    n = p + 1 + sum(inner)
    P, w = TColgp_Array1OfPnt2d(1, n), TColStd_Array1OfReal(1, n)
    for i in range(1, n + 1):
        P.SetValue(i, gp_Pnt2d(3.0 * i + rng.normal(), 4.0 * rng.normal()))
        w.SetValue(i, float(rng.uniform(0.5, 2.0)) if rational else 1.0)
    mult = [p + 1, *inner, p + 1]
    t = np.cumsum(rng.uniform(0.2, 1.0, len(mult)))
    K, M = TColStd_Array1OfReal(1, len(mult)), TColStd_Array1OfInteger(1, len(mult))
    for i, (x, m) in enumerate(zip(t, mult, strict=True), start=1):
        K.SetValue(i, float(x))
        M.SetValue(i, m)
    return Geom2d_BSplineCurve(P, w, K, M, p)


def _distance(line: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Of points ``x`` from a polyline."""
    a, d = line[:-1], np.diff(line, axis=0)
    L2 = np.maximum(np.einsum("kj,kj->k", d, d), 1e-300)
    t = np.clip(np.einsum("nkj,kj->nk", x[:, None] - a, d) / L2, 0.0, 1.0)
    return np.linalg.norm(x[:, None] - a - t[..., None] * d, axis=2).min(1)


def _points(c, n: int = 601) -> np.ndarray:
    t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
    return np.array([c.Value(float(x)).Coord() for x in t])


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize(
    ("p", "inner"), [(1, [1, 1]), (2, [1, 2, 1]), (3, [1, 3, 2]), (5, [2, 1, 5])]
)
def test_the_pieces_are_those_of_the_kernel(p, inner, rational):
    c = _curve(np.random.default_rng(10 * p + rational), p, inner, rational)
    (got,) = bezier_pieces([spline(c, 2)])
    conv = Geom2dConvert_BSplineCurveToBezierCurve(c)
    assert len(got) == conv.NbArcs() == len(inner) + 1
    for i, P in enumerate(got, start=1):
        arc = conv.Arc(i)
        w = np.array([arc.Weight(j) for j in range(1, p + 2)])
        X = np.array([arc.Pole(j).Coord() for j in range(1, p + 2)])
        assert np.abs(P[:, 2] - w).max() < 1e-13 * w.max()
        assert np.abs(P[:, :2] / P[:, 2:] - X).max() < 1e-12
    assert np.array_equal(got[1:, 0], got[:-1, -1])  # one piece begins where the last one ends


def test_curves_of_different_degrees_are_converted_together():
    rng = np.random.default_rng(3)
    kinds = [(3, [1, 1]), (1, []), (3, [2]), (2, [1]), (3, [])]
    curves = [spline(_curve(rng, p, inner, True), 2) for p, inner in kinds]
    alone = [bezier_pieces([c])[0] for c in curves]
    for a, b in zip(alone, bezier_pieces(curves), strict=True):
        assert np.allclose(a, b, rtol=0, atol=1e-13)


def test_a_curve_with_a_negative_weight_has_no_pieces_and_the_others_do():
    c = _curve(np.random.default_rng(5), 3, [1], True)
    P, t, p = spline(c, 2)
    bad = P.copy()
    bad[1] *= -1.0  # this pole is a control point of the first piece
    got = bezier_pieces([(P, t, p), (bad, t, p), (P, t, p)])
    assert got[1] is None
    assert np.array_equal(got[0], got[2])


def test_every_chord_holds_its_bound_and_each_curve_keeps_its_own():
    rng = np.random.default_rng(8)
    splines = [
        _curve(rng, p, inner, True) for p, inner in ((3, [1, 1]), (2, [1]), (3, []), (4, [2]))
    ]
    pieces = bezier_pieces([spline(c, 2) for c in splines])
    together = chords(pieces, TOL)
    for c, P, (X, sag) in zip(splines, pieces, together, strict=True):
        ((X1, sag1),) = chords([P], TOL)
        assert np.array_equal(X, X1)
        assert np.array_equal(sag, sag1)
        x = _points(c)
        assert np.allclose(X[[0, -1]], x[[0, -1]], rtol=0, atol=1e-13)
        assert _distance(X, x).max() <= sag.max() * (1 + 1e-9) + 1e-14
        assert _distance(X / TOL, x / TOL).max() <= 1.0 + 1e-9
        # in the order of the curve: no chord turns back
        assert (np.diff(X[:, 0]) > 0).mean() > 0.9


def test_a_straight_line_is_one_chord():
    line = Geom2d_Line(gp_Pnt2d(1.0, 2.0), gp_Dir2d(3.0, 4.0))
    ((X, sag),) = chords(bezier_pieces([pcurve_spline(line, 0.5, 3.0)]), TOL)
    assert np.allclose(X, [[1.3, 2.4], [2.8, 4.4]])
    assert np.array_equal(sag, [0.0])


@pytest.mark.parametrize("turn", [0.4, 3.0, 2 * math.pi])
def test_conics_are_converted_exactly(turn):
    ax = gp_Ax22d(gp_Pnt2d(1.0, -2.0), gp_Dir2d(0.6, 0.8), True)
    (P,) = bezier_pieces([pcurve_spline(Geom2d_Circle(ax, 5.0), 0.3, 0.3 + turn)])
    ((X, sag),) = chords([P], np.full(2, 1e-3))
    assert np.abs(np.hypot(*(X - [1.0, -2.0]).T) - 5.0).max() < 1e-12
    assert 0.0 < sag.max() <= 1e-3
    (Q,) = bezier_pieces([pcurve_spline(Geom2d_Ellipse(ax, 5.0, 2.0), 0.3, 0.3 + turn)])
    ((X, _),) = chords([Q], np.full(2, 1e-3))
    a, b = (X - [1.0, -2.0]) @ [0.6, 0.8], (X - [1.0, -2.0]) @ [-0.8, 0.6]
    assert np.abs((a / 5.0) ** 2 + (b / 2.0) ** 2 - 1.0).max() < 1e-12


def test_a_part_of_a_spline_is_cut_out_and_a_whole_one_taken_as_it_is():
    c = _curve(np.random.default_rng(12), 3, [1, 1], True)
    f, last = c.FirstParameter(), c.LastParameter()
    P, t, p = pcurve_spline(c, f, last)
    own = spline(c, 2)
    assert p == 3
    assert np.array_equal(P, own[0])
    assert np.array_equal(t, own[1])
    a, b = f + 0.1 * (last - f), f + 0.8 * (last - f)
    (part,) = bezier_pieces([pcurve_spline(c, a, b)])
    for end, x in ((part[0, 0], a), (part[-1, -1], b)):
        assert np.allclose(end[:2] / end[2], c.Value(x).Coord(), rtol=0, atol=1e-12)


def _ring(rng, n: int = 7, dim: int = 2):
    """A closed periodic cubic curve about ``(20, 10)`` (``z`` = 0), its period from 8 to 25."""
    P = TColgp_Array1OfPnt2d(1, n) if dim == 2 else TColgp_Array1OfPnt(1, n)
    for i in range(n):
        a, r = 2.0 * math.pi * i / n, float(rng.uniform(4.0, 6.0))
        x, y = 20.0 + r * math.cos(a), 10.0 + r * math.sin(a)
        P.SetValue(i + 1, gp_Pnt2d(x, y) if dim == 2 else gp_Pnt(x, y, 0.0))
    t = np.cumsum(np.r_[0.0, rng.uniform(1.0, 3.5, n)])
    K, M = TColStd_Array1OfReal(1, n + 1), TColStd_Array1OfInteger(1, n + 1)
    for i, x in enumerate(t, start=1):
        K.SetValue(i, float(x))
        M.SetValue(i, 1)
    return (Geom2d_BSplineCurve if dim == 2 else Geom_BSplineCurve)(P, K, M, 3, True)


def _along(c, f: float, last: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along the pieces of a curve between two parameters and the curve's own there."""
    form = pcurve_spline(c, f, last)
    (line,) = lines(bezier_pieces([form]), np.full(2, 1e-4))
    at = parameters(c, (f, last), form, line.place)
    assert at[[0, -1]] == pytest.approx([f, last], abs=1e-12 * (last - f))
    assert (np.diff(at) > 0).all()
    return line.points, np.array([c.Value(float(x)).Coord() for x in at])


def test_a_closed_spline_that_misses_its_period_by_rounding_is_taken_as_it_is():
    """OpenCascade cuts such a curve from memory that it never wrote: of 38 rims of holes in the
    results of Report 37, 13 had points up to 47 mm off."""
    rng = np.random.default_rng(2)
    for _ in range(60):
        c = _ring(rng)
        P = c.Period()
        for off in (-4e-14, -2e-15, 0.0, 2e-15, 3e-14):
            got, want = _along(c, 0.0, P + off)
            assert np.abs(got - want).max() < 1e-12


@pytest.mark.parametrize(("first", "turn"), [(0.3, 0.9), (0.7, 0.6), (0.7, 1.0), (-0.4, 0.7)])
def test_a_part_of_a_closed_spline_may_go_on_across_its_end(first, turn):
    c = _ring(np.random.default_rng(6))
    P = c.Period()
    got, want = _along(c, first * P, (first + turn) * P)
    assert np.abs(got - want).max() < 1e-12


@pytest.mark.parametrize("first", [-1.0, 5.0, 7.0])
def test_a_circle_may_begin_outside_its_first_turn(first):
    """The kernel puts the beginning of a trimmed circle into the first turn: its places were not
    known then."""
    c = Geom2d_Circle(gp_Ax22d(gp_Pnt2d(1.0, -2.0), gp_Dir2d(0.6, 0.8), True), 5.0)
    got, want = _along(c, first, first + 3.0)
    assert np.abs(got - want).max() < 1e-12


def test_a_range_past_the_end_of_a_spline_goes_on_as_the_kernel_evaluates_it():
    c = _curve(np.random.default_rng(3), 3, [1, 1], False)
    f, last = c.FirstParameter(), c.LastParameter()
    for a, b in ((f - 0.01, last), (f, last + 0.02), (f - 0.01, f + 0.05), (f + 0.4, last + 0.02)):
        got, want = _along(c, a, b)
        assert np.abs(got - want).max() < 1e-11


def test_a_range_beside_a_spline_is_refused():
    c = _curve(np.random.default_rng(3), 3, [1, 1], False)
    with pytest.raises(ValueError, match="no part of the spline"):
        pcurve_spline(c, 0.5, 0.5)


def test_the_outline_of_a_plate_closes_round_a_hole_with_a_closed_spline_as_rim():
    """Its outline was dropped and all of the plane examined, also where the hole is: a solid of
    ABC 1349 stayed undecided at four pairs of faces that are far apart."""
    rng = np.random.default_rng(4)
    for _ in range(12):
        c = _ring(rng, dim=3)
        rim = BRepBuilderAPI_MakeEdge(c, 0.0, c.Period() - 3e-14).Edge()
        outer = BRepBuilderAPI_MakePolygon()
        for x, y in ((0, 0), (40, 0), (40, 20), (0, 20)):
            outer.Add(gp_Pnt(x, y, 0))
        outer.Close()
        face = BRepBuilderAPI_MakeFace(gp_Pln(), outer.Wire())
        face.Add(BRepBuilderAPI_MakeWire(rim).Wire())
        h = ShapeHandle.from_shape(face.Face(), "plate")
        pc = BRep_Tool.CurveOnSurface(rim, face.Face())[0]
        fp = face_patches(h, 0)
        assert pc.IsPeriodic()
        assert len(fp.trim) > 40
        assert np.abs(fp.trim[..., 0] - 20.0).max() < 20.0 + 1e-9
        assert np.abs(fp.trim[..., 1] - 10.0).max() < 10.0 + 1e-9


def test_the_number_of_chords_of_one_curve_is_limited(monkeypatch):
    """A curve that would need more stays as it is, with the bound it has; the others go on."""
    rng = np.random.default_rng(4)
    pieces = bezier_pieces([spline(_curve(rng, 3, [1] * 6, False), 2),
                            spline(_curve(rng, 3, [], False), 2)])  # fmt: skip
    free = chords(pieces, TOL)
    assert [len(s) > 40 for _, s in free] == [True, True]
    monkeypatch.setattr(curvehull, "MAX_CHORDS", len(free[1][1]))
    (_, sag), (X, own) = chords(pieces, TOL)
    assert len(sag) <= len(free[1][1])
    assert sag.max() > free[0][1].max()
    assert np.array_equal(X, free[1][0])
    assert np.array_equal(own, free[1][1])


AT = gp_Ax2(gp_Pnt(1.0, 2.0, 3.0), gp_Dir(0.3, -0.2, 1.0))


def _arch() -> Geom_BezierCurve:
    P = TColgp_Array1OfPnt(1, 4)
    for i, p in enumerate(((0, 0, 0), (1, 6, 0), (8, 5, 3), (9, 0, 1)), start=1):
        P.SetValue(i, gp_Pnt(*map(float, p)))
    return Geom_BezierCurve(P)


@pytest.mark.parametrize(
    ("curve", "first", "last"),
    [
        (Geom_Line(gp_Pnt(1, 2, 3), gp_Dir(1, 1, 0)), -2.0, 7.0),
        (Geom_Circle(AT, 5.0), 0.3, 4.0),
        (Geom_Circle(AT, 5.0), 0.0, 2 * math.pi),
        (Geom_Circle(AT, 5.0), 5.0, 8.0),
        (_ring(np.random.default_rng(9), dim=3), 3.0, 11.0),
        (Geom_Ellipse(AT, 5.0, 2.0), 0.3, 6.0),
        (Geom_Parabola(AT, 1.5), -3.0, 5.0),
        (Geom_Hyperbola(AT, 3.0, 2.0), -1.2, 1.7),
        (Geom_TrimmedCurve(Geom_Hyperbola(AT, 3.0, 2.0), 0.1, 1.7), 0.2, 1.1),
        (_arch(), 0.0, 1.0),
        (_arch(), 0.2, 0.7),
    ],
)
def test_the_points_of_an_edge_have_its_own_parameters(curve, first, last):
    """Where a plane cuts a cone the edge is a hyperbola: its places were not known, and beside
    such an edge nothing could be shown at once (report 39)."""
    h = ShapeHandle.from_shape(BRepBuilderAPI_MakeEdge(curve, first, last).Edge(), "edge")
    line = edge_polyline(h, 0, 1e-3)
    assert line.params[0] == pytest.approx(first, abs=1e-12)
    assert line.params[-1] == pytest.approx(last, abs=1e-12)
    assert (np.diff(line.params) > 0).all()
    want = np.array([curve.Value(float(t)).Coord() for t in line.params])
    assert np.abs(line.points - want).max() < 1e-12
    assert np.allclose(line.legs.sum(1), np.diff(line.points, axis=0), atol=1e-12)
    # the way between two places of one chord's part is a sum of its legs, none of them backwards
    k = len(line.params) // 2 - 1
    t = np.linspace(line.params[k], line.params[k + 1], 5)
    x = np.array([curve.Value(float(a)).Coord() for a in t])
    for d in np.diff(x, axis=0):
        c = np.linalg.lstsq(line.legs[k].T, d, rcond=None)[0]
        assert np.allclose(line.legs[k].T @ c, d, atol=1e-9)
        if len(line.legs[k]) <= 2:
            assert (c > -1e-9).all()


def test_an_edge_that_would_need_more_chords_says_how_far_it_is(monkeypatch):
    """The bound that was reached counts, not the one asked for (up to 4 times too small)."""
    h = ShapeHandle.from_shape(BRepBuilderAPI_MakeEdge(Geom_Circle(AT, 500.0)).Edge(), "edge")
    curve = Geom_Circle(AT, 500.0)
    monkeypatch.setattr(curvehull, "MAX_CHORDS", 16)
    line = edge_polyline(h, 0, 1e-3)
    assert len(line.points) <= 17
    x = np.array([curve.Value(float(t)).Coord() for t in np.linspace(0, 2 * math.pi, 997)])
    assert 1e-3 < _distance(line.points, x).max() <= line.sag
