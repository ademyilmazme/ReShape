"""Loose edges of a CAD file put where their faces meet, within the file's own tolerance."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch
from reshape.surfnet.settle import (
    LOOSE_MM,
    FaceUse,
    FileEdge,
    Settled,
    _feet,
    _leaves,
    continued,
    in_step,
    measured,
    reach,
    settle,
)
from reshape.surfnet.skeleton import PatchSupport

LONG = 30.0


def _plane(o, a, b) -> Patch:
    """The parallelogram ``o + u a + v b`` for ``u, v`` in [0, 1]."""
    o, a, b = (np.array(x, float) for x in (o, a, b))
    poles = np.array([[o, o + b], [o + a, o + a + b]])
    line = np.array([0.0, 0.0, 1.0, 1.0])
    return Patch(poles, np.ones((2, 2)), line, line, 1, 1)


FLOOR = _plane((-5, -20, 0), (LONG + 10, 0, 0), (0, 40, 0))
WALL = _plane((-5, 0, -20), (LONG + 10, 0, 0), (0, 0, 40))  # they meet on the x axis


def _line(p, q) -> Curve:
    return Curve(np.array([p, q], float), np.ones(2), np.array([0.0, 0.0, 1.0, 1.0]), 1)


def _along(slip=lambda t: 0.0 * t, v: float = 0.5):
    """The trimming curve of an edge along x at the height ``v``, out of step by ``slip`` mm."""
    return lambda t: np.column_stack([(5 + LONG * t + slip(t)) / (LONG + 10), np.full(len(t), v)])


def _edge(curve: Curve, uses, tol: float) -> FileEdge:
    return FileEdge(curve, 0.0, 1.0, 0, 1, tuple(uses), tol)


def _both(slip=lambda t: 0.0 * t):
    return FaceUse(0, FLOOR, _along(slip)), FaceUse(1, WALL, _along(slip))


def _settle(edge: FileEdge, tol: float, fixed=()) -> Settled:
    return settle({7: edge}, edge.curve.evaluate(np.array([0.0, 1.0])), {0: tol, 1: tol}, fixed)


def _gaps(edge: FileEdge, new: Settled) -> list[float]:
    """The largest distance of the edge's points from the points of its faces, on a fine grid."""
    t = np.linspace(0.0, 1.0, 2001)
    C = new.curves.get(7, edge.curve).evaluate(t)
    out = []
    for use in edge.uses:
        uv = new.trims[7, use.face].evaluate(t) if (7, use.face) in new.trims else use.trim(t)
        out.append(float(np.linalg.norm(use.patch.evaluate(uv[:, 0], uv[:, 1]) - C, axis=1).max()))
    return out


def test_an_edge_that_is_right_stays():
    new = _settle(_edge(_line((0, 0, 0), (LONG, 0, 0)), _both(), 0.05), 0.05)
    assert (new.vertices, new.curves, new.trims, new.gap_mm) == ({}, {}, {}, {})
    close = 0.9 * LOOSE_MM  # nearer than what is worth a change
    near = _settle(_edge(_line((0, close, 0), (LONG, close, 0)), _both(), 0.05), 0.05)
    assert not near.curves


def test_an_edge_beside_its_faces_comes_back_with_its_vertices():
    edge = _edge(_line((0, 0.03, -0.02), (LONG, 0.03, -0.02)), _both(), 0.05)
    new = _settle(edge, 0.05)
    assert sorted(new.vertices) == [0, 1]
    ends = np.array([new.vertices[0], new.vertices[1]])
    assert np.abs(ends[:, 1:]).max() < 2e-3
    assert np.abs(ends[:, 0] - [0.0, LONG]).max() < 2e-3  # by the least move
    c = new.curves[7]
    assert np.abs(c.evaluate(np.array([0.0, 1.0])) - ends).max() < 1e-12
    assert np.abs(c.evaluate(np.linspace(0, 1, 501))[:, 1:]).max() < 2e-3
    assert max(_gaps(edge, new)) < LOOSE_MM
    before, after = new.gap_mm[7]
    assert before == pytest.approx(np.hypot(0.03, 0.02), rel=1e-6)
    assert after < LOOSE_MM


def test_no_farther_than_the_file_allows():
    """What the file states is all the freedom there is: the rest of the gap stays, reported."""
    edge = _edge(_line((0, 0.05, 0), (LONG, 0.05, 0)), _both(), 0.02)
    new = _settle(edge, 0.02)
    t = np.linspace(0, 1, 101)
    if new.curves:
        moved = np.linalg.norm(new.curves[7].evaluate(t) - edge.curve.evaluate(t), axis=1)
        assert moved.max() <= 0.02 * (1 + 1e-6)
    assert new.gap_mm[7][1] == pytest.approx(max(_gaps(edge, new)), abs=1e-3)
    assert new.gap_mm[7][1] > 0.02


def test_a_trimming_curve_out_of_step_is_renewed_and_the_edge_stays():
    """SimJEB 248, edge 17: 0.19 mm apart at an edge that lies on its face."""
    edge = _edge(
        _line((0, 0, 0), (LONG, 0, 0)), _both(lambda t: 0.19 * np.sin(np.pi * t) ** 2), 0.2
    )
    new = _settle(edge, 0.2)
    assert not new.vertices
    assert not new.curves
    assert sorted(new.trims) == [(7, 0), (7, 1)]
    assert max(_gaps(edge, new)) < 5e-4
    assert new.gap_mm[7][0] == pytest.approx(0.19, rel=0.01)


def test_only_the_trimming_curve_is_renewed_where_nothing_else_may_change():
    """An edge on its face with the trimming curve 0.03 mm beside it: the edge stays."""
    beside = FaceUse(0, FLOOR, _along(v=0.5 + 0.03 / 40.0))
    edge = _edge(_line((0, 0, 0), (LONG, 0, 0)), (beside,), 0.0)
    X, t = edge.curve.evaluate(np.array([0.0, 1.0])), np.linspace(0.0, 1.0, 501)
    trims, gaps = in_step({7: edge}, X, set())
    before, after = gaps[7, 0]
    assert before == pytest.approx(0.03)
    assert after < 1e-6
    np.testing.assert_allclose(trims[7, 0].evaluate(t)[:, 1], 0.5, atol=1e-9)
    held, gaps = in_step({7: edge}, X, {0, 1})  # its ends have to stay: nothing comes closer
    assert not held
    assert gaps[7, 0] == (before, before)


def test_a_trimming_curve_may_pass_an_open_end_by_an_interpolation_error():
    def bow(past: float) -> Curve:  # its poles lie twice as far beyond the end as the curve
        poles = [(0.2, 0.0, 0), (0.5, -2.0 * past, 0), (0.8, 0.0, 0)]
        return Curve(np.array(poles), np.ones(3), np.r_[np.zeros(3), np.ones(3)], 2)

    point = Patch(np.where(np.arange(2)[None, :, None] == 0, 0.0, FLOOR.poles),
                  FLOOR.weights, FLOOR.uknots, FLOOR.vknots, 1, 1)  # fmt: skip
    np.testing.assert_allclose(reach(bow(0.01)), [[0.2, -0.01], [0.8, 0.0]], atol=1e-12)
    assert [_leaves(FLOOR, bow(past)) for past in (0.0, 5e-5, 1e-3)] == [False, False, True]
    assert [_leaves(point, bow(past)) for past in (0.0, 5e-5)] == [False, True]


def test_the_speed_of_an_edge_may_jump():
    """ABC 00009778, edge 61: a cubic edge whose speed halves within a hundredth of its length.
    Looked at between the points of the first grid only, 0.075 mm were left and not reported."""
    x = LONG * np.array([0.0, 0.1, 0.2, 0.2815, 0.2830, 0.2845, 0.42, 0.6, 0.8, 1.0])
    knots = np.r_[[0.0] * 4, 0.2, 0.28, 0.2805, 0.285, 0.2855, 0.6, [1.0] * 4]
    P = np.column_stack([x, np.zeros(10), np.zeros(10)])
    curve = Curve(P, np.ones(10), knots, 3)
    even = FaceUse(0, FLOOR, _along()), FaceUse(1, WALL, _along())
    edge = _edge(curve, even, 0.01)
    assert max(_gaps(edge, Settled())) > 1.0
    new = _settle(edge, 0.01)
    assert max(_gaps(edge, new)) < 5e-3
    assert new.gap_mm[7][1] >= 0.5 * max(_gaps(edge, new))


def test_between_tangent_faces_that_lie_apart_it_goes_to_the_middle():
    """There is no line where they meet: what is left is half their distance, and it is said."""
    above = _plane((-5, -20, 0.04), (LONG + 10, 0, 0), (0, 40, 0))
    uses = FaceUse(0, FLOOR, _along()), FaceUse(1, above, _along())
    edge = _edge(_line((0, 0, 0), (LONG, 0, 0)), uses, 0.05)
    new = _settle(edge, 0.05)
    z = new.curves[7].evaluate(np.linspace(0, 1, 101))[:, 2]
    assert np.abs(z - 0.02).max() < 2e-3
    assert new.gap_mm[7][1] == pytest.approx(0.02, abs=2e-3)


def test_a_vertex_on_a_seam_or_a_pole_stays():
    edge = _edge(_line((0, 0.03, 0), (LONG, 0.03, 0)), _both(), 0.05)
    new = _settle(edge, 0.05, fixed=(0, 1))
    assert not new.vertices
    if 7 in new.curves:
        ends = new.curves[7].evaluate(np.array([0.0, 1.0]))
        assert np.abs(ends - [[0, 0.03, 0], [LONG, 0.03, 0]]).max() < 1e-12


def test_what_does_not_come_closer_is_not_changed():
    """The edge is in the middle already."""
    above = _plane((-5, -20, 0.04), (LONG + 10, 0, 0), (0, 40, 0))
    uses = FaceUse(0, FLOOR, _along()), FaceUse(1, above, _along())
    new = _settle(_edge(_line((0, 0, 0.02), (LONG, 0, 0.02)), uses, 0.05), 0.05)
    assert (new.vertices, new.curves, new.trims) == ({}, {}, {})
    assert new.gap_mm[7] == pytest.approx((0.02, 0.02))


def test_moves_that_do_not_come_to_rest_are_told_from_none_needed(monkeypatch):
    edge = _edge(_line((0, 0.03, 0), (LONG, 0.03, 0)), _both(), 0.05)
    assert _settle(edge, 0.05).agreed
    monkeypatch.setattr("reshape.surfnet.settle.ROUNDS", 0)
    new = _settle(edge, 0.05)
    assert not new.agreed
    assert (new.vertices, new.curves, new.trims) == ({}, {}, {})
    assert new.gap_mm[7] == pytest.approx((0.03, 0.03))


def test_the_gap_of_an_edge_is_that_of_its_farthest_trimming_curve():
    """A seam has two on one face."""
    line = _line((0, 0, 0), (LONG, 0, 0))
    uses = FaceUse(0, FLOOR, _along()), FaceUse(0, FLOOR, _along(v=0.5 + 0.004 / 40))
    assert measured(_edge(line, uses, 0.01)) == pytest.approx(0.004, rel=1e-9)
    assert measured(_edge(line, uses[:1], 0.01)) < 1e-12


def test_a_corner_whose_faces_do_not_meet_goes_between_them():
    """The wall and the end of the second edge are 0.03 mm apart where they should meet."""
    first = _edge(_line((0, 0.03, 0), (LONG, 0.03, 0)), _both(), 0.05)
    ridge = _plane((LONG, -20, -20), (0, 40, 0), (0, 0, 40))
    apart = _plane((LONG - 20, 0.03, -20), (40, 0, 0), (0, 0, 40))

    def up(u: float):
        return lambda t: np.column_stack([np.full(len(t), u), 0.5 + 0.25 * t])

    uses = FaceUse(2, ridge, up(20.03 / 40)), FaceUse(3, apart, up(0.5))
    second = FileEdge(_line((LONG, 0.03, 0), (LONG, 0.03, 10)), 0.0, 1.0, 1, 2, uses, 0.05)
    X = np.array([[0, 0.03, 0], [LONG, 0.03, 0], [LONG, 0.03, 10]])
    new = settle({7: first, 8: second}, X, dict.fromkeys(range(3), 0.05))
    assert 0.01 < new.vertices[1][1] < 0.02
    ends = {e: new.curves[e].evaluate(np.array([0.0, 1.0])) for e in (7, 8)}
    assert np.array_equal(ends[7][1], ends[8][0])
    y = new.curves[7].evaluate(np.linspace(0, 1, 50))[:, 1]
    assert y.max() <= new.vertices[1][1] + 1e-9


def test_a_surface_is_continued_past_its_open_ends_only():
    longer = continued(FLOOR, (None, None), 0.5)
    assert longer.u_range[0] == pytest.approx(-0.5 / (LONG + 10))
    assert longer.v_range[1] == pytest.approx(1 + 0.5 / 40)
    u, v = np.random.default_rng(1).uniform(0, 1, (2, 50))
    assert np.abs(longer.evaluate(u, v) - FLOOR.evaluate(u, v)).max() < 1e-12
    assert continued(FLOOR, (1.0, None), 0.5).u_range == (0.0, 1.0)


def _ball(radius: float) -> Patch:
    """A sphere round the z axis, its poles at v = 0 and 1, as four arcs of a quarter round it."""
    r = np.sqrt(0.5)
    ring = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0]])
    side = np.array([[0, -1], [1, -1], [1, 0], [1, 1], [0, 1]], float)
    wu, wv = np.array([1, r, 1, r, 1, r, 1, r, 1]), np.array([1, r, 1, r, 1])
    poles = np.array([[(x * a, y * a, z) for a, z in side] for x, y in ring]) * radius
    u = np.repeat([0.0, 0.25, 0.5, 0.75, 1.0], [3, 2, 2, 2, 3])
    v = np.repeat([0.0, 0.5, 1.0], [3, 2, 3])
    return Patch(poles, np.outer(wu, wv), u, v, 2, 2)


def test_a_foot_on_the_other_side_of_a_pole_is_found():
    """SimJEB 394, edge 21: the way there leaves the parameter box through the pole, and the point
    stayed 0.135 mm off."""
    ball = _ball(5.0)
    x = np.linspace(-0.4, 0.4, 41)
    X = np.column_stack([x, np.full(41, 0.02), np.sqrt(25.0 - x * x - 0.02**2)])
    here = np.tile([[0.01, 0.97]], (41, 1))  # beside the pole, for all of them
    uv, d = _feet(ball, X, here)
    assert d.max() < LOOSE_MM
    assert np.linalg.norm(ball.evaluate(uv[:, 0], uv[:, 1]) - X, axis=1).max() < LOOSE_MM
    assert PatchSupport(ball, here).distance(X).max() > 0.1  # the search from there alone


def _bent_wall(z: float) -> tuple[Patch, FaceUse]:
    """A wall that meets the floor on a parabola, ``z`` mm beside the x axis in the middle of the
    edge, and the floor with the trimming curve that runs along it."""

    def y(x):
        return 4 * z * x / LONG * (1 - x / LONG)

    slope = 4 * z / LONG * (1 + 10 / LONG) * (LONG + 10)  # of y over u, at u = 0
    rows = [(-5, y(-5.0)), ((LONG + 5 - 5) / 2, y(-5.0) + slope / 2), (LONG + 5, y(LONG + 5.0))]
    poles = np.array([[(x, h, -20), (x, h, 20)] for x, h in rows], float)
    wall = Patch(poles, np.ones((3, 2)), np.repeat([0.0, 1.0], 3), np.repeat([0.0, 1.0], 2), 2, 1)
    floor = FaceUse(0, FLOOR, lambda t: np.column_stack(
        [(5 + LONG * t) / (LONG + 10), 0.5 + y(LONG * t) / 40]))  # fmt: skip
    return wall, floor


def test_an_edge_takes_the_line_its_faces_agree_on():
    """SimJEB 466, edge 57: a straight line in the file, while both faces end on the same bent
    one 0.07 mm beside it. Their trimming curves stay as they are."""
    wall, floor = _bent_wall(0.07)
    edge = _edge(_line((0, 0, 0), (LONG, 0, 0)), (floor, FaceUse(1, wall, _along())), 0.05)
    assert max(_gaps(edge, Settled())) == pytest.approx(0.07, rel=1e-3)  # it states less
    new = _settle(edge, 0.05)
    assert not new.vertices
    assert not new.trims
    t = np.linspace(0, 1, 501)
    P = new.curves[7].evaluate(t)
    assert np.abs(P[:, 1] - 0.28 * t * (1 - t)).max() < 2e-4
    assert np.abs(P[:, 2]).max() < 1e-9
    assert new.gap_mm[7] == pytest.approx((0.07, 0.0), abs=2e-4)


def test_a_line_far_from_what_the_file_states_is_not_taken():
    """There an edge goes no farther than the file allows, and the rest is reported."""
    wall, floor = _bent_wall(0.3)
    edge = _edge(_line((0, 0, 0), (LONG, 0, 0)), (floor, FaceUse(1, wall, _along())), 0.05)
    new = _settle(edge, 0.05)
    t = np.linspace(0, 1, 501)
    if new.curves:
        assert new.curves[7].evaluate(t)[:, 1].max() < 0.1
    assert new.gap_mm[7][1] == pytest.approx(max(_gaps(edge, new)), abs=1e-3)


def test_a_spike_between_two_knots_is_seen():
    """SimJEB 473, edge 15: 0.044 mm on 0.35 of 84 mm, where the trimming curve has close knots."""
    knots = np.r_[[0.0] * 4, 0.5, 0.611, 0.612, 0.613, 0.614, 0.615, 0.8, [1.0] * 4]
    g = np.array([knots[i + 1 : i + 4].mean() for i in range(11)])
    v = np.full(11, 0.5)
    v[5] += 0.05 / 40
    trim = Curve(np.column_stack([(5 + LONG * g) / (LONG + 10), v, 0 * g]), np.ones(11), knots, 3)

    def at(t: np.ndarray) -> np.ndarray:
        return trim.evaluate(t)[:, :2]

    line = _line((0, 0, 0), (LONG, 0, 0))
    seen = _edge(line, (FaceUse(0, FLOOR, at, np.unique(knots)), FaceUse(1, WALL, _along())), 0.01)
    assert max(_gaps(seen, Settled())) > 0.02
    new = _settle(seen, 0.01)
    assert sorted(new.trims) == [(7, 0)]
    assert max(_gaps(seen, new)) < 5e-4
    blind = _edge(line, (FaceUse(0, FLOOR, at), FaceUse(1, WALL, _along())), 0.01)
    assert not _settle(blind, 0.01).trims


def _corner(slip_first, slip_second, tol: float = 0.05, fixed=()):
    """Two edges of the floor that meet at the origin's right end, each with a wall of its own."""
    first = FileEdge(_line((0, 0, 0), (LONG, 0, 0)), 0.0, 1.0, 0, 1,
                     (FaceUse(0, FLOOR, slip_first), FaceUse(1, WALL, _along())), tol)  # fmt: skip
    side = _plane((LONG, -20, -20), (0, 40, 0), (0, 0, 40))
    up = FaceUse(2, side, lambda t: np.column_stack([0.5 + 0.25 * t, np.full(len(t), 0.5)]))
    second = FileEdge(_line((LONG, 0, 0), (LONG, 10, 0)), 0.0, 1.0, 1, 2,
                      (FaceUse(0, FLOOR, slip_second), up), tol)  # fmt: skip
    X = np.array([[0, 0, 0], [LONG, 0, 0], [LONG, 10, 0]], float)
    new = settle({7: first, 8: second}, X, dict.fromkeys(range(3), tol), fixed)
    ends = []
    for e, x, t in ((7, first, 1.0), (8, second, 0.0)):
        got, use = new.trims.get((e, 0)), x.uses[0]
        t = np.array([t])
        ends.append(got.evaluate(t)[0, :2] if got is not None else use.trim(t)[0])
    return new, ends


def _to(y0: float, y1: float):
    """Along the first edge on the floor, ``y0`` beside it at its start and ``y1`` at its end."""
    return lambda t: np.column_stack(
        [(5 + LONG * t) / (LONG + 10), 0.5 + (y0 + (y1 - y0) * t) / 40]
    )


def _away(y0: float, bend: float = 0.0):
    """Along the second edge on the floor, starting ``y0`` too far along it."""
    return lambda t: np.column_stack(
        [(5 + LONG + bend * np.sin(np.pi * t)) / (LONG + 10), 0.5 + (y0 + (10 - y0) * t) / 40]
    )


def test_a_loop_stays_closed_when_one_of_its_curves_is_renewed():
    """The second trimming curve is right to 0.002 mm and stays: the first, renewed for a slip of
    0.05 mm at its start, still ends where the second begins. SimJEB 268 had loops open by 0.007 mm
    after the settling that were closed in the file."""
    new, (a, b) = _corner(_to(0.05, 0.002), _away(0.002))
    assert (7, 0) in new.trims
    assert (8, 0) not in new.trims
    assert np.array_equal(a, b)


def test_a_loop_closes_on_the_vertex_when_all_its_curves_are_renewed():
    new, (a, b) = _corner(_to(0.05, 0.01), _away(0.01, bend=0.03))
    assert {(7, 0), (8, 0)} <= set(new.trims)
    assert np.array_equal(a, b)
    assert np.linalg.norm(FLOOR.evaluate(a[:1], a[1:])[0] - [LONG, 0, 0]) < 1e-9


def test_a_loop_stays_where_the_file_has_it_at_a_vertex_that_stays():
    new, (a, b) = _corner(_to(0.05, 0.01), _away(0.01, bend=0.03), fixed=(1,))
    assert {(7, 0), (8, 0)} <= set(new.trims)
    assert np.array_equal(a, _to(0.05, 0.01)(np.array([1.0]))[0])
    assert np.array_equal(a, b)


def test_beside_a_pole_an_end_that_stays_does_not_drag_its_curve_along():
    """SimJEB 9, edge 994: an edge that ends on the pole of a ball. Its trimming curve ends there a
    quarter turn beside the way it comes in, as the collapsed side has it. A correction that fades
    out in (u, v) turned the whole curve and left 0.05 mm."""
    ball = _ball(5.0)
    a = np.linspace(0.0, 0.2, 41)
    X = np.column_stack([5 * np.sin(a), 0 * a, 5 * np.cos(a)])
    c = Curve(X[[0, 13, 27, 40]], np.ones(4), np.r_[[0.0] * 4, [1.0] * 4], 3)
    t = np.linspace(0, 1, 41)
    uv = _feet(ball, c.evaluate(t[1:]), np.column_stack([np.full(40, 0.001), 1 - a[1:] / np.pi]))[0]

    def trim(s: np.ndarray) -> np.ndarray:
        out = np.column_stack([np.interp(s, t[1:], uv[:, 0]), np.interp(s, t[1:], uv[:, 1])])
        out[:, 1] -= 0.004 * np.sin(np.pi * s)  # out of step on the way
        out[s == 0.0] = 0.25, 1.0
        return out

    flat = _plane((-5, 0, 0), (10, 0, 0), (0, 0, 10))
    wall = FaceUse(1, flat, lambda s: np.column_stack(
        [(c.evaluate(s)[:, 0] + 5) / 10, c.evaluate(s)[:, 2] / 10]))  # fmt: skip
    edge = _edge(c, (FaceUse(0, ball, trim), wall), 0.05)
    new = _settle(edge, 0.05, fixed=(0,))
    assert (7, 0) in new.trims
    assert new.trims[7, 0].evaluate(np.array([0.0]))[0, :2] == pytest.approx([0.25, 1.0], abs=1e-15)
    assert max(_gaps(edge, new)) < 3e-3
