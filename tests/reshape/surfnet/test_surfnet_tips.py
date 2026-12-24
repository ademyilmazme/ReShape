"""The tip of a narrow face keeps its width when its two edges are solved one by one (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bcurve import Curve
from reshape.geometry.primitives import primitive_distance
from reshape.surfnet import Clearance, EdgeInput
from reshape.surfnet.clearance import AT_CORNER_MM, MIN_CORNER_MM
from reshape.surfnet.skeleton import NEAR_MM, Skeleton, SolvedEdge
from reshape.surfnet.tips import FADES, LEAST, OPENS, keep_tips

CUBIC = np.r_[[0.0] * 4, [1.0] * 4]
R = 5.0  # mm: fillets that touch the floor along the two edges
S = np.geomspace(5e-4, 1.0, 60)  # distances from the tip
FLOOR, FILLET, FREE = 0, 1, 2

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


def _curve(height, slope) -> Curve:
    """The curve y = height(x) on the floor from x = 0 to 10, a cubic: exact for parabolas."""
    x = np.array([0.0, 10.0])
    y, d = np.array([height(v) for v in x]), np.array([slope(v) for v in x])
    P = np.array([[0.0, y[0], 0], [10 / 3, y[0] + d[0] * 10 / 3, 0],
                  [20 / 3, y[1] - d[1] * 10 / 3, 0], [10.0, y[1], 0]])  # fmt: skip
    return Curve(P, np.ones(4), CUBIC, 3)


def _line(slope: float = 0.0) -> Curve:
    return _curve(lambda x: slope * x, lambda x: slope)


def _bow(slope: float = 0.0, bend: float = 0.1) -> Curve:
    return _curve(lambda x: slope * x + 0.5 * bend * x * x, lambda x: slope + bend * x)


def _network(line: Curve, bow: Curve, faces=((FLOOR, FILLET), (FLOOR, FREE)), bend=0.1):
    """A straight edge and a bow that leave the origin side by side: the floor between them ends
    in a tip of the width ``bend`` x^2 / 2. ``line`` and ``bow`` are their solved curves."""
    ref = (_line(), _bow(bend=bend))
    V = np.array([ref[0].poles[0], ref[0].poles[-1], ref[1].poles[-1]])
    edges = {e: EdgeInput(e, faces[e], 0.0, 1.0, 0, e + 1, c, c) for e, c in enumerate(ref)}
    solved = {e: SolvedEdge(e, faces[e], 0.0, 1.0, 0, e + 1, c, 0.0, 0.0, {})
              for e, c in enumerate((line, bow))}  # fmt: skip
    return Skeleton(V, np.zeros(3), ({}, {}, {}), solved, Clearance(edges, V), 0.0125)


def _plane(z) -> tuple[str, dict]:
    x = np.cross(z, [0.3, 0.5, 0.9])
    return "plane", {"O": np.zeros(3), "z": np.array(z, float), "x": x / np.linalg.norm(x)}


ON = {FLOOR: _plane(Z), FILLET: ("cylinder", {"O": R * Z, "z": X, "x": Y, "R": R})}


def _width(sk: Skeleton, s: np.ndarray = S) -> np.ndarray:
    line, bow = (sk.edges[e].curve.evaluate(s / 10) for e in (0, 1))
    return (bow - line)[:, 1]


def _same(a: Skeleton, b: Skeleton) -> bool:
    return all(a.edges[e] is b.edges[e] for e in b.edges)


def test_edges_that_have_crossed_at_a_tip_open_again():
    """The line is turned by 0.001 rad: the edges cross up to 0.02 mm from the tip. They get
    their order and at least half of the width asked for back, by moves that leave neither the
    floor nor the fillet."""
    sk = _network(_line(1e-3), _bow())
    assert _width(sk)[S < 0.0195].max() < 0.0
    out, info = keep_tips(sk, ON)
    assert (info["tips"], info["opened"], info["left"]) == (1, 1, [])
    assert np.all(_width(out) > 0.99 * LEAST * OPENS * S**2)
    assert 0.0 < info["largest_move_mm"] < 1e-3
    for e, faces in ((0, (FLOOR, FILLET)), (1, (FLOOR,))):
        P = out.edges[e].curve.evaluate(np.linspace(0.0, 1.0, 2001))
        for k in faces:
            before = primitive_distance(*ON[k], sk.edges[e].curve.evaluate(np.linspace(0, 1, 2001)))
            assert np.abs(primitive_distance(*ON[k], P)).max() <= np.abs(before).max() + NEAR_MM


def test_an_opened_tip_changes_nothing_else():
    """The vertex stays, the curves are the old ones from where the move has ended, and the ends
    of the move leave no kink: neighbouring samples turn as they did."""
    sk = _network(_line(1e-3), _bow())
    out, info = keep_tips(sk, ON)
    last = 0.05 * 1.02  # the turned line leaves less than half of the width asked for up to there
    assert info["edges_moved"] == 2
    for e in (0, 1):
        old, new = sk.edges[e].curve, out.edges[e].curve
        assert np.array_equal(new.evaluate([0.0]), old.evaluate([0.0]))
        t = np.linspace(1.3 * FADES * last / 10, 1.0, 500)
        assert np.abs(new.evaluate(t) - old.evaluate(t)).max() < 1e-12
        s = np.geomspace(1e-3, 0.5, 400)
        turn = [c.derivative(s / 10)[:, 1] / c.derivative(s / 10)[:, 0] for c in (old, new)]
        assert np.abs(turn[1] - turn[0]).max() < 4e-3
        t = np.linspace(0, 1, 5001)
        off = np.linalg.norm(new.evaluate(t) - sk.clearance.edges[e].predicted.evaluate(t), axis=1)
        assert out.edges[e].moved_mm == pytest.approx(off.max(), rel=0.1)


def test_a_tip_that_is_wide_enough_is_left_alone():
    sk = _network(_line(1e-6), _bow())
    out, info = keep_tips(sk, ON)
    assert _same(out, sk)
    assert (info["tips"], info["opened"], info["edges_moved"]) == (1, 0, 0)


def test_a_narrow_original_is_asked_for_no_more_than_it_has():
    """A tip that opens with 0.005 s^2 only, an eighth of the usual demand."""
    sk = _network(_line(), _bow(bend=0.01), bend=0.01)
    assert _same(keep_tips(sk, ON)[0], sk)
    sk = _network(_line(1e-4), _bow(bend=0.01), bend=0.01)
    out, info = keep_tips(sk, ON)
    assert info["opened"] == 1
    w = _width(out)
    assert np.all(w > 0.99 * LEAST * 0.005 * S**2)
    assert np.all(w[S < 0.03] < 1.5 * 0.005 * S[S < 0.03] ** 2)


def test_an_edge_between_walls_that_cross_stays_and_the_other_one_moves():
    """The line lies on the floor and on a wall at 90 degrees, so only the bow can give way."""
    walls = {FLOOR: ON[FLOOR], FILLET: _plane(np.array([1e-3, -1.0, 0.0]) / np.hypot(1e-3, 1))}
    sk = _network(_line(1e-3), _bow())
    out, info = keep_tips(sk, walls)
    assert info["opened"] == 1
    t = np.linspace(0.0, 0.05, 400)
    move = [np.linalg.norm(out.edges[e].curve.evaluate(t) - sk.edges[e].curve.evaluate(t), axis=1)
            for e in (0, 1)]  # fmt: skip
    assert move[0].max() < 0.01 * move[1].max()  # along itself
    assert np.all(_width(out) > 0.99 * LEAST * OPENS * S**2)


def test_a_tip_between_two_such_edges_is_left_and_named():
    """Both edges lie on walls that cross the floor at 90 degrees and have turned towards each
    other: the edges cross up to 0.08 mm from the tip, and only the walls could open it."""
    r, turn = 10.0, 4e-3
    walls = {FLOOR: ON[FLOOR], FILLET: _plane(np.array([turn, -1.0, 0.0]) / np.hypot(turn, 1)),
             FREE: ("cylinder", {"O": r * Y, "z": Z, "x": X, "R": r})}  # fmt: skip
    sk = _network(_line(turn), _bow())
    out, info = keep_tips(sk, walls)
    assert _same(out, sk)
    assert info["opened"] == 0
    (left,) = info["left"]
    assert (left["vertex"], left["edges"]) == (1, [1, 2])
    assert left["left"] < 0.0  # changed sides


def test_edges_that_part_at_a_corner_are_no_tip():
    """A corner of 20 degrees between the line and its neighbour."""
    slope = np.tan(np.radians(20.0))
    ref = (_line(), _line(slope))
    V = np.array([ref[0].poles[0], ref[0].poles[-1], ref[1].poles[-1]])
    edges = {e: EdgeInput(e, (FLOOR, e + 1), 0.0, 1.0, 0, e + 1, c, c) for e, c in enumerate(ref)}
    solved = {e: SolvedEdge(e, (FLOOR, e + 1), 0.0, 1.0, 0, e + 1, c, 0.0, 0.0, {})
              for e, c in enumerate(ref)}  # fmt: skip
    sk = Skeleton(V, np.zeros(3), ({}, {}, {}), solved, Clearance(edges, V), 0.0125)
    out, info = keep_tips(sk, ON)
    assert _same(out, sk)
    assert info["tips"] == 0
    assert out.tips == {}


def test_a_face_beside_a_tip_is_held_to_what_the_solved_edges_leave():
    """The edges of the reference lie 0.05 r^2 apart, the solved ones only 0.025 r^2: the walls on
    either side are as close as that, and a budget taken from the reference is twice too wide."""
    sk = _network(_line(), _bow(bend=0.05))
    r = np.array([1e-4, 0.002, 0.01, 0.05, 0.1, 0.25, 9.0])
    t = r / 10
    wide = sk.corner_budget(0, t)
    assert wide == pytest.approx(sk.clearance.corner_budget(0, t, 0.0125))
    out, info = keep_tips(sk, ON)
    assert info["tips"] == 1
    assert _same(out, sk)
    for e in (0, 1):
        ((other, s, width),) = out.tips[e, 0]  # the end at the tip, and only that one
        assert other == 1 - e
        assert width == pytest.approx(0.025 * s**2, rel=3e-3)
    assert set(out.tips) == {(0, 0), (1, 0)}
    at = np.maximum(r, AT_CORNER_MM)
    want = np.minimum(np.maximum(0.2 * 0.025 * at**2, MIN_CORNER_MM), wide)
    assert out.corner_budget(0, t) == pytest.approx(want, rel=0.02)
    assert out.corner_budget(0, t)[3] < 0.6 * wide[3]
    assert out.corner_budget(0, t)[-1] == wide[-1]
    assert np.array_equal(out.budget(0, t), sk.budget(0, t))  # what has to be met is the same


def test_the_way_the_material_moved_is_the_way_the_tip_opens():
    """The whole part is turned by 90 degrees about the edge: the width goes with it."""

    def carried(P):  # x stays, y -> z
        return np.c_[np.zeros(len(P)), -P[:, 1] - P[:, 2], P[:, 1] - P[:, 2]]

    sk = _network(_line(), _bow())
    turned = {}
    for e, c in enumerate((_line(1e-3), _bow())):
        P = c.poles @ np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
        x = sk.edges[e]
        turned[e] = SolvedEdge(e, x.faces, 0.0, 1.0, x.v0, x.v1, c.with_poles(P), 0.0, 0.0, {})
    sk = Skeleton(sk.vertices, sk.vertex_moved_mm, sk.vertex_discrepancy, turned, sk.clearance,
                  sk.budget_mm)  # fmt: skip
    on = {FLOOR: _plane(-Y), FILLET: ("cylinder", {"O": -R * Y, "z": X, "x": Z, "R": R})}
    out, info = keep_tips(sk, on, carried)
    assert (info["tips"], info["opened"], info["left"]) == (1, 1, [])
    line, bow = (out.edges[e].curve.evaluate(S / 10) for e in (0, 1))
    assert np.all((bow - line)[:, 2] > 0.99 * LEAST * OPENS * S**2)
