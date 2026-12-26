"""A border that runs to a point and back on one line of a surface is no two edges."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.kernel import build
from reshape.kernel.build import analytic_solid
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.folds import folded
from reshape.kernel.queries import volume
from reshape.kernel.tangency import Moved

ROOM = 0.01
WALL, CUT, SIDE = 0, 1, 2


def _wedge(high: float, beside: float = 0.0):
    """The border between the wall z = 0 and the plane x = 0, from a corner 1 (``high`` above the
    wall, ``beside`` the plane) back to a point 2 and from there along the wall, past the corner, to
    the corner 9; and the border of the wall with its other neighbour. ``(V, loops)``."""
    y = [0.0, -0.06, -0.05, -0.03, -0.01, 0.005, 0.03, 0.4, 1.0]
    V = np.array([[-1.0, 0.0, 0.0], [beside, y[0], high], *([0.0, b, 0.0] for b in y[1:])])
    ways = [([1, 2], CUT), ([2, 3, 4, 5, 6, 7, 8, 9], CUT), ([9, 0, 1], SIDE)]
    back = [(list(reversed(c)), WALL) for c, r in reversed(ways) if r == CUT]
    return V, {WALL: [ways], CUT: [[([1, 9], SIDE), *back]]}


def _feet(r, P):
    """On the wall z = 0, on the plane x = 0."""
    return P * ([1.0, 1.0, 0.0] if r == WALL else [0.0, 1.0, 1.0])


@pytest.mark.parametrize("backwards", [False, True])
def test_the_edge_goes_past_a_wedge_without_a_width(backwards):
    V, loops = _wedge(0.04)
    if backwards:  # (the shorter way second)
        loops = {r: [[(list(reversed(c)), nb) for c, nb in reversed(loop)] for loop in ls]
                 for r, ls in loops.items()}  # fmt: skip
    asked = []

    def feet(r, P):
        asked.append(r)
        return _feet(r, P)

    # the point, and what the wall's border passes on the way back to the corner
    assert folded(V, loops, {2}, feet, ROOM) == {2, 3, 4, 5, 6}
    assert WALL in asked


@pytest.mark.parametrize("beside", [0.02, -0.02])
def test_a_wedge_with_a_width_on_both_surfaces_stays(beside):
    V, loops = _wedge(0.04, beside)
    assert folded(V, loops, {2}, _feet, ROOM) == set()


def test_only_the_given_corners_are_looked_at():
    V, loops = _wedge(0.04)
    assert folded(V, loops, {1, 9}, _feet, ROOM) == set()


def test_a_strip_between_two_points_is_left_to_the_segmentation():
    """Both of its sides are one line: there would be no edge left."""
    V, _loops = _wedge(0.04)
    V = np.r_[V, [[0.0, 1.0, 0.0]]]
    loops = {WALL: [[([2, 3, 4, 9], CUT), ([9, 8, 7, 2], CUT)]],
             CUT: [[([2, 7, 8, 9], WALL), ([9, 4, 3, 2], WALL)]]}  # fmt: skip
    assert folded(V, loops, {2, 9}, _feet, ROOM) == set()


def test_two_ways_that_end_side_by_side_stay():
    """Nothing of the longer way goes on: the strip is closed by a third face."""
    V, loops = _wedge(0.04)
    loops = {WALL: [[([1, 2], CUT), ([2, 3, 4, 5], CUT), ([5, 0, 1], SIDE)]], CUT: []}
    V[5, 1] = 0.0
    assert folded(V, loops, {2}, _feet, ROOM) == set()


def _block() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """A plate with a block on it at x > 0, y < 0. The plate's top is flat for x < 0; for x > 0 it
    comes down from 0.04 at the block to the same height at y = 2: a wedge of the plane x = 0, the
    side of the block, is between the two, and one plane (z = 0.015) holds both of them."""
    h = 0.04
    faces = [(WALL, [(-1, y, 0), (0, y, 0), (0, y + 1, 0), (-1, y + 1, 0)]) for y in range(-1, 3)]
    ramp = [h, h / 2, 0, 0]
    for y in range(3):
        a, b = ramp[y], ramp[y + 1]
        faces.append((WALL, [(0, y, a), (1, y, a), (1, y + 1, b), (0, y + 1, b)]))
    faces += [
        (CUT, [(0, 0, 0), (0, 0, h), (0, 1, h / 2), (0, 1, 0)]),
        (CUT, [(0, 1, 0), (0, 1, h / 2), (0, 2, 0)]),
    ]
    side = [(0, -1, 0), (0, -1, 1), (0, 0, 1), (0, 0, h), (0, 0, 0)]
    faces += [(CUT, [(0, -0.5, 0.5), a, b]) for a, b in zip(side, side[1:] + side[:1], strict=True)]
    faces += [
        (2, [(0, 0, h), (0, 0, 1), (1, 0, 1), (1, 0, h)]),
        (3, [(0, -1, 1), (1, -1, 1), (1, 0, 1), (0, 0, 1)]),
        (4, [(1, -1, -2), (1, 3, -2), (1, 3, 0), (1, 2, 0), (1, 1, h / 2), (1, 0, h)]),
        (4, [(1, -1, -2), (1, 0, h), (1, 0, 1), (1, -1, 1)]),
        (5, [(-1, -1, -2), *((-1, y, 0) for y in range(-1, 4)), (-1, 3, -2)]),
        (6, [(-1, 3, -2), (-1, 3, 0), (0, 3, 0), (1, 3, 0), (1, 3, -2)]),
        (7, [(0, -1, 0), (-1, -1, 0), (-1, -1, -2), (1, -1, -2), (1, -1, 1), (0, -1, 1)]),
        (8, [(-1, -1, -2), (-1, 3, -2), (1, 3, -2), (1, -1, -2)]),
    ]
    at, T, labels = {}, [], []
    for label, corners in faces:
        v = [at.setdefault(tuple(map(float, c)), len(at)) for c in corners]
        T += [[v[0], a, b] for a, b in zip(v[1:-1], v[2:], strict=True)]
        labels += [label] * (len(v) - 2)
    planes = {0: (0, 0, 1, 0.015), 1: (-1, 0, 0, 0), 2: (0, 1, 0, 0), 3: (0, 0, 1, 1),
              4: (1, 0, 0, 1), 5: (-1, 0, 0, 1), 6: (0, 1, 0, 3), 7: (0, -1, 0, 1),
              8: (0, 0, -1, 2)}  # fmt: skip
    fits = {r: ("plane", {"n": np.array(p[:3], float), "d": float(p[3])})
            for r, p in planes.items()}  # fmt: skip
    return np.array(list(at)), np.array(T), np.array(labels), fits


def test_a_wall_with_a_wedge_across_it_is_built(monkeypatch):
    """The corner of the wedge stays at its vertex, 0.04 above the point where the other border of
    it passes: two edges, one line on the wall. Without the rule the solid is open."""
    V, T, labels, fits = _block()
    directed = T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    assert {(a, b) for a, b in directed.tolist()} == {(b, a) for a, b in directed.tolist()}
    monkeypatch.setattr(build, "MANY", 0)

    def built():
        moved = Moved()
        moved.sagitta_mm = 1e-3
        moved.network(fits)
        moved.make_plain([WALL])  # its corners are held
        solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=ROOM, moved=moved)
        return solid, info, moved

    solid, info, moved = built()
    assert solid is not None, info
    assert analyzer_report(solid).valid
    assert closure_report(solid).free_edges == ()
    assert len(moved.passed) == 4  # the point, one vertex of its short way, two of the long one
    assert len(solid.index.faces) == 9
    assert len(solid.index.edges) == 21
    assert volume(solid) == pytest.approx(8 * 2.0 + 1.0, abs=0.1)
    monkeypatch.setattr(build, "folded", lambda *_a: set())
    solid, info, _moved = built()
    assert solid is None
    assert "the shell is open at 3 edges" in info["failed"]
    assert WALL in info["failed_regions"]
