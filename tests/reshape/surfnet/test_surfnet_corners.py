"""Free faces exactly through their corners, as far as that does no harm."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.surfnet import Trace
from reshape.surfnet.corners import harmless, onto_corners, over, through

T = np.linspace(0, 1, 81)
CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
SIDES = [np.c_[T, 0 * T], np.c_[0 * T + 1, T], np.c_[T, 0 * T + 1], np.c_[0 * T, T]]


def _sheet(n=6, wide=20.0) -> Patch:
    x = np.linspace(0, 20, n)
    P = np.stack([*np.meshgrid(x, x * wide / 20, indexing="ij"), np.zeros((n, n))], axis=-1)
    P[..., 2] = np.sin(P[..., 0] / 8) * np.cos(P[..., 1] / 8)
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    return Patch(P, np.ones((n, n)), k, k, 3, 3)


def _at(patch, uv) -> np.ndarray:
    return patch.evaluate(uv[:, 0], uv[:, 1])


def _edges(patch, eps=0.0125) -> list[Trace]:
    """The four sides as they are, each point with the budget ``eps``."""
    return [
        Trace(e, uv, _at(patch, uv), np.full(len(uv), eps), np.zeros(len(uv), bool))
        for e, uv in enumerate(SIDES)
    ]


def _missed(patch, z) -> np.ndarray:
    """The corners of the patch with the heights ``z`` (mm) added."""
    return _at(patch, CORNERS) + np.c_[np.zeros((4, 2)), z]


def test_all_corners_are_met_and_no_pole_moves_farther_than_the_budget():
    patch = _sheet()
    X = _missed(patch, [0.004, -0.004, 0.002, 0.0])
    new = onto_corners(patch, patch, CORNERS, X, _edges(patch), (), 0.0125)
    assert np.abs(_at(new, CORNERS) - X).max() < 1e-12
    assert np.linalg.norm(new.poles - patch.poles, axis=-1).max() == pytest.approx(0.004, rel=1e-3)
    assert over(new, _edges(patch)) < 0.35


def test_a_corner_farther_off_than_the_budget_is_left():
    patch = _sheet()
    X = _missed(patch, [0.004, 0.02, 0.0, 0.0])
    new = onto_corners(patch, patch, CORNERS, X, _edges(patch), (), 0.0125)
    miss = np.linalg.norm(_at(new, CORNERS) - X, axis=1)
    assert miss[[0, 2, 3]].max() < 1e-12
    assert miss[1] == pytest.approx(0.02, rel=1e-6)


def test_a_corner_that_takes_an_edge_out_of_its_budget_is_given_up_alone():
    """The budget of one side is 1e-4 mm in the middle of its first tenth: the corner there cannot
    be met by a net this coarse, the three others can."""
    patch, X = _sheet(), None
    edges = _edges(patch)
    edges[0].budget[4:9] = 1e-4
    X = _missed(patch, [0.004, 0.003, -0.004, 0.002])
    new = onto_corners(patch, patch, CORNERS, X, edges, (), 0.0125)
    miss = np.linalg.norm(_at(new, CORNERS) - X, axis=1)
    assert miss[1:].max() < 1e-12
    assert miss[0] == pytest.approx(0.004, rel=0.02)
    assert over(new, edges) <= 1.0 + 1e-9
    # an edge that the face missed by more than its budget before does not hinder it by that
    edges[0].target[4:9] += [0.0, 0.0, -0.001]
    alone = onto_corners(patch, patch, CORNERS, X, edges, (), 0.0125)
    assert np.linalg.norm(_at(alone, CORNERS) - X, axis=1)[1:].max() < 1e-12
    assert over(alone, edges) <= over(patch, edges) * (1.0 + 1e-9)


@pytest.mark.parametrize("smooth", [(), (0,)])
def test_a_strip_is_not_turned_visibly_at_a_smooth_edge(smooth):
    """0.004 mm at the corner of a strip 5 mm wide turn it by 0.4 degrees there: no harm at a sharp
    edge, but a kink where it goes over smoothly into its neighbour."""
    patch = _sheet(wide=5.0)
    X = _missed(patch, [0.004, 0.0, 0.0, 0.0])
    new = onto_corners(patch, patch, CORNERS, X, _edges(patch), smooth, 0.0125)
    miss = np.linalg.norm(_at(new, CORNERS) - X, axis=1)
    assert miss[1:].max() < 1e-12
    assert miss[0] == pytest.approx(0.004) if smooth else miss[0] < 1e-12


def test_no_pole_runs_away_between_two_corners_close_together():
    """Two corners 0.02 mm apart that are missed in opposite directions: the net could only meet
    both by bending far beside them, so one of them is given up."""
    patch = _sheet()
    uv = np.vstack([CORNERS, [[0.001, 0.0]]])
    X = np.vstack([_missed(patch, [0.004, 0, 0, 0]), _at(patch, uv[4:]) - [0.0, 0.0, 0.004]])
    new = onto_corners(patch, patch, uv, X, _edges(patch), (), 0.0125)
    miss = np.linalg.norm(_at(new, uv) - X, axis=1)
    assert miss[1:4].max() < 1e-12
    assert np.linalg.norm(new.poles - patch.poles, axis=-1).max() <= 0.0125
    assert min(miss[0], miss[4]) < 0.0041


def test_a_side_that_is_one_point_has_no_direction_to_turn():
    """A face with a pole: its normals there do not exist, and the corners are met all the same."""
    P = _sheet().poles.copy()
    P[:, -1] = P[0, -1]
    base = _sheet()
    patch = Patch(P, base.weights, base.uknots, base.vknots, base.p, base.q)
    X = _missed(patch, [0.001, -0.0005, 0.0, 0.0])
    new = onto_corners(patch, patch, CORNERS, X, _edges(patch), (0, 1, 2, 3), 0.0125)
    assert np.abs(_at(new, CORNERS) - X).max() < 1e-12


def test_corners_that_are_met_already_cost_nothing():
    patch = _sheet()
    X = _missed(patch, [2e-6, 0.0, -1e-6, 0.0])
    new = onto_corners(patch, patch, CORNERS, X, _edges(patch), (0, 1, 2, 3), 0.0125)
    assert np.array_equal(new.poles, through(patch, patch, CORNERS, X).poles)


def test_a_corner_that_is_nearly_met_is_given_up_too_where_it_does_harm():
    """8e-6 mm at a corner are nothing, but not beside a budget of 1e-6 mm: such faces left it by up
    to twice, unnoticed (SimJEB 473, 268, 169)."""
    patch, X = _sheet(), None
    edges = _edges(patch)
    edges[0].budget[1] = 1e-6
    X = _missed(patch, [8e-6, 0.0, -8e-6, 0.0])
    new = onto_corners(patch, patch, CORNERS, X, edges, (), 0.0125)
    miss = np.linalg.norm(_at(new, CORNERS) - X, axis=1)
    assert miss[1:].max() < 1e-12
    assert 5e-6 < miss[0] < 1e-5
    assert over(new, edges) <= 1.0 + 1e-9


def test_a_change_is_judged_at_every_point_of_the_edges():
    """A point that misses a budget of 2e-6 mm by half as much again is no leave to miss all others
    by that share: 0.015 mm at the opposite side."""
    patch = _sheet()
    edges = _edges(patch)
    edges[0].budget[40] = 2e-6
    edges[0].target[40, 2] += 3e-6
    for lift, fine in ((0.015, False), (0.012, True)):
        P = patch.poles.copy()
        P[:, -1, 2] += lift
        new = patch.with_poles(P)
        assert over(new, edges) == pytest.approx(over(patch, edges)) == pytest.approx(1.5)
        assert harmless(patch, new, edges, 0.02) is fine
        assert not harmless(patch, new, edges, 0.01)  # the poles move by more than that
