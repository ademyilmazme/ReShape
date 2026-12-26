"""The linear problems of the search, on the worked example of report 43, section 28, and on random
ones against a plain search."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from reshape.native.fit import (
    Linear,
    certified,
    fewest,
    least_maximum,
    least_squares,
    linear,
    solve,
    without_idle,
)


def _flange(centres=0.18, radii=0.03, free=(0, 1)):
    """13 rows: outer radius, six hole centres, six hole radii; columns: Ro, Dh."""
    jac = np.zeros((13, 2))
    jac[:7, 0], jac[7:, 1] = 1.0, 0.5
    want = np.concatenate([[0.18], np.broadcast_to(centres, 6), np.full(6, radii)])
    use = np.isin([0, 1], free)
    return linear(jac * use, -want, 0.1, [-5.0, -5.0], [5.0, 5.0])


def test_the_six_hole_flange_is_recovered():
    m = _flange()
    assert m.change(solve(m, 0.8)) == pytest.approx([0.18, 0.06], abs=1e-5)


def test_alternating_holes_cannot_be_met_and_that_is_proven():
    m = _flange(0.18 + 0.12 * np.array([1, -1, 1, -1, 1, -1]))
    z = solve(m, 0.8)
    left = m.left(z)
    assert m.change(z) == pytest.approx([0.18, 0.06], abs=1e-3)
    assert np.sqrt(np.mean(left**2)) == pytest.approx(0.08152, abs=1e-4)  # that says nothing
    _, level, weights = least_maximum(m)
    assert level == pytest.approx(1.2, abs=1e-6)
    assert certified(m, weights) == pytest.approx(1.2, abs=1e-6)
    assert certified(m, weights, 0.1) == pytest.approx(1.1, abs=1e-6)  # the model may be off


def test_what_is_locked_stays_and_the_rest_is_fitted_all_the_same():
    m = _flange(free=(1,))
    assert m.change(solve(m, 0.8)) == pytest.approx([0.0, 0.06], abs=1e-3)


def _random(seed, fixed=False):
    rng = np.random.default_rng(seed)
    jac, r = rng.normal(size=(14, 4)), rng.normal(size=14) * 0.3
    row = rng.normal(size=(1, 4)) if fixed else None
    return linear(jac, r, 0.1, np.full(4, -0.4), np.full(4, 0.4), row, [0.05] if fixed else None)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("fixed", [False, True])
def test_the_bound_is_below_every_change_that_is_allowed(seed, fixed):
    m = _random(seed, fixed)
    z, level, weights = least_maximum(m)
    bound = certified(m, weights)
    assert m.worst(z) == pytest.approx(level)
    assert bound == pytest.approx(level, rel=1e-6)
    rng = np.random.default_rng(seed)
    x = m.low + (m.high - m.low) * rng.random((4000, 4))
    if fixed:
        a = m.fixed[0]
        x -= ((x @ a - m.due[0]) / (a @ a))[:, None] * a
        x = x[np.all((x >= m.low) & (x <= m.high), axis=1)]
        assert m.fixed @ z == pytest.approx(m.due, abs=1e-9)
    worst = (np.abs(m.r + x @ m.a.T) / m.limit).max(axis=1)
    assert worst.min() >= bound - 1e-9


def test_a_bound_on_the_controls_is_kept():
    m = linear(np.eye(2), np.array([-1.0, -0.2]), 0.1, [-0.5, -0.5], [0.5, 0.5])
    assert m.change(least_squares(m)) == pytest.approx([0.5, 0.2], abs=1e-3)


def test_the_step_holds_the_worst_place_within_its_share_when_that_is_possible():
    jac = np.array([[1.0], [1.0], [1.0], [1.0]])
    m = linear(jac, np.array([0.0, 0.0, 0.0, -0.15]), 0.1, [-1.0], [1.0])
    z = solve(m, 0.8)
    assert np.abs(m.left(z)).max() == pytest.approx(0.08, abs=1e-3)  # least squares alone: 0.1125


def test_a_change_that_improves_nothing_is_left_out():
    m = linear(np.eye(3), np.array([-0.2, -0.0005, 0.0]), 0.1, [-1.0] * 3, [1.0] * 3)
    z = without_idle(m, least_squares(m), 0.8, 2e-3)
    assert np.flatnonzero(z).tolist() == [0]


def test_the_fewest_changes_are_as_few_as_a_plain_search_finds():
    rng = np.random.default_rng(3)
    jac = rng.normal(size=(12, 5))
    r = -(jac[:, 1] * 0.4 + jac[:, 3] * 0.3) + 0.02 * rng.normal(size=12)
    m = linear(jac, r, 0.1, [-1.0] * 5, [1.0] * 5)
    z, proven = fewest(m, solve(m, 0.8), np.ones(5), 0.8)
    assert proven
    assert m.worst(z) <= 0.8 + 1e-6

    def possible(keep):
        k = list(keep)
        part = Linear(m.a[:, k], m.r, m.limit, m.scale[k], m.low[k], m.high[k], m.fixed[:, k],
                      m.due)  # fmt: skip
        return least_maximum(part)[1] <= 0.8

    fewer = [c for n in range(np.count_nonzero(z)) for c in itertools.combinations(range(5), n)]
    assert not any(possible(c) for c in fewer)
