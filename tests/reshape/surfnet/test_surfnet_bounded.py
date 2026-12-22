"""Bounded correction of a pole net and its lower bound (report 39)."""

from __future__ import annotations

import numpy as np

from reshape.surfnet.bounded import Metric, bounded_fit, rank, reach


def _bernstein(n: int, t: np.ndarray) -> np.ndarray:
    from math import comb

    return np.stack([comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)], axis=1)


def test_a_reachable_target_is_met_within_every_distance_and_with_the_least_change():
    t = np.linspace(0, 1, 40)
    C = _bernstein(5, t)
    want = np.random.default_rng(0).normal(0, 0.05, (6, 3))
    eps = np.where(t < 0.1, 1e-5, 1e-2)  # rows that differ by three orders of magnitude
    fit = bounded_fit(C, C @ want, eps, Metric(np.eye(6)))
    assert fit.violation <= 1.0
    assert np.all(np.linalg.norm(C @ fit.x - C @ want, axis=1) <= eps * (1 + 1e-9))
    assert np.linalg.norm(fit.x) < np.linalg.norm(want)  # the distances are used, not zeroed


def test_rows_of_very_different_weight_fall_back_to_an_orthogonal_factorisation():
    t = np.linspace(0, 1, 60)
    C = _bernstein(9, t)
    want = np.random.default_rng(1).normal(0, 0.05, (10, 3))
    eps = np.where(t < 0.2, 1e-11, 1e-2)  # squared: beyond double precision
    fit = bounded_fit(C, C @ want, eps, Metric(np.eye(10)))
    assert np.isfinite(fit.x).all()
    assert np.abs((C @ (fit.x - want))[t >= 0.2]).max() <= 1.1e-2


def test_the_lower_bound_never_exceeds_what_a_correction_reaches():
    """An unreachable target: a bound above one is a statement about the net, so the best
    correction found can never lie below it."""
    t = np.linspace(0, 1, 50)
    rng = np.random.default_rng(2)
    for n in (2, 3, 4):
        C = _bernstein(n, t)
        r = np.c_[np.sin(9 * t), np.cos(7 * t), t**5] * 0.05 + rng.normal(0, 1e-3, (50, 3))
        eps = np.full(50, 5e-3)
        bound = reach(C, r, eps, rounds=20)
        best = bounded_fit(C, r, eps, Metric(1e-9 * np.eye(n + 1)), rounds=200, stall=1.0)
        assert 1.0 < bound <= best.violation * (1 + 1e-9)


def test_a_reachable_target_has_a_bound_below_one_and_rank_counts_the_effective_directions():
    t = np.linspace(0, 1, 30)
    C = _bernstein(3, t)
    x = np.random.default_rng(3).normal(size=(4, 3))
    assert reach(C, C @ x, np.full(30, 1e-3)) < 1e-6
    assert rank(C, np.ones(30)) == 4
    assert rank(np.c_[C, C[:, :2]], np.ones(30)) == 4  # two poles that act like two others
    assert rank(np.zeros((30, 4)), np.ones(30)) == 0


def test_sparse_equations_give_the_same_correction_bound_and_rank():
    """A tensor net solved from its nonzeros: the correction agrees far below any distance."""
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(4)
    t = rng.uniform(0, 1, (900, 2))
    # local rows: hat functions on a 13 x 13 grid
    g = np.linspace(0, 1, 13)
    hat = [np.maximum(0.0, 1.0 - np.abs(t[:, [i]] - g[None]) * 12) for i in (0, 1)]
    C = np.einsum("pi,pj->pij", *hat).reshape(900, -1)
    r = np.c_[np.sin(3 * t[:, 0]), t[:, 1] ** 2, t.prod(1)] * 0.05
    eps = np.where(t[:, 0] < 0.1, 1e-4, 5e-3)
    gram = Metric(1e-2 * np.eye(169))
    dense, sparse = bounded_fit(C, r, eps, gram), bounded_fit(csr_matrix(C), r, eps, gram)
    assert dense.rounds == sparse.rounds
    assert np.abs(dense.x - sparse.x).max() < 1e-8
    # a net that cannot reach the points: both bounds say so and agree
    far = np.c_[np.sin(60 * t[:, 0]), t[:, 1], t[:, 0]] * 0.05
    bounds = [reach(A, far, np.full(900, 1e-3)) for A in (C, csr_matrix(C))]
    assert bounds[0] > 1.0
    assert abs(bounds[0] - bounds[1]) < 1e-6 * bounds[0]
    assert rank(csr_matrix(C), eps) == rank(C, eps) >= 165  # a corner cell may hold no point
