"""Bounded correction of a pole net and its lower bound (report 39)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_array, identity

from reshape.surfnet.bounded import Metric, _Band, bounded_fit, rank, reach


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
        best = bounded_fit(C, r, eps, Metric(1e-9 * np.eye(n + 1)), rounds=200)
        assert 1.0 < bound <= best.violation * (1 + 1e-9)


def test_a_large_net_is_not_told_that_it_cannot_do_what_a_weak_direction_does():
    """Beside a distance of 1e-7 the ridge of the factors hides that the second pole, moved by 20,
    reaches its point."""
    C, eps = np.diag([1.0, 0.1]), np.array([1e-7, 1.0])
    r = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert reach(C, r, eps) < 1e-6
    assert reach(csr_array(C), r, eps) < 1e-6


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


def test_equations_kept_as_a_sparse_array_give_the_same_bound_and_rank():
    """The rows of a net come as a ``csr_array``; most of its poles touch no point of an edge."""
    rng = np.random.default_rng(5)
    C = np.zeros((40, 300))
    for i in range(40):
        C[i, 7 * i : 7 * i + 9] = rng.random(9)
    C[30:] = C[20:30]  # the same points once more, asked to go elsewhere
    r = 0.02 * rng.standard_normal((40, 3))
    eps = np.full(40, 0.01)
    S = csr_array(C)
    assert reach(S, r, eps) == pytest.approx(reach(C, r, eps), rel=1e-3)
    assert reach(S, r, eps) > 1.0
    assert rank(S, eps) == rank(C, eps) == 30


def test_a_wide_net_is_solved_in_its_band():
    """Poles along both directions of a net, numbered at random: the order found keeps the
    factor to a few rows of it, and the solution is that of the dense system."""
    nu, nv = 60, 9
    grid = np.random.default_rng(6).permutation(nu * nv).reshape(nu, nv)
    rows, cols = [], []
    for k, (i, j) in enumerate((i, j) for i in range(nu - 3) for j in range(nv - 3)):
        cols += grid[i : i + 4, j : j + 4].ravel().tolist()
        rows += [k] * 16
    data = np.random.default_rng(7).random(len(rows))
    C = csr_array((data, (rows, cols)), shape=(max(rows) + 1, nu * nv))
    gram = csr_array(C.T @ C + 0.1 * identity(nu * nv))
    band = _Band(gram)
    at = band.place[gram.tocoo().row] - band.place[gram.tocoo().col]
    assert np.abs(at).max() < 6 * nv
    b = np.random.default_rng(8).standard_normal((nu * nv, 3))
    x = band.factor(band.lower(gram))(b)
    assert np.allclose(x, np.linalg.solve(gram.toarray(), b), rtol=1e-9)
    assert np.allclose(Metric(gram).solve(b), Metric(gram.toarray()).solve(b), rtol=1e-9)
