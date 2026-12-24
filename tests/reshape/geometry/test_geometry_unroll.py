"""A B-spline beyond its knots, as a CAD kernel evaluates it (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import Patch, basis_ders, clamp_and_elevate
from reshape.geometry.unroll import OVERSHOOT, covering, patch_covering, patch_window

RNG = np.random.default_rng(5)


def _values(pw: np.ndarray, knots: np.ndarray, p: int, t: np.ndarray) -> np.ndarray:
    span, ders = basis_ders(t, knots, p, 0)
    return sum(ders[0, a][:, None] * pw[span - p + a] for a in range(p + 1))


def _ring(n: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """One period (0 to n) of a uniform B-spline whose seam is as smooth as its other knots: the
    first ``p`` poles come again at the end, the knots of the neighbouring periods stay."""
    P = RNG.normal(size=(n, 3))
    return np.vstack([P, P[:p]]), np.arange(-p, n + p + 1, dtype=float)


def test_a_smooth_ring_is_followed_round_more_than_one_turn():
    P, k = _ring(9, 3)
    got, K = covering(P, k, 3, -4.5, 20.25, 9.0)
    assert K[3] <= -4.5
    assert K[-4] >= 20.25
    assert (np.diff(K) >= 0).all()
    t = np.linspace(-4.5, 20.25, 400)
    want = _values(P, k, 3, np.mod(t, 9.0))
    assert np.abs(_values(got, K, 3, t) - want).max() < 1e-12


def test_an_open_one_goes_on_with_its_end_polynomials():
    k = np.r_[[0.0] * 4, 0.3, 0.6, [1.0] * 4]
    P = RNG.normal(size=(6, 3))
    got, K = covering(P, k, 3, -0.01, 1.015)
    for a, b, inside in (
        (-0.01, 0.3, (0.0, 0.3)),
        (0.6, 1.015, (0.6, 1.0)),
        (0.3, 0.6, (0.3, 0.6)),
    ):
        s = np.linspace(*inside, 9)[1:-1]
        t = np.linspace(a, b, 30)
        for c in range(3):  # the cubic through four of its points is the polynomial
            poly = np.polyfit(s, _values(P, k, 3, s)[:, c], 3)
            assert np.abs(_values(got, K, 3, t)[:, c] - np.polyval(poly, t)).max() < 1e-10
    assert covering(P, k, 3, 0.0, 1.0 + 1.01 * OVERSHOOT) is None


def test_what_holds_the_range_already_stays_as_it_is():
    P, k = _ring(9, 3)
    got = covering(P, k, 3, 0.0, 9.0, 9.0)
    assert got[0] is P
    assert got[1] is k


@pytest.mark.parametrize("rational", [False, True])
def test_a_patch_is_followed_both_ways(rational):
    ku = np.r_[[0.0] * 3, 0.5, [1.0] * 3]
    P, kv = _ring(6, 2)
    poles = np.stack([P + RNG.normal(size=3) for _ in range(4)])
    w = np.ones((4, 8))
    if rational:
        w[:, :6] = RNG.uniform(0.7, 1.3, (4, 6))
        w[:, 6:] = w[:, :2]
    patch = Patch(poles, w, ku, kv, 2, 2)
    on = patch_covering(patch, np.array([-0.01, 4.0]), np.array([1.0, 9.5]), (None, 6.0))
    u, v = np.meshgrid(np.linspace(0, 1, 11), np.linspace(4.0, 9.5, 23))
    u, v = u.ravel(), v.ravel()
    want = clamp_and_elevate(patch).evaluate(u, np.mod(v, 6.0))
    assert np.abs(on.evaluate(u, v) - want).max() < 1e-12
    assert (np.ptp(on.weights) > 0) == rational  # equal weights stay equal
    far = np.array([-1.01 * OVERSHOOT, 4.0])
    assert patch_covering(patch, far, np.array([1.0, 9.5]), (None, 6.0)) is None


@pytest.mark.parametrize("past", [0.02, 0.06])
def test_weights_that_go_through_zero_beyond_the_knots_are_not_continued(past):
    """The weights fall to 0.5 at the last knot, steeply: ``Patch`` raised, and with it the proof
    of an edge whose trimming curve passes that knot."""
    k = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, 9), [1.0] * 3]
    x, y = np.meshgrid(np.linspace(0, 40, 11), np.linspace(0, 20, 2), indexing="ij")
    w = np.ones((11, 2))
    w[-1] = 0.5
    patch = Patch(np.stack([x, y, 0 * x], -1), w, k, np.array([0.0, 0.0, 1.0, 1.0]), 3, 1)
    lo, hi = np.array([0.5, 0.0]), np.array([1.0 + past, 1.0])
    on, cut = (f(patch, lo, hi, (None, None)) for f in (patch_covering, patch_window))
    if past < 0.05:
        assert on.weights.min() > 0.0
        u, v = np.linspace(0.5, 1.0, 9), np.full(9, 0.3)
        assert np.abs(on.evaluate(u, v) - patch.evaluate(u, v)).max() < 1e-11
        assert np.abs(cut.evaluate(u, v) - patch.evaluate(u, v)).max() < 1e-11
    else:
        assert on is None
        assert cut is None
