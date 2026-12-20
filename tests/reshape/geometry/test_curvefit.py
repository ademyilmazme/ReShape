"""Constrained least-squares B-spline curves (``geometry.curvefit``, report 33 item 19)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.curvefit import (
    CORRECTIONS,
    SMOOTH,
    _evaluate,
    _fit_knots,
    averaged_knots,
    chord_params,
    energy_gram,
    fit_curve,
)


def _helix(n: int = 400) -> np.ndarray:
    s = np.linspace(0.0, 4.0 * np.pi, n)
    return np.c_[7000.0 + 10.0 * np.cos(s), 10.0 * np.sin(s), 400.0 + 3.0 * s]


def _polyline(n_edges: int = 32, per_edge: int = 24) -> np.ndarray:
    """Half of a 64-gon of radius 10 sampled like an edge chain (24 points per edge)."""
    k = np.arange(n_edges + 1)
    V = np.c_[10 * np.cos(np.pi * k / n_edges), 10 * np.sin(np.pi * k / n_edges), 0 * k]
    w = np.linspace(0.0, 1.0, per_edge)[1:, None]
    return np.concatenate([V[:1], *(a + w * (b - a) for a, b in zip(V[:-1], V[1:], strict=True))])


def test_the_ends_are_held_exactly_and_every_point_is_within_the_target():
    Q = _helix()
    fit = fit_curve(Q, 0.05)
    assert fit is not None
    ends = fit.evaluate(np.array([fit.knots[0], fit.knots[-1]]))
    assert np.abs(ends - Q[[0, -1]]).max() < 1e-9  # held, far from the origin
    assert fit.max_dev <= 0.05
    assert len(fit.poles) < 40


def test_a_tight_target_is_reached_by_refining_the_knots():
    fit = fit_curve(_helix(), 5e-4)
    assert fit.max_dev <= 5e-4
    assert len(fit.poles) <= 80


def test_a_faceted_chain_is_fitted_within_the_target_with_few_poles():
    P = _polyline()
    fit = fit_curve(P, 0.05)
    assert fit.max_dev <= 0.05
    assert len(fit.poles) <= 12
    # the orthogonal distances the fit reports are those of the points
    t = np.linspace(fit.knots[0], fit.knots[-1], 20001)
    C = fit.evaluate(t)
    d = np.min(np.linalg.norm(P[:, None, :] - C[None, ::10, :], axis=2), axis=1)
    assert d.max() == pytest.approx(fit.max_dev, abs=2e-3)


def test_held_points_and_kinks():
    s = np.linspace(0.0, 1.0, 100)
    corner = np.r_[np.c_[s, 0.2 * s**2, 0 * s], np.c_[1 + 0 * s[1:], s[1:], 0 * s[1:]]]
    fit = fit_curve(corner, 0.05, kinks=[99])
    assert np.linalg.norm(fit.evaluate(fit.params[99])[0] - corner[99]) < 1e-9
    # C0 at the kink: the tangent turns there (a smooth curve would round the corner off)
    t = fit.params[99]
    _, d1a = _evaluate(fit.poles, fit.knots, 3, np.array([t - 1e-9]), 1)
    _, d1b = _evaluate(fit.poles, fit.knots, 3, np.array([t + 1e-9]), 1)
    cos = float(d1a[0] @ d1b[0] / np.linalg.norm(d1a[0]) / np.linalg.norm(d1b[0]))
    assert cos < 0.5
    held = fit_curve(_helix(), 0.05, held=[123, 250])
    Q = _helix()
    for k in (123, 250):
        assert np.linalg.norm(held.evaluate(held.params[k])[0] - Q[k]) < 1e-9


def test_parameter_correction_lowers_the_distance():
    s = np.linspace(-1.0, 1.0, 200)
    Q = np.c_[10 * s, 5 * s**3 - 3 * s, np.sin(3 * s)]
    X = Q - Q.mean(axis=0)
    t = chord_params(X)
    k = averaged_knots(t, 6, 3)
    held = np.array([0, len(Q) - 1])
    no = _fit_knots(X, t, k, 3, held, SMOOTH, None, 0)
    yes = _fit_knots(X, t, k, 3, held, SMOOTH, None, CORRECTIONS)
    assert yes[3] < 0.8 * no[3]  # largest orthogonal distance, same knots


def test_the_energy_gram_is_the_integral_of_the_squared_second_derivative():
    t = np.linspace(0.0, 10.0, 50)
    k = averaged_knots(t, 12, 3)
    P = np.random.default_rng(0).normal(size=(12, 3))
    s = np.linspace(0.0, 10.0, 200001)
    d2 = _evaluate(P, k, 3, s, 2)[2]
    quad = np.trapezoid((d2**2).sum(axis=1), s)
    assert np.trace(P.T @ energy_gram(k, 3) @ P) == pytest.approx(quad, rel=1e-6)
