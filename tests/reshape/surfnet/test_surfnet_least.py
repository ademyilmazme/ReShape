"""The least change that keeps every point within its distance (report 39)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix

from reshape.geometry.bspline import Patch
from reshape.surfnet import Data, Status, Trace, conform
from reshape.surfnet.bounded import INSIDE, Metric, bounded_fit, lessen

EPS = 0.0125


def cost(gram, x):
    return float(np.sum(x * (gram @ x)))


def lower_bound(C, r, eps, gram, w, rounds=400):
    """Of the least cost, by weak duality: the best of many weights."""
    best = 0.0
    for _ in range(rounds):
        H = gram + C.T @ (w[:, None] ** 2 * C)
        x = np.linalg.solve(H, C.T @ (w[:, None] ** 2 * r))
        v = np.linalg.norm(C @ x - r, axis=1) / eps
        best = max(best, cost(gram, x) + float(np.sum((w * eps) ** 2 * (v**2 - 1.0))))
        w = w * np.clip(v, 1e-3, 30.0)
    return best


def strip(poles: int, bump: float):
    """A row of points along an edge, a bump away from the face near one place."""
    t = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, poles - 2), [1.0] * 3]
    s = np.linspace(0.0, 1.0, 257)
    C = BSpline.design_matrix(s, t, 3).toarray()
    r = np.zeros((len(s), 3))
    r[:, 2] = bump * np.exp(-(((s - 0.4) / 0.1) ** 2))
    D = np.diff(np.eye(C.shape[1]), 2, axis=0)
    gram = (C.T @ C + D.T @ D + 1e-4 * np.eye(C.shape[1])) / 0.02**2
    return C, r, np.full(len(s), EPS), gram


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(("poles", "bump"), [(12, 0.013), (12, 0.02), (40, 0.02), (40, 0.1)])
def test_less_is_enough(poles, bump, sparse):
    C, r, eps, gram = strip(poles, bump)
    metric, A = Metric(gram), csr_matrix(C) if sparse else C
    fit = bounded_fit(A, r, eps, metric, 40)
    assert fit.violation <= INSIDE
    x = lessen(A, r, eps, metric, fit.x, fit.w)
    assert np.linalg.norm(C @ x - r, axis=1).max() <= EPS
    low = lower_bound(C, r, eps, gram, fit.w)
    assert low <= cost(gram, x) <= min(cost(gram, fit.x), 2.0 * low)


def test_a_point_that_is_nearly_inside_moves_only_as_far_as_it_must():
    """One point, one unknown: the answer is known."""
    C, r, eps = np.eye(1), np.array([[0.0, 0.0, 0.013]]), np.array([EPS])
    metric = Metric(np.eye(1))
    fit = bounded_fit(C, r, eps, metric)
    assert np.linalg.norm(fit.x) > 5e-3
    x = lessen(C, r, eps, metric, fit.x, fit.w)
    assert np.linalg.norm(x) == pytest.approx(0.0005, rel=1e-3)


def sheet(nu: int, nv: int) -> Patch:
    def knots(n):
        return np.r_[[0.0] * 3, np.linspace(0.0, 1.0, n - 2), [1.0] * 3]

    def greville(t, n):
        return np.array([t[i + 1 : i + 4].mean() for i in range(n)])

    ku, kv = knots(nu), knots(nv)
    x, y = 60.0 * greville(ku, nu), 20.0 * greville(kv, nv)
    P = np.stack(np.broadcast_arrays(x[:, None], y[None], 0.0), axis=-1)
    return Patch(np.array(P), np.ones((nu, nv)), ku, kv, 3, 3)


def test_a_coarse_net_gets_knots_instead_of_a_large_move():
    """Points within 3 mm of an edge on either side of the face in turn: five poles along 20 mm
    can follow them, by moving everywhere."""
    patch = sheet(8, 5)
    s = np.linspace(0.0, 1.0, 241)
    X = np.stack([60.0 * s, np.zeros_like(s), np.zeros_like(s)], axis=1)
    X[:, 2] = 0.017 * np.sin(2.0 * np.pi * (X[:, 0] - 6.0) / 6.0) * np.exp(
        -(((X[:, 0] - 6.0) / 3.0) ** 2))  # fmt: skip
    trace = Trace(0, np.stack([s, np.zeros_like(s)], axis=1), X, np.full(len(s), EPS),
                  np.arange(len(s)) % 2 == 1)  # fmt: skip
    g = np.stack(np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 4)), axis=-1).reshape(-1, 2)
    data = Data(g, np.zeros((len(g), 3)), 0.05)
    first = conform(patch, patch, [trace], data)
    least = conform(patch, patch, [trace], data, least=True)
    assert first.status is Status.CORRECTED
    assert least.status is Status.CORRECTED
    assert least.info["gap_after_mm"] <= EPS

    def moved(done):
        u, v = np.meshgrid(np.linspace(0, 1, 61), np.linspace(0, 1, 21))
        uv = u.ravel(), v.ravel()
        return float(np.linalg.norm(done.solved.evaluate(*uv) - patch.evaluate(*uv), axis=1).max())

    assert moved(least) <= 0.017
    assert moved(least) < moved(first)
