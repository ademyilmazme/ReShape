"""Faces that follow the skeleton: activation, correction, refinement, refusal (report 39)."""

from __future__ import annotations

import numpy as np

from reshape.geometry.bspline import Patch
from reshape.surfnet import Data, Status, Trace, conform

T = np.linspace(0, 1, 81)


def _sheet(n=4, bulge=1.0) -> Patch:
    x = np.linspace(0, 20, n)
    P = np.stack([*np.meshgrid(x, x, indexing="ij"), np.zeros((n, n))], axis=-1)
    P[..., 2] = bulge * np.sin(P[..., 0] / 8) * np.cos(P[..., 1] / 8)
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    return Patch(P, np.ones((n, n)), k, k, 3, 3)


def _side(patch: Patch, off, eps=0.0125) -> Trace:
    """The side v = 0 of the patch, to be displaced by ``off(t)``."""
    uv = np.c_[T, np.zeros(len(T))]
    return Trace(0, uv, patch.evaluate(T, 0 * T) + off(T), np.full(len(T), eps),
                 np.arange(len(T)) % 2 == 1)  # fmt: skip


def _data(tol=0.05) -> Data:
    g = np.linspace(0.05, 0.95, 12)
    uv = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    return Data(uv, np.zeros((len(uv), 3)), tol)


def _bend(size, waves=1.0):
    return lambda t: np.c_[0 * t, 0 * t, size * np.sin(np.pi * waves * t)]


def test_a_face_within_its_budgets_is_returned_unchanged():
    p = _sheet()
    c = conform(p, p, [_side(p, _bend(0.005))], _data())
    assert c.status == Status.WITHIN
    assert c.solved is p


def test_a_correction_meets_the_budget_and_leaves_the_data_within_tolerance():
    p = _sheet()
    tr = _side(p, _bend(0.04))
    c = conform(p, p, [tr], _data())
    assert c.status == Status.CORRECTED
    S = c.solved.evaluate(tr.uv[:, 0], tr.uv[:, 1])
    assert np.linalg.norm(S - tr.target, axis=1).max() <= 0.0125 * (1 + 1e-9)
    d = _data()
    moved = c.solved.evaluate(d.uv[:, 0], d.uv[:, 1]) - p.evaluate(d.uv[:, 0], d.uv[:, 1])
    assert np.linalg.norm(moved, axis=1).max() <= 0.05 * 1.001


def test_poles_are_added_only_where_the_net_cannot_follow():
    """A wave of the edge that a net of four poles cannot follow: the bound says so before poles
    are added, and only the direction along the edge is refined."""
    p = _sheet()
    c = conform(p, p, [_side(p, _bend(0.05, 5.0), eps=0.003)], _data(0.2))
    assert c.info["lower_bound_before"] > 1.0
    assert c.status == Status.CORRECTED
    assert c.info["violation_after"] <= 1.0
    assert c.solved.nu > p.nu
    assert c.solved.nv <= p.nv + 2
    assert c.nominal.poles.shape == c.solved.poles.shape
    u, v = np.random.default_rng(0).uniform(size=(2, 200))
    assert np.abs(c.nominal.evaluate(u, v) - p.evaluate(u, v)).max() < 1e-10


def test_edges_that_contradict_the_data_are_refused_and_named():
    p = _sheet()
    g = np.linspace(0, 1, 40)
    data = Data(np.c_[g, np.zeros(40)], np.zeros((40, 3)), 0.01)  # nodes on the edge itself
    c = conform(p, p, [_side(p, lambda t: np.c_[0 * t, 0 * t, 0 * t + 0.3])], data)
    assert c.status == Status.CONFLICT
    assert c.solved is p


def test_a_correction_that_folds_the_face_is_refused():
    """A strip 0.05 mm wide whose one side has to move 0.2 mm across the other."""
    p = _sheet(bulge=0.0)
    P = p.poles.copy()
    P[..., 1] *= 0.05 / 20
    strip = p.with_poles(P)
    far = Trace(1, np.c_[T, np.ones(len(T))], strip.evaluate(T, 0 * T + 1),
                np.full(len(T), 0.002), np.arange(len(T)) % 2 == 1)  # fmt: skip
    near = _side(strip, lambda t: np.c_[0 * t, 0.2 * np.sin(np.pi * t), 0 * t], eps=0.002)
    c = conform(strip, strip, [near, far], Data(np.zeros((0, 2)), np.zeros((0, 3)), 0.05))
    assert c.status == Status.FOLD
    assert c.solved is strip
