"""Faces that follow the skeleton: activation, correction, refinement, refusal (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.surfnet import Data, Status, Trace, conform
from reshape.surfnet.corners import through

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


def _closed(n: int = 9) -> Patch:
    """A closed side: its first and last rows of poles are one."""
    a = np.linspace(0, 2 * np.pi, n)
    a[-1] = 0.0
    poles = np.stack([np.column_stack([5 * np.cos(a), 5 * np.sin(a), np.full(n, z)])
                      for z in (0.0, 4.0, 8.0, 12.0)], axis=1)  # fmt: skip
    ku = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    return Patch(poles, np.ones((n, 4)), ku, np.r_[[0.0] * 4, [1.0] * 4], 3, 3)


@pytest.mark.parametrize("make", [_sheet, _closed])
def test_a_face_passes_exactly_through_the_points_it_nearly_meets(make):
    """What misses a corner by 1e-6 mm meets it by a change nobody sees; a corner that was not met
    stays as it was."""
    patch = make()
    u = np.array([0.0, 0.3, 1.0, 0.3, 0.7])
    uv = np.column_stack([u, [0.0, 0.0, 0.0, 1.0, 1.0]])
    X = patch.evaluate(uv[:, 0], uv[:, 1])
    X += np.array([[1, 2, -3], [0, 4, 1], [1, 2, -3], [-2, 0, 2], [0, 0, 900]]) * 1e-6
    new = through(patch, patch, uv, X)
    miss = np.linalg.norm(new.evaluate(uv[:, 0], uv[:, 1]) - X, axis=1)
    assert miss[:4].max() < 1e-12
    assert miss[4] > 8e-4
    g = np.linspace(0, 1, 31)
    a, b = (x.ravel() for x in np.meshgrid(g, g))
    assert np.abs(new.evaluate(a, b) - patch.evaluate(a, b)).max() < 3e-5
    if make is _closed:
        assert np.array_equal(new.poles[0], new.poles[-1])


def test_a_point_a_face_has_twice_is_met_in_the_middle():
    """Two edges end at one corner at parameters that are 1e-9 apart: the face cannot tell them
    apart, and no pole runs away for it."""
    patch = _sheet()
    uv = np.array([[0.3, 0.0], [0.3 + 1e-9, 0.0]])
    X = patch.evaluate(uv[:, 0], uv[:, 1]) + np.array([[0, 0, 4e-6], [0, 0, 2e-6]])
    new = through(patch, patch, uv, X)
    miss = new.evaluate(uv[:, 0], uv[:, 1]) - X
    assert np.abs(miss[:, 2]) == pytest.approx([1e-6, 1e-6], rel=1e-3)
    assert np.abs(new.poles - patch.poles).max() < 2e-5


def test_a_face_leaves_its_corner_in_the_direction_of_its_edge():
    """A sheet turned by 1e-3 rad beside its corner passes through that and is 2e-6 mm off
    0.002 mm beside it, more than two faces at a tip lie apart there. A second point beside the
    corner turns it back; the point may lie elsewhere along the face, which is no matter."""
    flat = _sheet(bulge=0.0)
    P = flat.poles.copy()
    P[1, :, 2] = 1e-3 * P[1, :, 0]
    patch = flat.with_poles(P)
    corner, near = np.zeros((1, 2)), np.array([1e-4, 0.0])
    X = flat.evaluate([0.0], [0.0])
    want = flat.evaluate(near[:1], near[1:])[0]
    off = patch.evaluate(near[:1], near[1:])[0] - want
    assert off[2] > 1e-6
    alone = through(patch, patch, corner, X)
    assert np.array_equal(alone.poles, patch.poles)  # it was on the corner already
    new = through(patch, patch, corner, X, [(0, near, want + [3e-5, 0.0, 0.0])])
    S = new.evaluate(near[:1], near[1:])[0]
    assert abs(S[2] - want[2]) < 1.1e-3 * 3e-5  # (square to the turned sheet, not to the flat one)
    assert np.abs(S - want)[:2].max() < 2e-3 * 3e-5  # not drawn along
    assert np.linalg.norm(new.evaluate([0.0], [0.0]) - X) < 1e-15
    # a face that does not pass through the corner is not turned either
    assert through(patch, patch, corner, X + 1.0, [(0, near, want)]) is patch


def test_no_point_near_a_face_leaves_it_alone():
    patch = _sheet()
    uv = np.array([[0.5, 0.0]])
    assert through(patch, patch, uv, patch.evaluate(*uv.T) + 1.0) is patch
