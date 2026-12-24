"""Rounds of the bounded correction: what one leaves to the next, and when they end (report 39)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_array

import reshape.surfnet.bounded as bounded
import reshape.surfnet.correction as correction
from reshape.geometry.bspline import Patch, greville
from reshape.surfnet import Data, Status, Trace, conform
from reshape.surfnet.bounded import Metric, _Weighted, bounded_fit, lessen

BUDGET, TOL = 0.0125, 0.05


def _hats(n_points: int, n: int, seed: int) -> np.ndarray:
    """Rows of a net of ``n`` x ``n`` poles, four of them at a point."""
    t = np.random.default_rng(seed).uniform(0, 1, (n_points, 2))
    g = np.linspace(0, 1, n)
    hat = [np.maximum(0.0, 1.0 - np.abs(t[:, [i]] - g[None]) * (n - 1)) for i in (0, 1)]
    return np.einsum("pi,pj->pij", *hat).reshape(n_points, -1)


def _feasible(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, Metric]:
    """Points that one move of the poles puts within 0.9 of their distances, most of them on the
    border of theirs."""
    rng = np.random.default_rng(seed)
    C = _hats(400, 7, seed)
    eps = np.where(rng.random(400) < 0.2, 1e-4, 5e-3)
    off = rng.normal(size=(400, 3))
    off *= (0.9 * eps / np.linalg.norm(off, axis=1))[:, None]
    return C, C @ rng.normal(0, 0.05, (49, 3)) + off, eps, Metric(1e-2 * np.eye(49))


@pytest.mark.parametrize("rows", [np.asarray, csr_array])
def test_the_matrix_kept_from_round_to_round_is_the_one_summed_anew(rows):
    """Weights that grow over eight orders of magnitude, then one that falls: each solution is
    that of a solver that has not seen the weights before."""
    C, r, eps, metric = _feasible(1)
    rng = np.random.default_rng(2)
    kept, w = _Weighted(rows(C), r, metric), 1.0 / eps
    for i in range(12):
        if i:
            w = w * np.where(rng.random(400) < 0.1, rng.uniform(1.0, 30.0, 400), 1.0)
        if i == 11:
            w[:50] *= 1e-3
        x, miss = kept(w)
        fresh, missed = _Weighted(rows(C), r, metric)(w)
        assert np.abs(x - fresh).max() < 1e-9 * np.abs(fresh).max()
        assert np.abs(miss - missed).max() < 1e-12
        assert np.allclose(miss, C @ x - r, atol=1e-12)


def test_going_on_from_the_last_weights_is_one_long_run():
    ends = []
    for seed in range(6):
        C, r, eps, metric = _feasible(seed)
        long = bounded_fit(C, r, eps, metric, rounds=40)
        first = bounded_fit(C, r, eps, metric, rounds=3)
        then = bounded_fit(C, r, eps, metric, rounds=37, w=first.w)
        assert long.violation <= 1.0
        ends.append(first.violation > 1.0)
        if ends[-1]:
            assert first.rounds <= 3 < long.rounds == 3 + then.rounds
            assert np.abs(long.x - then.x).max() < 1e-9
    assert any(ends)


@pytest.mark.parametrize("seed", range(6))
def test_the_bound_of_the_cost_never_ends_what_can_be_done_for_it(seed):
    """``most`` is the cost of a correction that meets every distance: no round may find that all
    of them cost more."""
    C, r, eps, metric = _feasible(seed)
    fit = bounded_fit(C, r, eps, metric, rounds=40)
    cost = metric.cost(lessen(C, r, eps, metric, fit.x, fit.w, rounds=40))
    assert cost <= metric.cost(fit.x)
    again = bounded_fit(C, r, eps, metric, rounds=40, most=cost)
    assert again.violation <= 1.0
    assert not again.stuck


def test_the_bound_of_the_cost_ends_what_cannot_be_done(monkeypatch):
    """The same points are asked to be at two places at once: what a correction would cost grows
    without limit from round to round, and passes any price long before the iteration would see
    that it no longer gets better."""
    C, r, eps, metric = _feasible(3)
    price = metric.cost(bounded_fit(C, r, eps, metric, rounds=40).x)
    rounds: list[int] = []

    class Counted(_Weighted):
        def __call__(self, w):
            rounds[-1] += 1
            return super().__call__(w)

    monkeypatch.setattr(bounded, "_Weighted", Counted)
    both = np.vstack([C, C]), np.vstack([r, r + [0.0, 0.0, 0.03]]), np.r_[eps, eps]
    ends = []
    for most in (np.inf, 10.0 * price):
        rounds.append(0)
        ends.append(bounded_fit(*both, metric, rounds=40, most=most))
        assert ends[-1].stuck
        assert ends[-1].violation > 2.9  # half of 0.03 against 0.005
    assert rounds[1] < rounds[0]


def _sheet(n: int, length: float = 20.0) -> Patch:
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    x, y = np.meshgrid(length * greville(k, 3), length * greville(k, 3), indexing="ij")
    return Patch(np.stack([x, y, 0 * x], axis=-1), np.ones((n, n)), k, k, 3, 3)


def _side(face: Patch, off, n: int = 81, eps: float = BUDGET) -> Trace:
    t = np.linspace(0, 1, n)
    uv = np.c_[t, 0 * t]
    return Trace(0, uv, face.evaluate(*uv.T) + off, np.full(n, eps), np.arange(n) % 2 == 1)


def _nodes(n: int = 12) -> Data:
    g = np.linspace(0.05, 0.95, n)
    uv = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    return Data(uv, np.zeros((len(uv), 3)), TOL)


def _waves(n: int = 81, count: float = 9.0) -> np.ndarray:
    t = np.linspace(0, 1, n)
    return np.c_[0 * t, 0 * t, 0.05 * np.sin(2 * np.pi * count * t)]


def _counted(monkeypatch) -> list[int]:
    """The numbers of equations the bounded fit is asked for, call by call."""
    asked: list[int] = []

    def fit(C, *args):
        asked.append(C.shape[0])
        return bounded_fit(C, *args)

    monkeypatch.setattr(correction, "bounded_fit", fit)
    return asked


def test_a_net_that_cannot_follow_its_edge_is_not_asked_for_more(monkeypatch):
    """Nine waves on four poles. It was asked for the edge, for all points between, for the data
    and for everything again with the slack: eight fits, all of them hopeless."""
    asked = _counted(monkeypatch)
    sheet = _sheet(4)
    c = conform(sheet, sheet, [_side(sheet, _waves())], _nodes(), grow=False)
    assert c.status == Status.NOT_CONVERGED
    assert set(asked) == {41}
    assert len(asked) <= 2


def test_without_new_poles_a_correction_that_misses_is_not_used():
    sheet = _sheet(4)
    side = _side(sheet, _waves())
    c = conform(sheet, sheet, [side], _nodes(), grow=False)
    assert c.solved is sheet
    assert c.nominal is sheet
    refused = c.info["refused"]
    assert c.info["violation_after"] == c.info["violation_before"] == pytest.approx(4.0, rel=1e-3)
    assert refused["violation_after"] > 1.0
    assert refused["poles_after"] == c.info["poles_after"] == 16
    # one that meets everything is, on the same net
    t = np.linspace(0, 1, 81)
    lift = _side(sheet, np.c_[0 * t, 0 * t, 0.03 * t])
    c = conform(sheet, sheet, [lift], _nodes(), grow=False)
    assert c.status == Status.CORRECTED
    assert c.solved.n_poles == 16
    assert np.linalg.norm(c.solved.evaluate(*lift.uv.T) - lift.target, axis=1).max() <= BUDGET


def test_a_correction_that_fails_tells_which_points_hinder_it():
    """A side that rises by 0.03 mm in a straight line, which the net can do. Two of its points are
    asked for to 1e-5 mm: one is on that line, the other is to stay where it was. The points
    beside that one miss their budget by more than the two do, and of the two it is the second
    that has to be given up."""
    sheet = _sheet(4)
    t = np.linspace(0, 1, 81)
    side = _side(sheet, np.c_[0 * t, 0 * t, 0.03 * t])
    target, budget = side.target.copy(), side.budget.copy()
    target[60] = sheet.evaluate(*side.uv[60:61].T)[0]
    budget[[20, 60]] = 1e-5
    c = conform(sheet, sheet, [replace(side, target=target, budget=budget)], _nodes(), grow=False)
    assert c.status == Status.NOT_CONVERGED
    assert c.pull.shape == (81,)
    assert c.pull[60] > 10.0 * c.pull[20]
    good = conform(sheet, sheet, [side], _nodes(), grow=False)
    assert good.status == Status.CORRECTED
    assert good.pull is None


def test_points_between_are_asked_for_as_soon_as_a_net_is_near(monkeypatch):
    """The points of the equations and those between them, which are only measured: all are met in
    the end, and no fit goes on with weights that others have grown."""
    asked = _counted(monkeypatch)
    sheet = _sheet(5)
    off = _waves(count=2.0)
    c = conform(sheet, sheet, [_side(sheet, off, eps=2e-3)], _nodes())
    assert c.status == Status.CORRECTED
    side = _side(sheet, off)
    assert np.linalg.norm(c.solved.evaluate(*side.uv.T) - side.target, axis=1).max() <= 2e-3
    assert min(asked) == 41


def test_the_shape_to_compare_with_is_asked_for_only_where_a_face_is_turned():
    calls = []
    sheet = _sheet(4)
    t = np.linspace(0, 1, 81)
    lift = np.c_[0 * t, 0 * t, 0.03 * t]

    def turned(deg: float) -> Patch:
        a = np.radians(deg)
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        return sheet.with_poles(sheet.poles @ R.T)

    for deg, called in ((0.0, 0), (20.0, 0), (75.0, 1), (170.0, 1)):
        calls.clear()
        now = turned(deg)

        def expected(like=now) -> Patch:
            calls.append(like)
            return like

        c = conform(sheet, now, [_side(now, lift)], _nodes(), expected)
        assert c.status == Status.CORRECTED, deg
        assert len(calls) == called, deg


@pytest.mark.parametrize("limit", ["SPARSE_POLES", "SPARSE_SIZE"])
def test_equations_of_many_points_are_kept_sparse_without_another_result(monkeypatch, limit):
    sheet = _sheet(6)
    args = sheet, sheet, [_side(sheet, _waves(count=3.0))], _nodes()
    dense = conform(*args)
    monkeypatch.setattr(correction, limit, 1)
    sparse = conform(*args)
    assert dense.status == sparse.status == Status.CORRECTED
    assert dense.solved.poles.shape == sparse.solved.poles.shape
    assert np.abs(dense.solved.poles - sparse.solved.poles).max() < 1e-8
