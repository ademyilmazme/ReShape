"""What a correction may claim, how far it may go, and what a refused one reports (report 39)."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

from reshape.geometry.bspline import Patch, greville
from reshape.surfnet import Data, Status, Trace, conform, correction
from reshape.surfnet.bounded import Metric, bounded_fit
from reshape.surfnet.correction import POLES_FLOOR
from reshape.surfnet.diagnose import fitting_stages
from reshape.surfnet.refinement import DENSE_SPAN_MM, densest

BUDGET, TOL = 0.0125, 0.05  # of an edge and of a node (mm)
T = np.linspace(0, 1, 81)
NO_DATA = Data(np.zeros((0, 2)), np.zeros((0, 3)), TOL)


def _sheet(n: int, length: float = 20.0, width: float = 20.0, wave: float = 0.0) -> Patch:
    """A cubic sheet with ``n x n`` poles, flat or with a wave of that height."""
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    x, y = np.meshgrid(length * greville(k, 3), width * greville(k, 3), indexing="ij")
    P = np.stack([x, y, wave * np.sin(x / 8) * np.cos(y / 8)], axis=-1)
    return Patch(P, np.ones((n, n)), k, k, 3, 3)


def _side(face: Patch, v: float, off, eps: float = BUDGET) -> Trace:
    """The side ``v`` of a face, to be moved by ``off`` (mm)."""
    uv = np.c_[T, 0 * T + v]
    return Trace(int(v), uv, face.evaluate(*uv.T) + off, np.full(81, eps), np.arange(81) % 2 == 1)


def _nodes_on_side(n: int, height: float, tol: float = TOL) -> Data:
    """Nodes along the side ``v = 0``, ``height`` mm above the prediction."""
    return Data(np.c_[np.linspace(0, 1, n), np.zeros(n)], np.tile([0.0, 0.0, height], (n, 1)), tol)


def test_nodes_that_contradict_an_edge_are_no_limit_of_the_net():
    """Nodes on the edge itself fit to 0.05 mm, the shared edge lies 0.1 mm off. The 36 given poles
    meet the edge alone, so 'net_limit' (no poles of the allowed net do) was false, and the search
    for better poles went on to 270 of them. No knot removes a contradiction."""
    sheet = _sheet(6, wave=1.0)
    edge = _side(sheet, 0.0, [0.0, 0.0, 0.1])
    alone = conform(sheet, sheet, [edge], NO_DATA)
    assert alone.status == Status.CORRECTED
    assert alone.solved.n_poles == 36
    c = conform(sheet, sheet, [edge], _nodes_on_side(40, 0.0))
    assert c.status == Status.CONFLICT
    assert c.solved.n_poles < 100


def test_a_node_that_contradicts_an_edge_is_named_also_where_the_net_is_too_coarse():
    """The spike of the edge is too narrow for the net, and a node at the same place is to stay.
    The search ends early for the node, and the net was blamed: 'net_limit'."""
    small, spike = _sheet(4, 0.4, 0.4), np.zeros((81, 3))
    spike[40, 2] = 0.06
    node = Data(np.array([[0.5, 0.0]]), np.zeros((1, 3)), 0.025)
    c = conform(small, small, [_side(small, 0.0, spike)], node)
    assert c.info["lower_bound_before"] > 1.0
    assert c.info.get("refused", c.info)["data_violation_after"] < 1.0
    assert c.status == Status.CONFLICT


def _dip() -> tuple[Patch, list[Trace]]:
    """A sheet of 16 poles, and a side with a dip of 0.02 mm it cannot follow."""
    sheet = _sheet(4)
    dip = np.c_[0 * T, 0 * T, -0.02 * np.exp(-(((T - 0.5) / 0.1) ** 2))]
    return sheet, [_side(sheet, 0.0, dip, 0.002), _side(sheet, 1.0, 0.0, 0.002)]


def test_a_large_net_is_tried_before_a_face_is_given_up(monkeypatch):
    """Where the search in small steps ends without a net that will do, one of the size allowed for
    the face still can."""
    monkeypatch.setattr(correction, "MAX_STEPS", 0)
    sheet, edges = _dip()
    assert conform(sheet, sheet, edges, NO_DATA).solved.n_poles == 16  # only on demand
    c = conform(sheet, sheet, edges, NO_DATA, dense=True)
    assert c.status == Status.CORRECTED
    assert c.info["violation_after"] <= 1.0
    assert c.solved.n_poles <= POLES_FLOOR


@pytest.mark.parametrize("last", ["large", "small"])
def test_only_a_limit_of_the_largest_net_is_called_one(monkeypatch, last):
    """None of the large nets is taken when the face may not be tilted for it. That they could meet
    the edges is known, and 'net_limit' was the bound of the small net. One net that could is
    enough, whichever was tried last."""
    sheet, edges = _dip()
    nets = {"large": lambda *a: densest(*a), "small": lambda *a: [*densest(*a), (sheet, sheet)]}
    monkeypatch.setattr(correction, "MAX_STEPS", 0)
    monkeypatch.setattr(correction, "TILT_DEG", 0.0, raising=False)
    monkeypatch.setattr(correction, "densest", nets[last], raising=False)
    c = conform(sheet, sheet, edges, NO_DATA, dense=True)
    assert c.info["lower_bound_before"] > 1.0
    assert c.status == Status.NOT_CONVERGED


def test_a_small_net_says_nothing_about_a_larger_one_that_was_tried():
    """The edge of a hole of 0.4 mm has to slide along itself in five waves of 0.05 mm. The search
    ends at 49 poles that could follow it but do not yet, and goes back to the 16 it began with:
    their bound was reported as a limit of every net."""
    sheet, a = _sheet(4, 2.0, 2.0), np.linspace(0, 2 * np.pi, 81)
    uv = 0.5 + 0.1 * np.c_[np.cos(a), np.sin(a)]
    slide = 0.05 * np.sin(5 * a)[:, None] * np.c_[-np.sin(a), np.cos(a), 0 * a]
    edge = Trace(0, uv, sheet.evaluate(*uv.T) + slide, np.full(81, BUDGET), np.arange(81) % 2 == 1)
    c = conform(sheet, sheet, [edge], NO_DATA)
    tried = c.info.get("refused", c.info)
    assert tried["poles_after"] == 16
    assert c.info["lower_bound_before"] > 1.0
    assert tried["lower_bound"] < 1.0
    assert c.status == Status.NOT_CONVERGED


def test_large_nets_keep_the_surface_and_have_their_knots_where_the_edges_ask():
    """More poles along the longer side, closer at the corners, no strip below its least width."""
    face = _sheet(4, 40.0, 10.0, 1.0)
    t = np.linspace(0.0, 1.0, 101) ** 2
    uv = np.vstack([np.c_[t, 0 * t], np.c_[1 + 0 * t, t], np.c_[t, 1 + 0 * t], np.c_[0 * t, t]])
    nets = list(densest(face, face, uv, 400))
    assert len(nets) == 2
    at = np.random.default_rng(0).uniform(size=(50, 2)).T
    for old, new in nets:
        assert new.nu > 2 * new.nv
        assert 300 < new.n_poles <= 400
        assert np.allclose(new.evaluate(*at), face.evaluate(*at), atol=1e-12)
        assert np.array_equal(old.poles.shape, new.poles.shape)
        spans = np.diff(np.unique(new.uknots))
        assert spans[0] < 0.2 * spans[-1]
        assert spans.min() * 40.0 >= 0.9 * DENSE_SPAN_MM


def _refused(why: str) -> tuple[Patch, list[Trace], Data]:
    """A face whose correction is refused for this reason."""
    if why == "fold":  # one side of a strip of 0.05 mm has to pass the other by up to 0.15 mm
        strip = _sheet(4, width=0.05)
        bend = np.c_[0 * T, 0.2 * np.sin(np.pi * T), 0 * T]
        return strip, [_side(strip, 0.0, bend, 0.002), _side(strip, 1.0, 0.0, 0.002)], NO_DATA
    if why == "data_conflict":
        sheet = _sheet(6)
        return sheet, [_side(sheet, 0.0, [0.0, 0.0, 0.3])], _nodes_on_side(40, 0.0, 0.01)
    small = _sheet(4, 0.4, 0.4)  # no span of it may be split
    spike = np.zeros((81, 3))
    spike[40, 2] = 0.03
    return small, [_side(small, 0.0, spike)], NO_DATA


@pytest.mark.parametrize("why", ["fold", "data_conflict", "net_limit"])
def test_a_refused_correction_reports_the_face_that_is_delivered(why):
    """The prediction stays, and the numbers beside it were those of the trial thrown away: 0.0019
    mm reported for a face 0.2000 mm off its edge (fold), 0.180 for 0.300, 0.0154 for 0.0300."""
    face, traces, data = _refused(why)
    c = conform(face, face, traces, data)
    assert c.solved is face
    gaps = [np.linalg.norm(c.solved.evaluate(*t.uv.T) - t.target, axis=1) for t in traces]
    delivered = max(g.max() for g in gaps)
    assert c.info["gap_after_mm"] == pytest.approx(delivered)
    assert c.info["violation_after"] == pytest.approx(
        max((g / t.budget).max() for g, t in zip(gaps, traces, strict=True))
    )
    assert c.info["poles_after"] == face.n_poles
    assert c.info["refused"]["gap_after_mm"] < 0.7 * delivered
    correction = fitting_stages({"faces": {1: {"status": str(c.status), **c.info}}})[-1]
    assert f"E{c.info['worst_edge']})" in correction.open()[0].detail
    assert correction.measured["face_gap_mm"] == pytest.approx(delivered)
    assert correction.open()[0].measured_mm == pytest.approx(delivered)
    assert c.status == why


@pytest.mark.parametrize(("off", "edge", "limit"), [(0.07, -0.045, 0.08), (0.09, -0.05, 0.1)])
def test_a_node_beyond_the_tolerance_is_not_pushed_farther_off(off, edge, limit):
    """The slack of 1.5 is meant for the tolerance (0.05 mm, half the target). It multiplied the
    misfit a node starts with: nodes 0.07 and 0.09 mm off ended 0.0985 and 0.1239 mm off, the
    second beyond the target of 0.10 mm they had met."""
    sheet = _sheet(6, wave=1.0)
    data = _nodes_on_side(40, off)
    c = conform(sheet, sheet, [_side(sheet, 0.0, [0.0, 0.0, edge])], data)
    nodes = sheet.evaluate(*data.uv.T) + data.residual
    assert np.linalg.norm(c.solved.evaluate(*data.uv.T) - nodes, axis=1).max() < limit
    assert c.status == Status.CONFLICT


def _reachable(seed: int) -> tuple[Patch, list[Trace], Data]:
    """Four edges inside a sheet of 4 x 4 poles, and nodes, that one move of these poles meets with
    a tenth of every budget to spare."""
    rng = np.random.default_rng(seed)
    sheet = _sheet(4, wave=1.0)
    moved = sheet.with_poles(sheet.poles + rng.normal(0, 0.05, (4, 4, 3)))
    corner = np.array([(0.08, 0.08), (0.92, 0.08), (0.92, 0.92), (0.08, 0.92), (0.08, 0.08)])
    t = np.linspace(0, 1, 41)[:, None]
    traces = []
    for e in range(4):
        uv = (1 - t) * corner[e] + t * corner[e + 1]
        off = rng.normal(size=(41, 3))
        off *= 0.9 * BUDGET * rng.uniform(0, 1, (41, 1)) / np.linalg.norm(off, axis=1)[:, None]
        traces.append(Trace(e, uv, moved.evaluate(*uv.T) + off, np.full(41, BUDGET),
                            np.arange(41) % 2 == 1))  # fmt: skip
    uv = np.array([(0.4, 0.4), (0.6, 0.5), (0.5, 0.6)])
    return sheet, traces, Data(uv, moved.evaluate(*uv.T) - sheet.evaluate(*uv.T), TOL)


@pytest.mark.parametrize("seed", [16, 19, 20, 23])
def test_a_net_that_suffices_gets_no_more_poles(seed):
    """One round without progress ended the iteration, and the net was refined instead: from 16 to
    40, 50, 105 and 45 poles."""
    sheet, traces, data = _reachable(seed)
    c = conform(sheet, sheet, traces, data)
    assert c.status == Status.CORRECTED
    assert c.solved.n_poles == 16


def _feasible(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, Metric]:
    """A curve of ten poles, 80 points within 0.9 distances of what they reach, a stiff metric."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 80)
    C = np.stack([comb(9, i) * t**i * (1 - t) ** (9 - i) for i in range(10)], axis=1)
    x = rng.normal(0, 0.05, (10, 3))
    off = rng.normal(size=(80, 3))
    off *= 0.9 * 0.01 * rng.uniform(0, 1, (80, 1)) / np.linalg.norm(off, axis=1)[:, None]
    return C, C @ x + off, np.full(80, 0.01), Metric(1e4 * np.eye(10))


@pytest.mark.parametrize("seed", [0, 4, 5, 34, 74])
def test_a_violation_that_rises_on_its_way_down_does_not_end_the_iteration(seed):
    """The largest violation of seed 0 goes 2.13, 1.39, 1.20, 1.115, 1.162, 1.150, 1.11, 1.06, 1.02,
    0.99. One round that did not lower it enough was taken for the end: these problems, all with a
    solution, stopped at 1.11 to 1.22. Each needs ten rounds."""
    fit = bounded_fit(*_feasible(seed), rounds=40)
    assert fit.violation <= 1.0
