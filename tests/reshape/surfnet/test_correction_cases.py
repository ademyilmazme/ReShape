"""Corrections of a face that went wrong: found by the independent review (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import Patch, greville
from reshape.geometry.nets import design
from reshape.surfnet import Data, Status, Trace, conform

BUDGET, TOL = 0.0125, 0.05
NO_DATA = Data(np.zeros((0, 2)), np.zeros((0, 3)), TOL)


def _sheet(n: int, length: float = 20.0, width: float = 20.0, wave: float = 0.0) -> Patch:
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    x, y = np.meshgrid(length * greville(k, 3), width * greville(k, 3), indexing="ij")
    P = np.stack([x, y, wave * np.sin(x / 8) * np.cos(y / 8)], axis=-1)
    return Patch(P, np.ones((n, n)), k, k, 3, 3)


def _side(face: Patch, v: float, off, eps: float = BUDGET, n: int = 81) -> Trace:
    t = np.linspace(0, 1, n)
    uv = np.c_[t, 0 * t + v]
    return Trace(int(v), uv, face.evaluate(*uv.T) + off, np.full(n, eps), np.arange(n) % 2 == 1)


@pytest.mark.parametrize("eps", [1e-6, 5e-5])
def test_a_strip_squeezed_to_nothing_is_refused(eps):
    """0.05 mm wide, both sides asked onto its middle line. It was 'corrected' and delivered 2e-10
    (4e-7) mm wide: a strip that collapses evenly loses no normal as long as its derivatives are
    compared with their own largest value."""
    strip = _sheet(4, width=0.05)
    sides = [_side(strip, 0.0, [0.0, 0.025, 0.0], eps), _side(strip, 1.0, [0.0, -0.025, 0.0], eps)]
    c = conform(strip, strip, sides, NO_DATA)
    assert c.status == Status.FOLD
    assert c.solved is strip


@pytest.mark.parametrize(("off", "edge", "limit"), [(0.09, -0.05, 0.1), (0.0, -0.15, 0.076)])
def test_a_node_far_off_elsewhere_does_not_loosen_the_others(off, edge, limit):
    """One node in the middle is 0.13 mm off. With one limit for all, the 40 nodes on the edge
    went from 0.09 or 0.00 to 0.123 mm."""
    sheet = _sheet(6, wave=1.0)
    uv = np.vstack([np.c_[np.linspace(0, 1, 40), np.zeros(40)], [(0.5, 0.8)]])
    residual = np.r_[np.tile([0.0, 0.0, off], (40, 1)), [(0.0, 0.0, 0.13)]]
    c = conform(sheet, sheet, [_side(sheet, 0.0, [0.0, 0.0, edge])], Data(uv, residual, TOL))
    miss = np.linalg.norm(c.solved.evaluate(*uv.T) - sheet.evaluate(*uv.T) - residual, axis=1)
    assert miss[:40].max() < limit


@pytest.mark.parametrize("height", [0.05, 0.1])
@pytest.mark.parametrize("at", [0.3, 0.5])
def test_an_edge_with_a_local_bump_is_followed(height, at):
    """A bump 1 mm wide needs four halvings of a 20 mm span before anything improves. Refinement
    that stops after two steps without gain leaves the whole bump."""
    sheet = _sheet(4)
    t = np.linspace(0, 1, 161)
    bump = height * np.exp(-0.5 * ((t - at) * 20.0 / (1.0 / 2.355)) ** 2)
    g = np.linspace(0.05, 0.95, 12)
    uv = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    side = _side(sheet, 0.0, np.c_[0 * t, 0 * t, bump], n=161)
    c = conform(sheet, sheet, [side], Data(uv, np.zeros((144, 3)), TOL))
    assert np.linalg.norm(c.solved.evaluate(*side.uv.T) - side.target, axis=1).max() < 1.2 * BUDGET


@pytest.mark.parametrize(("n", "seed"), [(4, 44), (4, 132), (5, 106), (6, 19)])
def test_a_face_that_can_meet_its_edges_is_not_given_up(n, seed):
    """One move of the poles meets every budget with a tenth to spare. An iteration that stops
    after 4 rounds without gain ends at 1.02 to 1.08 budgets."""
    rng = np.random.default_rng(seed)
    sheet = _sheet(n, wave=1.0)
    move = rng.normal(0, 0.05, (sheet.n_poles, 3))
    corner = np.array([(0.08, 0.08), (0.92, 0.08), (0.92, 0.92), (0.08, 0.92), (0.08, 0.08)])
    t = np.linspace(0, 1, 41)[:, None]
    traces = []
    for e in range(4):
        uv = (1 - t) * corner[e] + t * corner[e + 1]
        off = rng.normal(size=(41, 3))
        off *= (0.9 * BUDGET * rng.uniform(0, 1, 41) / np.linalg.norm(off, axis=1))[:, None]
        target = sheet.evaluate(*uv.T) + design(sheet, uv) @ move + off
        traces.append(Trace(e, uv, target, np.full(41, BUDGET), np.arange(41) % 2 == 1))
    uv = np.array([[0.4, 0.4], [0.6, 0.5], [0.5, 0.6]])
    c = conform(sheet, sheet, traces, Data(uv, design(sheet, uv) @ move, TOL))
    assert c.status == Status.CORRECTED
