"""A closed surface cut open at another place is the same surface (report 39)."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from reshape.geometry.bspline import Patch, _collocation_matrix
from reshape.geometry.unroll import OVERSHOOT, patch_window, window

TURN = 2.0 * math.pi
ARC = TURN / 3
CUT = 1.2  # inside the first arc, as the conversion of a sphere cuts it
RADIUS, TOP, HEIGHT = 10.0, 6.0, 15.0


def _ring() -> tuple[np.ndarray, np.ndarray]:
    """Homogeneous poles (x, y, w) and knots of a unit circle of three rational arcs of 120
    degrees, cut open at ``CUT``: the arc that is cut gives the first and the last span."""
    knots, poles = [CUT, ARC, 2 * ARC, TURN, TURN + CUT], []
    for a, b in pairwise(knots):
        n = round(a // ARC)
        angle = ARC * np.array([n, n + 0.5, n + 1])
        P = np.c_[np.cos(angle), np.sin(angle), [1.0, 0.5, 1.0]]
        s, t = a / ARC - n, b / ARC - n
        poles += [(1 - x) * (1 - y) * P[0] + (x + y - 2 * x * y) * P[1] + x * y * P[2]
                  for x, y in ((s, s), (s, t), (t, t))][: 2 if b < knots[-1] else 3]  # fmt: skip
    return np.array(poles), np.repeat(knots, [3, 2, 2, 2, 3])


def _cone(axis: int, bend: float = 0.0) -> Patch:
    """A truncated cone, closed round ``axis``. ``bend`` moves the poles that give its direction
    behind the seam: it stays closed, with a kink there."""
    pw, knots = _ring()
    ring, w = pw[:, :2] / pw[:, 2:], pw[:, 2]
    ring[1] += bend
    poles = np.stack([np.c_[r * ring, np.full(len(w), z)]
                      for r, z in ((RADIUS, 0.0), (TOP, HEIGHT))], axis=1)  # fmt: skip
    line = np.array([0.0, 0.0, 1.0, 1.0])
    if axis == 0:
        return Patch(poles, np.c_[w, w], knots, line, 2, 1)
    return Patch(np.swapaxes(poles, 0, 1), np.stack([w, w]), line, knots, 1, 2)


def _points(patch: Patch, axis: int, u: np.ndarray) -> np.ndarray:
    """Points at the parameters ``u`` round the axis (whole turns off the box), on five lines."""
    lo = (patch.u_range, patch.v_range)[axis][0]
    u = lo + np.mod(u - lo, TURN)
    a, b = (x.ravel() for x in np.meshgrid(u, np.linspace(0.0, 1.0, 5), indexing="ij"))
    return patch.evaluate(a, b) if axis == 0 else patch.evaluate(b, a)


def _cut(patch: Patch, axis: int, lo: float, turns: float = 1.0) -> Patch:
    """The patch on ``turns`` whole turns from ``lo`` on, the other direction as it is."""
    box = np.array([patch.u_range, patch.v_range])
    box[axis] = lo, lo + turns * TURN
    return patch_window(patch, *box.T, (TURN, None) if axis == 0 else (None, TURN))


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("lo", [0.3, 1.1624, ARC, 2.5, -40.0])
def test_the_surface_is_the_same_wherever_it_is_cut(axis, lo):
    """The same point at every parameter, also where the new seam lies beyond inner knots or
    several turns away."""
    old = _cone(axis)
    x, y, z = _points(old, axis, np.linspace(0.0, TURN, 50)).T
    assert np.abs(np.hypot(x, y) - (RADIUS + (TOP - RADIUS) * z / HEIGHT)).max() < 1e-12
    new = _cut(old, axis, lo)
    assert (new.u_range, new.v_range)[axis] == (lo, lo + TURN)
    u = np.linspace(lo, lo + TURN, 401)[1:-1]
    assert np.abs(_points(new, axis, u) - _points(old, axis, u)).max() < 1e-10


@pytest.mark.parametrize("axis", [0, 1])
def test_it_closes_on_itself_to_the_last_digit(axis):
    new = _cut(_cone(axis), axis, 1.9)
    poles, weights = np.swapaxes(new.poles, 0, axis), np.swapaxes(new.weights, 0, axis)
    assert np.array_equal(poles[0], poles[-1])
    assert np.array_equal(weights[0], weights[-1])


def test_a_kink_at_the_old_seam_stays_where_it_is():
    kinked = _cone(0, bend=0.005)
    new = _cut(kinked, 0, 2.0)
    assert np.sum(np.abs(new.uknots - TURN - CUT) < 1e-12) == new.p
    u = np.linspace(2.0, 2.0 + TURN, 777)[1:-1]
    assert np.abs(_points(new, 0, u) - _points(kinked, 0, u)).max() < 1e-10


def test_a_part_of_it_and_more_than_a_turn():
    old = _cone(0)
    for lo, turns in ((2.0, 0.3), (0.5, 1.4)):
        new = _cut(old, 0, lo, turns)
        u = np.linspace(lo, lo + turns * TURN, 301)
        a, b = (x.ravel() for x in np.meshgrid(u, np.linspace(0, 1, 5), indexing="ij"))
        first = old.u_range[0]
        want = old.evaluate(first + np.mod(a - first, TURN), b)
        assert np.abs(new.evaluate(a, b) - want).max() < 1e-10


def test_an_open_side_goes_on_a_little_and_no_farther():
    old = _cone(0)
    box = np.array([old.u_range, (0.0, 1.0 + 0.5 * OVERSHOOT)])
    new = patch_window(old, *box.T, (TURN, None))
    top = new.evaluate(np.full(3, 2.0), np.array([0.0, 1.0, 1.0 + 0.5 * OVERSHOOT]))
    assert top[:, 2] == pytest.approx(HEIGHT * np.array([0.0, 1.0, 1.0 + 0.5 * OVERSHOOT]))
    box[1, 1] = 1.0 + 2.0 * OVERSHOOT
    assert patch_window(old, *box.T, (TURN, None)) is None


@pytest.mark.parametrize("pieces", [1, 4, 7, 16])
def test_more_pieces_are_the_same_curve(pieces):
    """The poles come closer to the curve, and it stays where it was."""
    pw, knots = _ring()
    lo, hi = CUT + 0.3, CUT + 5.0
    whole, cut = (window(pw, knots, 2, lo, hi, TURN, n) for n in (1, pieces))
    spans = len(np.unique(cut[1])) - 1
    assert spans >= pieces
    assert spans % (len(np.unique(whole[1])) - 1) == 0
    t = np.linspace(lo, hi, 200)
    P, Q = (_collocation_matrix(k, 2, t) @ x for x, k in (whole, cut))
    assert np.abs(P[:, :2] / P[:, 2:] - Q[:, :2] / Q[:, 2:]).max() < 1e-13
    if pieces == 16:  # a circle of radius 1: the poles of an arc of 5 / 16 lie 0.04 outside
        assert np.hypot(*(cut[0][:, :2] / cut[0][:, 2:]).T).max() < 1.05
