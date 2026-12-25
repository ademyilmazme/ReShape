"""Where two neighbouring lines and arcs of a profile meet, and which holes lie on a circle."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.recon.intent import _circular_patterns
from reshape.recon.parametric_profile import meeting

TOL = 0.1
TOP = ("line", np.array([0.0, 20.0]), np.array([1.0, 0.0]))


def circle(x, y, r):
    return ("circle", np.array([x, y]), r)


@pytest.mark.parametrize("degrees", [5.0, 17.0, 24.0])
def test_an_arc_that_is_not_tangent_meets_its_line_where_it_does(degrees):
    """The upper side of an exact plate leaned by 0.023 mm over its 40 mm: its corner had been put
    where the arc of radius 0.5 would have touched it."""
    a = math.radians(degrees)
    corner = np.array([39.6, 20.0])
    arc = circle(*(corner + 0.5 * np.array([math.sin(a), -math.cos(a)])), 0.5)
    for guess in (corner, corner + [0.0, 4e-6]):  # as the rounding of a file leaves it
        assert np.linalg.norm(meeting(TOP, arc, guess, TOL) - corner) < 1e-12
        assert np.linalg.norm(meeting(arc, TOP, guess, TOL) - corner) < 1e-12


def test_an_arc_that_crosses_its_line_by_noise_touches_it():
    """Radius 5, 0.01 mm too high: it crosses the line 0.32 mm to either side of the vertex."""
    vertex = np.array([35.0, 20.0])
    at = meeting(TOP, circle(35.0, 15.01, 5.0), vertex, TOL)
    assert at == pytest.approx([35.0, 20.01], abs=1e-12)


def test_an_arc_that_touches_its_line_does_so_at_one_point():
    """Round-off alone makes it cross the line 3e-6 mm to either side."""
    vertex = np.array([35.0, 20.0])
    at = meeting(TOP, circle(35.0, 15.0, 5.0 + 1e-12), vertex, TOL)
    assert abs(at[0] - 35.0) < 1e-12


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_two_arcs_that_are_not_tangent_meet_where_they_do(sign):
    big, small = circle(0.0, 0.0, 10.0), circle(9.45, 0.0, 0.5)  # 0.05 mm short of touching
    assert meeting(big, small, np.array([10.0, 0.0]), TOL) == pytest.approx([10.0, 0.0])
    big, small = circle(0.0, 0.0, 10.0), circle(9.55, 0.0, 0.5)
    x = (100.0 - 0.25 + 9.55**2) / 19.1
    corner = np.array([x, sign * math.sqrt(100.0 - x * x)])
    assert meeting(big, small, corner, TOL) == pytest.approx(corner, abs=1e-12)


def _holes(places):
    axis = np.array([0.0, 0.0, 1.0])
    return [(k, {"R": 2.5, "a": axis, "p0": np.array([x, y, 0.0])})
            for k, (x, y) in enumerate(places)]  # fmt: skip


def test_a_row_of_holes_is_no_circle():
    """Five holes 30 mm apart, off their line by a millionth, had a circle of 4665 km."""
    way = np.array([math.cos(0.35), math.sin(0.35)])
    noise = np.random.default_rng(1).uniform(-1e-6, 1e-6, (5, 2))
    assert _circular_patterns(_holes(30.0 * k * way + noise[k] for k in range(5)), 0.01) == []
    ring = [(20.0 * math.cos(a), 20.0 * math.sin(a)) for a in np.radians([0.0, 72.0, 144.0])]
    (found,) = _circular_patterns(_holes(ring), 0.01)
    assert found["params"]["pattern_radius"][0] == pytest.approx(20.0)
