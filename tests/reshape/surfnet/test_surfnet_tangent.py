"""The line along which two surfaces that touch are parallel (report 39, priority 4)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.surfnet.joint import Contact, joint_primitives
from reshape.surfnet.tangent import tangent_points

X, Y, Z = np.eye(3)
PLANE = ("plane", {"O": np.zeros(3), "z": Z, "x": X})
ON_AXIS = np.column_stack([np.zeros(9), np.linspace(-4.0, 4.0, 9), np.zeros(9)])


def _cylinder(gap: float = 0.0, R: float = 10.0):
    return "cylinder", {"O": np.array([0.0, 0.0, R + gap]), "z": Y, "x": X, "R": R}


@pytest.mark.parametrize("gap", [0.01, 0.0, -0.01])
def test_a_cylinder_beside_a_plane_has_its_line_of_contact_where_they_are_parallel(gap):
    # 0.01 mm into the plane the two cross 0.45 mm to either side: neither is the contact
    line = tangent_points(PLANE, _cylinder(gap), ON_AXIS + 0.3 * X, 1.0)
    assert line.found.all()
    assert np.abs(line.points[:, 0]).max() < 1e-9
    assert np.abs(line.points[:, 1] - ON_AXIS[:, 1]).max() < 1e-9  # it does not slide along
    assert np.allclose(np.abs(line.gap), abs(gap), atol=1e-12)


def test_a_torus_and_the_cylinder_it_goes_on_from():
    bend = "torus", {"O": np.array([0.0, 0.0, 8.0]), "z": Y, "x": X, "R": 8.0, "r": 2.0}
    pipe = "cylinder", {"O": np.zeros(3), "z": X, "x": Y, "R": 2.0}
    a = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ring = np.column_stack([0.05 + 0 * a, 2.0 * np.cos(a), 2.0 * np.sin(a)])
    line = tangent_points(bend, pipe, ring, 0.5)
    ok = line.found
    assert ok.sum() >= 8  # not where the curvatures agree too (the inside of the bend is one)
    assert np.abs(line.points[ok, 0]).max() < 1e-6
    assert np.abs(line.gap[ok]).max() < 1e-9


def test_surfaces_without_a_line_of_contact_have_none():
    ball = "sphere", {"O": np.array([0.0, 0.0, 10.0]), "z": Z, "x": X, "R": 10.0}
    assert not tangent_points(PLANE, ball, ON_AXIS, 1.0).found.any()  # one point
    other = "plane", {"O": np.zeros(3), "z": np.array([0.02, 0.0, 1.0]) / np.hypot(1, 0.02), "x": X}
    assert not tangent_points(PLANE, other, ON_AXIS, 1.0).found.any()  # planes: none or all
    assert not tangent_points(PLANE, _cylinder(), ON_AXIS + 3.0 * X, 1.0).found.any()  # too far


def test_the_distance_at_these_points_is_a_condition_the_solver_can_meet():
    # to first order the condition does not need the points to move with the surfaces
    a = np.linspace(-0.5, 0.5, 9)
    P = np.column_stack([10 * np.sin(a), np.tile([-4.0, 0.0, 4.0], 3), 10.004 - 10 * np.cos(a)])
    flat = np.column_stack([np.linspace(-9, -1, 9), np.tile([-4.0, 0.0, 4.0], 3), np.zeros(9)])
    surfaces = {0: PLANE, 1: _cylinder(0.004)}
    line = tangent_points(*surfaces.values(), ON_AXIS, 1.0)
    out, _ = joint_primitives(surfaces, {0: flat, 1: P},
                              [Contact((0, 1), line.points, np.full(9, 1e-6))],
                              kappa_mm=0.05, sigma_mm={0: 0.002, 1: 0.002})  # fmt: skip
    after = tangent_points(("plane", out[0]), ("cylinder", out[1]), ON_AXIS, 1.0)
    assert after.found.all()
    assert np.abs(after.gap).max() < 5e-6  # from 4e-3
