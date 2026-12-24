"""Surfaces that are nearly parallel and still cross: their distance bends in two directions."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.Geom import (
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel.tangency import BESIDE_MM, ON_MM, on_surfaces, project_point

TUBE, RING, BESIDE = 2.54, 99.06, 99.011  # ABC 302: a fillet round a corner and a straight one


def _fillets():
    up, along = gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)
    ring = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, 0), up), RING, TUBE)
    straight = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, BESIDE, 0), along), TUBE)
    a = np.radians([5.0, 30.0, 60.0, 78.0, 89.0, 90.0])  # 90: the highest point
    x = np.sqrt((RING - BESIDE) * (RING + BESIDE + 2.0 * TUBE * np.cos(a)))
    return [ring, straight], np.c_[x, BESIDE + TUBE * np.cos(a), TUBE * np.sin(a)]


def _cap():
    """A plane that cuts a cap 0.6 mm across from a ball of radius 50."""
    ball = Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 50.0)
    z, a = np.sqrt(50.0**2 - 0.3**2), np.linspace(0.0, 5.0, 6)
    plane = Geom_Plane(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1))
    return [ball, plane], np.c_[0.3 * np.cos(a), 0.3 * np.sin(a), np.full(6, z)]


@pytest.mark.parametrize("make", [_fillets, _cap])
@pytest.mark.parametrize("turned", [False, True])
def test_points_of_a_flat_crossing_are_not_drawn_to_where_the_surfaces_are_parallel(make, turned):
    """The point at 78 degrees went to the highest one, half a millimetre along the edge; those of
    the cap all to its middle."""
    surfs, P = make()
    surfs = surfs[::-1] if turned else surfs
    rng = np.random.default_rng(0)
    for p in P:
        for size in (0.0, 1e-6, 2e-5):
            q = on_surfaces(surfs, p + size * rng.uniform(-1.0, 1.0, 3))
            assert np.linalg.norm(q - p) < BESIDE_MM + 2.0 * size
            assert max(np.linalg.norm(project_point(s, q)[0] - q) for s in surfs) < ON_MM
