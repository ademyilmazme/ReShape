"""``kernel.edit_surface``: distances of points from a whole surface."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.Geom import Geom_ToroidalSurface
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel.edit_surface import surface_distance


@pytest.mark.parametrize(("ring", "tube"), [(9.0, 2.0), (3.0, 5.0), (2.0, 9.0)])
def test_the_distance_from_a_torus_is_that_of_its_nearer_sheet(ring, tube):
    """A plane through the axis cuts it in two circles. With a tube larger than its ring the
    second one is nearer inside: points on it were said to be up to 4 mm away."""
    surface = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), ring, tube)
    rng = np.random.default_rng(0)
    on = np.array([surface.Value(*x).Coord() for x in rng.uniform(0.0, 6.28, (200, 2)).tolist()])
    assert surface_distance(surface, on).max() < 1e-9
    P = rng.uniform(-ring - tube - 2.0, ring + tube + 2.0, (400, 3))
    from_axis = np.hypot(P[:, 0], P[:, 1])
    sheets = [np.abs(np.hypot(from_axis - at, P[:, 2]) - tube) for at in (ring, -ring)]
    assert surface_distance(surface, P) == pytest.approx(np.minimum(*sheets), abs=1e-9)
