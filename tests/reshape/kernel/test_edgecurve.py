"""Edges that follow their two surfaces between the mesh vertices as well (report 37)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.Geom import Geom_CylindricalSurface, Geom_Plane, Geom_SphericalSurface
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel.edgecurve import EDGE_FIT_MM, _interpolated, _off, edge_curve
from reshape.kernel.tangency import on_surfaces

R = 5.0


def _surfaces(tilt_deg: float = 45.0):
    """A cylinder along z and a plane through the origin, tilted about y."""
    a = math.radians(tilt_deg)
    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), R)
    plane = Geom_Plane(gp_Pnt(0, 0, 0), gp_Dir(-math.sin(a), 0, math.cos(a)))
    return cyl, plane


def _rim(t, tilt_deg: float = 45.0) -> np.ndarray:
    t = np.asarray(t, float)
    x = R * np.cos(t)
    return np.c_[x, R * np.sin(t), x * math.tan(math.radians(tilt_deg))]


def _worst(curve, surfs, n: int = 2001) -> float:
    """Largest distance of the curve from the surfaces, at points that are not its own."""
    t = np.linspace(curve.FirstParameter(), curve.LastParameter(), n)
    return max(_off(surfs, np.array(curve.Value(float(x)).Coord())) for x in t)


@pytest.mark.parametrize("closed", [True, False])
def test_a_coarse_rim_follows_both_surfaces(closed):
    surfs = _surfaces()
    q = _rim(np.linspace(0.0, 2 * math.pi, 9)[:-1] if closed else np.linspace(0.0, 3.0, 5))
    plain = _interpolated(q, closed)[0]
    assert _worst(plain, surfs) > 0.01  # what the points alone give
    c = edge_curve(q, closed, surfs, lambda p: on_surfaces(surfs, p))
    assert _worst(c, surfs) <= 1.5 * EDGE_FIT_MM
    assert c.IsPeriodic() == closed
    assert c.NbPoles() < 200
    for p in q[1:-1]:  # the points it was given are still on it
        t = np.linspace(c.FirstParameter(), c.LastParameter(), 20001)
        X = np.array([c.Value(float(x)).Coord() for x in t[:: 20 if closed else 10]])
        assert np.linalg.norm(X - p, axis=1).min() < 0.05


def test_a_fine_rim_keeps_its_points():
    surfs = _surfaces()
    q = _rim(np.linspace(0.0, 2 * math.pi, 257)[:-1])
    c = edge_curve(q, True, surfs, lambda p: on_surfaces(surfs, p))
    assert c.NbPoles() == _interpolated(q, True)[0].NbPoles()


def test_a_shallow_crossing_keeps_to_the_mesh_vertices():
    # a sphere cut by a plane at 40 degrees: an error of a fit moves that rim by 1.6 times as much
    n, free, fixed = _poles_of_a_cap(40.0)
    assert free == n < fixed  # the fit of a B-spline is held by the mesh vertices only
    n, free, fixed = _poles_of_a_cap(10.0)  # 6 times
    assert free == n == fixed


def _poles_of_a_cap(angle_deg):
    a = math.radians(angle_deg)
    surfs = (Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), R),
             Geom_Plane(gp_Pnt(0, 0, R * math.cos(a)), gp_Dir(0, 0, 1)))  # fmt: skip
    t = np.linspace(0.0, 2 * math.pi, 9)[:-1]
    q = R * np.c_[math.sin(a) * np.cos(t), math.sin(a) * np.sin(t), np.full(8, math.cos(a))]
    n = _interpolated(q, True)[0].NbPoles()
    return n, *(edge_curve(q, True, surfs, lambda p: on_surfaces(surfs, p), free=free).NbPoles()
                for free in (True, False))  # fmt: skip


def test_an_end_beside_the_surfaces_does_not_draw_points():
    # a corner of four faces that is 0.02 mm off these two: the curve has to reach it
    surfs = _surfaces()
    q = _rim(np.linspace(0.0, 1.0, 21))
    q[-1] += [0.0, 0.0, 0.02]
    c = edge_curve(q, False, surfs, lambda p: on_surfaces(surfs, p))
    assert c.NbPoles() < 60
    end = np.array(c.Value(c.LastParameter()).Coord())
    assert np.linalg.norm(end - q[-1]) < 1e-9


def test_points_that_cannot_be_interpolated_give_no_curve():
    surfs = _surfaces()
    q = _rim([0.0, 0.0, 1.0])
    assert edge_curve(q, False, surfs, lambda p: p) is None
