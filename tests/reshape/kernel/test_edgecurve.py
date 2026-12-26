"""Edges that follow their two surfaces between the mesh vertices as well (report 37)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.Geom import (
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel.edgecurve import (
    EDGE_FIT_MM,
    _interpolated,
    _off,
    edge_curve,
    measured_curve,
    through,
)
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


def test_a_short_step_the_other_way_does_not_swing_the_curve_out():
    """Two points 0.0055 mm beside the contact of a fillet and its plane, 0.0055 mm from the next
    ones, and 24 mm between them: a cubic through them leaves the contact by 3 mm, too far to find
    the way back from there. The chord is on both surfaces."""
    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 19, 11), gp_Dir(1, 0, 0)), 3.0)
    surfs = cyl, Geom_Plane(gp_Pnt(0, 22, 0), gp_Dir(0, 1, 0))
    x = [2.9987, 2.9996, 27.0, 27.0004, 27.0013]
    q = np.c_[x, np.full(5, 22.0), 11.0 + 0.0055 * np.array([0, 1, 0, 1, 0])]

    def far(curve) -> float:
        t = np.linspace(curve.FirstParameter(), curve.LastParameter(), 2001)
        return max(abs(curve.Value(float(s)).Z() - 11.0) for s in t)

    assert far(_interpolated(q, False)[0]) > 2.0
    c = edge_curve(q, False, surfs, lambda p: on_surfaces(surfs, p))
    assert far(c) < 0.05
    assert _worst(c, surfs) < 5.0 * EDGE_FIT_MM


def _chain_off(q: np.ndarray, X: np.ndarray) -> float:
    """Largest distance of the interpolation through ``q`` from the chain ``X``."""
    c, _t = _interpolated(q, False)
    t = np.linspace(c.FirstParameter(), c.LastParameter(), 8001)
    p = np.array([c.Value(float(x)).Coord() for x in t])[:, None]
    a, d = X[:-1], np.diff(X, axis=0)
    s = np.clip(((p - a) * d).sum(axis=2) / (d * d).sum(axis=1), 0.0, 1.0)
    return float(np.linalg.norm(p - a - s[..., None] * d, axis=2).min(axis=1).max())


def test_the_curve_through_a_chain_does_not_leave_it():
    """A dense arc that goes on in a straight line of 10 mm, a corner, and steps of which each
    vertex is needed: a cubic through the vertices alone swings out beside each."""
    a = np.linspace(0.0, 0.5 * math.pi, 400)
    arc = np.c_[np.sin(a) - 1.0, 1.0 - np.cos(a), np.zeros(400)]
    line = [[0.0, 11.0, 0.0], [4.0, 11.0, 0.0]]
    steps = [[4.0 + 0.3 * k, 11.0 + 0.2 * (k % 2), 0.0] for k in range(1, 8)]
    for X in (np.r_[arc, line], np.array([*line, *steps]), np.r_[arc, line, steps]):
        for room in (0.002, 0.01):
            assert _chain_off(X, X) > 0.03
            q = through(X, room)
            assert _chain_off(q, X) < 2.5 * room  # (measured at three points of each piece)
            assert len(q) < 150
            assert np.array_equal(q[[0, -1]], X[[0, -1]])
    assert through(X, 0.0) is X  # nothing is known of the mesh


def test_points_that_cannot_be_interpolated_give_no_curve():
    surfs = _surfaces()
    q = _rim([0.0, 0.0, 1.0])
    assert edge_curve(q, False, surfs, lambda p: p) is None


# -- the curve an exact mesh tells of (report 39) -------------------------------------------------


def _wavy(amplitude: float, tilt_deg: float):
    """Plane ``z = 0`` and a B-spline surface that crosses it at ``tilt_deg`` along a line which
    waves about the x axis by ``amplitude`` and meets it every 10 mm."""
    from scipy.interpolate import make_interp_spline

    from reshape.kernel.build import bspline_surface
    from reshape.recon.bsurface import FreeformSurface

    u, v = np.linspace(0.0, 1.0, 81), np.linspace(0.0, 1.0, 5)
    x, s = -5.0 + 50.0 * u, -4.0 + 8.0 * v
    a = np.radians(tilt_deg)
    y = amplitude * np.sin(np.pi * x / 10.0)[:, None] + s[None] * np.cos(a)
    X = np.stack(np.broadcast_arrays(x[:, None], y, s[None] * np.sin(a)), axis=-1)
    su = make_interp_spline(u, X, k=3)
    sv = make_interp_spline(v, np.moveaxis(su.c, 1, 0), k=3)
    fs = FreeformSurface(np.moveaxis(sv.c, 1, 0), su.t, sv.t, X[0], np.zeros((5, 2)), "pca")
    return bspline_surface(fs)


def _measured(q, free, sagitta_mm):
    from reshape.kernel.edgecurve import measured_curve
    from reshape.kernel.tangency import on_surfaces

    plane = Geom_Plane(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    c = measured_curve(q, (plane, free), lambda p: on_surfaces((plane, free), p), (plane,),
                       sagitta_mm)  # fmt: skip
    t = np.linspace(c.FirstParameter(), c.LastParameter(), 401)
    return np.array([c.Value(float(x)).Coord() for x in t])


def test_a_straight_row_of_vertices_is_a_straight_edge():
    """The surface waves between the vertices, and its intersection with the plane does."""
    q = np.stack([np.arange(5) * 10.0, np.zeros(5), np.zeros(5)], axis=1)
    X = _measured(q, _wavy(0.1, 70.0), 0.01)
    assert np.abs(X[:, 1:]).max() < 1e-6


def test_two_vertices_leave_the_intersection_the_sagitta():
    q = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    free = _wavy(0.1, 70.0)
    assert np.abs(_measured(q, free, 0.05)[:, 1:]).max() < 1e-6  # more than a chord may be off
    X = _measured(q, free, 0.2)
    assert X[:, 1].max() == pytest.approx(0.1, abs=1e-3)
    assert np.abs(X[:, 2]).max() < 1e-6


def test_an_interpolation_through_few_vertices_gives_way():
    """Three vertices on 35 mm of a shallow arc, two of them close together: what one is off by
    is anything at the other end of the interpolation, and next to nothing on the intersection."""
    R = 400.0

    def arc(x):
        return R - np.sqrt(R**2 - np.asarray(x) ** 2)

    from OCC.Core.Geom import Geom_CylindricalSurface
    from OCC.Core.gp import gp_Ax3

    from reshape.kernel.edgecurve import _interpolated, measured_curve
    from reshape.kernel.tangency import on_surfaces

    plane = Geom_Plane(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0.0, R, 0.0), gp_Dir(0.0, 0.0, 1.0)), R)
    x = np.array([0.0, 1.0, 35.0])
    q = np.stack([x, arc(x) + [0.0, 0.02, 0.0], np.zeros(3)], axis=1)
    first = _interpolated(q, False)[0]
    t = np.linspace(first.FirstParameter(), first.LastParameter(), 201)
    P = np.array([first.Value(float(s)).Coord() for s in t])
    worst = np.abs(P[:, 1] - arc(P[:, 0])).max()
    c = measured_curve(q, (plane, cyl), lambda p: on_surfaces((plane, cyl), p), (plane,), 0.2)
    t = np.linspace(c.FirstParameter(), c.LastParameter(), 401)
    X = np.array([c.Value(float(s)).Coord() for s in t])
    assert worst > 0.1
    assert np.abs(X[:, 1] - arc(X[:, 0])).max() < 0.021


def test_points_that_do_not_come_to_rest_are_on_no_intersection():
    """Between two faces side by side what is on both is anywhere in a strip: an edge of SimJEB 205
    wandered by 0.4 mm and crossed itself."""
    from reshape.kernel.edgecurve import measured_curve

    plane = Geom_Plane(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    q = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])

    def farthest(along: float) -> float:
        def moved(p):
            return np.array([p[0], 0.2 * math.sin(along * p[0]), 0.0])

        c = measured_curve(q, (plane, plane), moved, (plane,), 0.5)
        t = np.linspace(c.FirstParameter(), c.LastParameter(), 401)
        return max(abs(c.Value(float(x)).Y()) for x in t)

    assert farthest(math.pi / 6.0) == pytest.approx(0.2, abs=1e-3)  # a curve that is there
    assert farthest(40.0) < 1e-9


def test_points_that_would_go_far_along_two_faces_go_across_them():
    """A straight tube and a bent one that goes on from it, 0.001 mm larger, are parallel all round:
    a point on both is up to 0.5 mm away. The edge goes along them and turns, and there the curve
    through the vertices swings out."""
    tube = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 4.0)
    bent = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(-200, 0, 0), gp_Dir(0, 1, 0)), 200.0, 4.001)
    turn = [(1.5, -5.0), (1.5, -3.75), (1.5, -2.5), (1.5, -1.25), (1.62, -0.35), (1.95, -0.1)]
    q = [on_surfaces((tube, bent), np.array([4.0 * math.cos(a), 4.0 * math.sin(a), z]))
         for a, z in turn]  # fmt: skip
    vertices = max(_off((tube, bent), p) for p in q)
    assert vertices < 0.0011
    assert _worst(_interpolated(np.array(q), False)[0], (tube, bent)) > 0.015
    c = edge_curve(q, False, (tube, bent), lambda p: on_surfaces((tube, bent), p))
    assert _worst(c, (tube, bent)) < 1.5 * vertices
    assert c.NbPoles() < 40


def test_between_two_blends_an_edge_does_not_move_along_them():
    """They are 0.01 mm apart and parallel to 0.2 degrees: the edge goes midway between them, as
    far beside the middle as its points are."""
    from reshape.kernel.edgecurve import measured_curve
    from reshape.kernel.foot import project_point

    a = math.radians(0.2)
    turned = gp_Ax3(gp_Pnt(0.003, -0.004, 0.0), gp_Dir(math.sin(a), 0.0, math.cos(a)))
    pair = (Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 7.0),
            Geom_CylindricalSurface(turned, 7.01))  # fmt: skip

    def helix(u):
        return np.stack([7.004 * np.cos(u), 7.004 * np.sin(u), 1.0 + 4.0 * u], axis=-1)

    def beside(p) -> float:  # half the sum of the distances outwards
        out = np.array([p[0], p[1], 0.0]) / math.hypot(p[0], p[1])
        return 0.5 * sum(float((p - project_point(s, p)[0]) @ out) for s in pair)

    u = np.linspace(0.3, 1.5, 4)
    q = helix(u)
    c = measured_curve(q, pair, lambda p: on_surfaces(pair, p), pair, 0.2)
    t = np.linspace(c.FirstParameter(), c.LastParameter(), 301)
    X = np.array([c.Value(float(x)).Coord() for x in t])
    fine = helix(np.linspace(0.3, 1.5, 6001))
    assert max(np.linalg.norm(fine - p, axis=1).min() for p in X) < 0.02
    given = [beside(p) for p in q]
    assert min(given) - 2e-4 < min(beside(p) for p in X)
    assert max(beside(p) for p in X) < max(given) + 2e-4
    assert c.NbPoles() < 40


def test_an_edge_beside_a_surface_that_does_not_hold_it_stays_beside_it():
    """The vertices of the mesh lie 0.04 mm above the plane that stands in for the face: the curve
    went down to it between any two and came back, and crossed itself."""
    surfs = _surfaces(0.0)
    t = np.linspace(0.3, 1.1, 41)  # steps of 0.1 mm
    q = _rim(t, 0.0) + [0.0, 0.0, 0.04]
    c = measured_curve(q, surfs, lambda p: on_surfaces(surfs, p), surfs[1:], 1e-3)
    X = np.array([c.Value(float(x)).Coord()
                  for x in np.linspace(c.FirstParameter(), c.LastParameter(), 2001)])  # fmt: skip
    assert np.abs(X[:, 2] - 0.04).max() < EDGE_FIT_MM
    assert np.abs(np.hypot(X[:, 0], X[:, 1]) - R).max() < 1e-3
    assert (np.diff(np.arctan2(X[:, 1], X[:, 0])) > 0.0).all()  # never back
