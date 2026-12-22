"""Constrained identifiability (report 36, priority 4): rolling-ball blends of identified
neighbours and blocked predictive validation."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon import fits as F
from reshape.recon.identify import held_out_error, rolling_ball


def _quarter(center_xz, r, a0, a1, n_arc=3, n_y=5):
    """A coarse fillet strip: ``n_arc`` points across its arc, ``n_y`` along y."""
    t = np.linspace(a0, a1, n_arc)
    y = np.linspace(0.0, 8.0, n_y)
    T, Y = np.meshgrid(t, y)
    P = np.stack([center_xz[0] + r * np.cos(T), Y, center_xz[1] + r * np.sin(T)], -1)
    return P.reshape(-1, 3)


@pytest.mark.parametrize("convex", [True, False])
def test_a_fillet_between_two_planes_is_their_rolling_ball_cylinder(convex):
    # floor z = 0 and wall x = 0; a convex edge rounds the outside of the block x, z <= 0, a
    # concave one fills the corner of x, z >= 0: three arc points only (a coarse tessellation)
    r = 2.0
    if convex:
        P = _quarter((-r, -r), r, 0.0, np.pi / 2)
    else:
        P = _quarter((r, r), r, np.pi, 1.5 * np.pi)
    floor = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0})
    wall = ("plane", {"n": np.array([1.0, 0, 0]), "d": 0.0})
    fits = rolling_ball(P, [floor, wall])
    best = fits[0]
    assert best.kind == "cylinder"
    assert best.params["blend"]
    assert best.params["R"] == pytest.approx(r, abs=1e-6)
    assert best.max_resid < 1e-6


def test_a_fillet_at_a_boss_root_is_a_torus_coaxial_with_the_boss():
    # boss: cylinder of radius 5 on the z axis standing on the floor z = 0; root fillet r = 1
    Rc, r = 5.0, 1.0
    t = np.linspace(np.pi, 1.5 * np.pi, 3)  # the quarter of the tube facing the corner
    phi = np.linspace(0.0, 1.0, 6)
    T, PH = np.meshgrid(t, phi)
    rho = (Rc + r) + r * np.cos(T)
    P = np.stack([rho * np.cos(PH), rho * np.sin(PH), r + r * np.sin(T)], -1).reshape(-1, 3)
    floor = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0})
    boss = ("cylinder", {"p0": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": Rc})
    best = rolling_ball(P, [floor, boss])[0]
    assert best.kind == "torus"
    assert best.params["r"] == pytest.approx(r, abs=1e-6)
    assert best.params["R"] == pytest.approx(Rc + r, abs=1e-6)
    assert best.max_resid < 1e-6


def test_parallel_planes_have_no_rolling_ball_blend():
    P = np.random.default_rng(0).normal(size=(20, 3))
    a = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0})
    b = ("plane", {"n": np.array([0.0, 0, 1]), "d": 3.0})
    assert rolling_ball(P, [a, b]) == []


def test_the_part_s_own_surface_predicts_its_held_out_slabs():
    rng = np.random.default_rng(2)
    th = rng.uniform(0.0, 1.2, 400)
    z = rng.uniform(0.0, 10.0, 400)
    P = np.stack([4.0 * np.cos(th), 4.0 * np.sin(th), z], -1)
    VN = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)
    FN, TC = VN, P
    fit = F.fit_type("cylinder", P, FN, TC, VN)
    err = held_out_error("cylinder", fit, P, FN, TC, VN)
    assert err is not None
    assert err < 1e-6
    # too few vertices for four slabs of a five-parameter type: no test
    assert held_out_error("cylinder", fit, P[:30], FN[:30], TC[:30], VN[:30]) is None


def _band(profile, n_around=26, arc=2.0 * np.pi):
    """Facets between circles about z: ``profile`` lists their ``(radius, z)``."""
    t = np.linspace(0.0, arc, n_around, endpoint=arc < 6.0)
    V = np.array([(r * np.cos(a), r * np.sin(a), z) for r, z in profile for a in t])
    T = []
    wrap = n_around if arc >= 6.0 else n_around - 1
    for k in range(len(profile) - 1):
        for i in range(wrap):
            a, b = k * n_around + i, k * n_around + (i + 1) % n_around
            T += [(a, b, b + n_around), (a, b + n_around, a + n_around)]
    return V, np.array(T)


def _chosen(V, T, tau=0.05, cap=0.05):
    from reshape.recon.meshctx import MeshCtx
    from reshape.recon.meshgraph import build_edge_table
    from reshape.recon.segment import SegParams, _simplest

    ctx = MeshCtx(build_edge_table(V, T), cap)
    return _simplest(ctx, np.arange(len(T)), SegParams(tau_mm=tau, facet_cap_mm=cap))


def test_a_small_through_hole_is_a_cylinder_not_the_sphere_through_its_two_rims():
    # Fusion 117695: a 0.183 mm hole through a 0.27 mm plate; the sphere through both rims is
    # exact at every vertex and 0.044 mm off the facets, inside the 0.05 mm tolerance
    V, T = _band([(0.183, -0.135), (0.183, 0.135)])
    fit, ok = _chosen(V, T)
    assert ok
    assert fit.kind == "cylinder"
    assert fit.params["R"] == pytest.approx(0.183, abs=1e-9)
    # and the plate's rounded corner, an arc of five strips
    fit, ok = _chosen(*_band([(0.255, -0.135), (0.255, 0.135)], n_around=6, arc=1.126))
    assert ok
    assert fit.kind == "cylinder"


def test_a_small_ball_whose_facets_follow_it_both_ways_stays_a_sphere():
    lat = np.radians(np.linspace(-45.0, 45.0, 8))
    V, T = _band([(0.2 * np.cos(a), 0.2 * np.sin(a)) for a in lat])
    fit, ok = _chosen(V, T)
    assert ok
    assert fit.kind == "sphere"
    # one ring of facets about as wide as its steps around: still the sphere
    r, z = 0.2 * np.cos(np.radians(7.0)), 0.2 * np.sin(np.radians(7.0))
    fit, ok = _chosen(*_band([(r, -z), (r, z)]))
    assert ok
    assert fit.kind == "sphere"


def test_an_equilateral_facet_of_a_sphere_is_consistent_at_the_exact_band():
    # its centroid is c^2 / 6R off the sphere, a third more than its edge midpoints
    from reshape.recon.fits import facet_ok

    t = np.radians([90.0, 210.0, 330.0])
    rho = 0.4
    V = np.column_stack([rho * np.cos(t), rho * np.sin(t), np.full(3, np.sqrt(9.0 - rho**2))])
    g = {"c": np.zeros(3), "R": 3.0}
    T = np.array([[0, 1, 2]])
    assert facet_ok("sphere", g, V, T, 1e-4, exact=True).all()
    assert not facet_ok("sphere", g, V, T, 1e-4).any()
    assert not facet_ok("sphere", {"c": np.zeros(3), "R": 2.9}, V, T, 1e-4, exact=True).any()


@pytest.mark.parametrize("kind", ["cylinder", "cone", "torus"])
def test_the_fits_analytic_jacobian_is_the_derivative_of_the_distance(kind):
    from reshape.recon.fits import _axis, _frame, _jacobian, _unit

    rng = np.random.default_rng(5)
    P = rng.normal(size=(40, 3)) * 5.0
    a0 = _unit(rng.normal(size=3))
    e1, e2 = _frame(a0)
    o = rng.normal(size=3)

    def build(x):
        if kind == "cylinder":
            return {"p0": o + x[2] * e1 + x[3] * e2, "a": _axis(a0, x[0], x[1]), "R": x[4]}
        a = _axis(a0, x[3], x[4])
        if kind == "cone":
            return {"apex": o + x[0] * a0 + x[1] * e1 + x[2] * e2, "a": a, "beta": x[5]}
        return {"c": o + x[0] * e1 + x[1] * e2 + x[2] * a0, "a": a, "R": x[5], "r": x[6]}

    x = {"cylinder": [0.2, -0.1, 0.3, 0.4, 2.0], "cone": [0.3, 0.2, -0.4, 0.15, -0.2, 0.6],
         "torus": [0.3, 0.2, -0.4, 0.15, -0.2, 4.0, 1.2]}[kind]  # fmt: skip
    x = np.array(x)
    shifts, k = {"cylinder": ((e1, e2), 0), "cone": ((a0, e1, e2), 3),
                 "torus": ((e1, e2, a0), 3)}[kind]  # fmt: skip
    J = _jacobian(kind, build(x), P, shifts, (e1, e2, a0, x[k], x[k + 1]))
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = 1e-6
        num = (F.residuals(kind, build(x + d), P) - F.residuals(kind, build(x - d), P)) / 2e-6
        assert np.allclose(J[:, i], num, atol=1e-7)
