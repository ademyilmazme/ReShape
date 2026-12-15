"""Fast tests of the Phase 2 fitting prototypes (E4, E5, E6)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fitting import constraints as C
from fitting import fillet as FL
from fitting import fit as F
from fitting import geom as G


def _patch(kind, params, seed=0):
    rng = np.random.default_rng(seed)
    p = G.transform_patch(
        G.make_patch(kind, params, 0.02, 0.1), G.random_rotation(rng), np.array([5.0, -3, 2])
    )
    return p, G.vertex_normals(p["vertices"], p["triangles"])


@pytest.mark.parametrize("method", ["faithful", "odf"])
def test_cylinder_fit_recovers_exact_parameters(method):
    p, n = _patch("cylinder", dict(R=10, sweep=45, length=20))
    f = F.fit_surface("cylinder", method, p["vertices"], n)
    assert f.max_abs < 1e-9
    assert f.geom["R"] == pytest.approx(10.0, abs=1e-8)
    assert G.axis_angle_deg(f.geom["a"], p["geometry"]["a"]) < 1e-6


@pytest.mark.parametrize("method", ["faithful", "odf"])
def test_cone_fit_small_half_angle(method):
    p, n = _patch("cone", dict(R0=10, half_angle=2, sweep=60, length=20))
    f = F.fit_surface("cone", method, p["vertices"], n)
    assert f.max_abs < 1e-8
    assert math.degrees(f.geom["beta"]) == pytest.approx(2.0, abs=1e-5)


def test_pratt_sphere_exact():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((200, 3))
    pts = np.array([1.0, 2, 3]) + 4.0 * d / np.linalg.norm(d, axis=1, keepdims=True)
    c, r = F.pratt(pts)
    assert r == pytest.approx(4.0)
    assert np.allclose(c, [1, 2, 3])


def test_information_criteria_formulas():
    assert F.g_aic(1.0, 10, 5, 0.1) == pytest.approx(1.0 + 2 * (20 + 5) * 0.01)
    assert F.g_mdl(1.0, 10, 5, 0.1, 1.0) == pytest.approx(1.0 - 25 * 0.01 * math.log(0.01))


def test_simplest_rule_prefers_plane_within_tolerance():
    p, n = _patch("cylinder", dict(R=10, sweep=5, length=20))
    fits = {k: F.fit_surface(k, "odf", p["vertices"], n) for k in ("plane", "cylinder")}
    assert F.select_simplest(fits, 0.02) == "plane"  # sag of a 5 degree patch is ~0.01 mm
    assert F.select_simplest(fits, 1e-4) == "cylinder"


def test_maxball_exact_for_plane_plane_vertices():
    # ball between two planes with interior angle 90 deg, R = 2: vertices on the fillet arc
    r = 2.0
    th = np.linspace(0.3, 1.27, 4)
    centre = np.array([r, r, 0.0])
    b = centre + r * np.c_[-np.cos(th), -np.sin(th), np.zeros_like(th)]
    u1, u2 = np.array([0, 1.0, 0]), np.array([1.0, 0, 0])  # ball-side normals of y=0, x=0
    est, keep, _, _ = FL.maxball_planes(b, u1, 0.0, u2, 0.0, 10.0)
    assert keep.any()
    assert np.allclose(est[keep], r)


def test_one_facet_fillet_eq6_bias_and_tangent_line_exact():
    case = FL.make_case_plane_plane(90, 2.0, 1)
    est = FL.prepare_estimation(case)
    out = FL.estimate_plane_plane(est, True, 10.0, 1e-6)
    assert out["maxball"] is None  # no interior vertex on a 1-facet fillet
    assert out["tangent_line"] == pytest.approx(2.0, abs=1e-9)
    assert out["eq6"] == pytest.approx(2.0 * (1 + math.cos(math.radians(45))), rel=1e-6)


def test_constraint_acceptance_perpendicular_planes():
    rng = np.random.default_rng(0)
    ok = C.evaluate_constraint("perp", *C.build_pair("perp", 30.0, 0.0, rng))
    bad = C.evaluate_constraint("perp", *C.build_pair("perp", 30.0, 0.3, rng))
    assert C.stat_accept(ok, 0.01)
    assert not C.stat_accept(bad, 0.01)
    assert C.fixed_accept("perp", ok, 0.05)
    assert not C.fixed_accept("perp", bad, 0.05)
    assert bad["max_shift"] > 0.01
