# ruff: noqa: PT018, PT011
"""``reshape.geometry.bspline``: known answers for basis, derivatives and exact refinement."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry import Patch, clamp_and_elevate, insert_knots, is_clamped, refine_to_spans
from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import project_points


def _patch(rational: bool = True, seed: int = 0) -> Patch:
    rng = np.random.default_rng(seed)
    nu, nv, p, q = 6, 5, 3, 2
    uk = np.r_[[0.0] * 4, 0.3, 0.55, [1.0] * 4]
    vk = np.r_[[-1.0] * 3, 0.2, 0.7, [2.0] * 3]
    g = np.stack(np.meshgrid(np.linspace(0, 30, nu), np.linspace(-10, 10, nv), indexing="ij"), -1)
    poles = np.concatenate([g, rng.normal(0, 3, (nu, nv, 1))], axis=2) + 100.0
    w = rng.uniform(0.6, 1.8, (nu, nv)) if rational else np.ones((nu, nv))
    return Patch(poles, w, uk, vk, p, q)


def _grid(patch: Patch, n: int = 13):
    u = np.linspace(*patch.u_range, n)
    v = np.linspace(*patch.v_range, n)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return uu.ravel(), vv.ravel()


def test_rational_basis_is_a_partition_of_unity_and_nonnegative():
    p = _patch()
    cols, r, ru, rv = p.basis(*_grid(p), deriv=1)
    assert np.abs(r.sum(axis=1) - 1.0).max() < 1e-14 and r.min() >= -1e-15
    assert np.abs(ru.sum(axis=1)).max() < 1e-12 and np.abs(rv.sum(axis=1)).max() < 1e-12
    assert cols.min() >= 0 and cols.max() < p.n_poles


def test_derivatives_match_central_differences():
    p = _patch()
    u, v = _grid(p, 9)
    sel = (u > 0.01) & (u < 0.99) & (v > -0.99) & (v < 1.99)
    u, v = u[sel], v[sel]
    _, su, sv = p.derivatives(u, v)
    h = 1e-6
    fu = (p.evaluate(u + h, v) - p.evaluate(u - h, v)) / (2 * h)
    fv = (p.evaluate(u, v + h) - p.evaluate(u, v - h)) / (2 * h)
    assert np.abs(su - fu).max() < 1e-5 * np.abs(su).max()
    assert np.abs(sv - fv).max() < 1e-5 * np.abs(sv).max()


def test_design_rows_reproduce_evaluation():
    p = _patch()
    u, v = _grid(p, 7)
    rows, cols, (vals,) = p.design_coo(u, v)
    A = np.zeros((len(u), p.n_poles))
    np.add.at(A, (rows, cols), vals)
    assert np.abs(A @ p.poles.reshape(-1, 3) - p.evaluate(u, v)).max() < 1e-12


@pytest.mark.parametrize("rational", [False, True])
def test_knot_insertion_preserves_the_surface_to_1e_12(rational):
    p = _patch(rational)
    q = insert_knots(p, u_new=[0.1, 0.3, 0.8], v_new=[0.0, 1.5])
    assert q.nu == p.nu + 3 and q.nv == p.nv + 2
    u, v = _grid(p, 21)
    assert np.abs(q.evaluate(u, v) - p.evaluate(u, v)).max() < 1e-12


def test_refine_to_spans_reaches_the_target_exactly():
    p = _patch()
    q = refine_to_spans(p, 9, 7)
    assert q.spans[0] >= 9 and q.spans[1] >= 7
    u, v = _grid(p, 17)
    assert np.abs(q.evaluate(u, v) - p.evaluate(u, v)).max() < 1e-12


def test_degree_elevation_to_3_preserves_the_surface():
    p = _patch()
    q = clamp_and_elevate(p, 3)
    assert (q.p, q.q) == (3, 3) and is_clamped(q.uknots, 3) and is_clamped(q.vknots, 3)
    u, v = _grid(p, 21)
    assert np.abs(q.evaluate(u, v) - p.evaluate(u, v)).max() < 1e-12


def test_unclamped_periodic_unrolled_form_is_clamped_on_the_same_domain():
    # unrolled periodic quadratic circle-like ring (OCC SetUNotPeriodic form: end multiplicity 1)
    a = 2 * np.pi / 3
    uk = np.array([-a, 0, 0, a, a, 2 * a, 2 * a, 3 * a, 3 * a, 4 * a])
    ang = np.linspace(-a, 4 * a, 7)
    ring = np.stack([10 * np.cos(ang), 10 * np.sin(ang), np.zeros(7)], -1)
    poles = np.stack([ring, ring + [0, 0, 5.0]], axis=1)
    p = Patch(poles, np.ones((7, 2)), uk, np.array([0, 0, 1, 1.0]), 2, 1)
    assert not is_clamped(p.uknots, 2)
    q = clamp_and_elevate(p, 3)
    assert q.u_range == pytest.approx(p.u_range) and is_clamped(q.uknots, 3)
    u, v = _grid(p, 25)
    assert np.abs(q.evaluate(u, v) - p.evaluate(u, v)).max() < 1e-12


def test_invalid_patches_are_rejected():
    p = _patch()
    with pytest.raises(ValueError):
        Patch(p.poles, -p.weights, p.uknots, p.vknots, p.p, p.q)
    with pytest.raises(ValueError):
        Patch(p.poles, p.weights, p.uknots[:-1], p.vknots, p.p, p.q)


def test_derivatives_above_the_degree_are_zero():
    from reshape.geometry.bspline import basis_ders

    knots = np.r_[0.0, 0.0, 0.3, 0.5, 1.0, 1.0]
    x = np.r_[np.linspace(0.0, 1.0, 11), knots]
    _, d = basis_ders(x, knots, 1, 3)
    assert d.shape == (4, 2, len(x)) and not d[2:].any()
    _, d1 = basis_ders(x, knots, 1, 1)
    assert np.array_equal(d[:2], d1)


def test_a_knot_far_from_the_origin_is_identified_up_to_rounding():
    """Inserting a value a few ulp off an existing knot of a face far from the parameter
    origin raises that knot's multiplicity; it does not open a span of rounding size."""
    p = _patch(seed=2)
    shift = 1.0e3
    far = Patch(p.poles, p.weights, p.uknots + shift, p.vknots, p.p, p.q)
    x = far.uknots[4] + 2 * np.spacing(far.uknots[4])  # the knot 0.3 + 1e3, two ulp off
    q = insert_knots(far, u_new=[x])
    vals, counts = np.unique(q.uknots, return_counts=True)
    assert np.diff(vals).min() > 0.1 and counts[vals == far.uknots[4]] == 2
    u, v = _grid(far, 21)
    assert np.abs(q.evaluate(u, v) - far.evaluate(u, v)).max() < 1e-9
    assert is_clamped(np.r_[[shift] * 3, shift + 4 * np.spacing(shift), 1.5e3, [2e3] * 4], 3)


def test_a_foot_point_is_never_farther_than_its_start():
    """Where ``S_u`` nearly vanishes an undamped step overshoots by many times the distance
    (SimJEB 473, face 22: 0.505 mm reported 0.038 mm from the surface)."""
    x = np.r_[0.0, 1e-4, 2.0, 9.0, 20.0, 30.0]  # |S_u| -> 0 at u = 0
    y = np.linspace(-54.0, 54.0, 4)
    poles = np.stack([np.broadcast_to(x[:, None], (6, 4)), np.broadcast_to(y, (6, 4)),
                      np.broadcast_to(0.02 * x[:, None] ** 2, (6, 4))], axis=-1)  # fmt: skip
    patch = Patch(poles, np.ones((6, 4)), np.r_[[0.0] * 4, 0.3, 0.6, [1.0] * 4],
                  np.r_[[0.0] * 4, [1.0] * 4], 3, 3)  # fmt: skip
    rng = np.random.default_rng(3)
    uv = np.c_[rng.choice([0.0, 1e-3, 0.02, 0.4], 400), rng.uniform(0, 1, 400)]
    X = patch.evaluate(uv[:, 0], uv[:, 1]) + rng.normal(0, 0.03, (400, 3))
    start = np.linalg.norm(patch.evaluate(uv[:, 0], uv[:, 1]) - X, axis=1)
    foot, dist = project_points(patch, X, uv)
    assert np.all(dist <= start + 1e-12)  # two ways to evaluate the same point
    assert np.abs(np.linalg.norm(patch.evaluate(*foot.T) - X, axis=1) - dist).max() < 1e-12
    line = Curve(poles[:, 1], np.ones(6), patch.uknots, 3)
    t0 = uv[:, 0]
    Y = line.evaluate(t0) + rng.normal(0, 0.03, (400, 3))
    t, d = line.project(Y, t0)
    assert np.all(d <= np.linalg.norm(line.evaluate(t0) - Y, axis=1))
    assert np.abs(np.linalg.norm(line.evaluate(t) - Y, axis=1) - d).max() < 1e-12
