# ruff: noqa: PT018, PT011
"""Closed-form analytic surfaces, the free refit and the snap (VS3)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.primitives import (
    COND_MAX,
    AnalyticFace,
    eval_primitive,
    fit_primitive,
    invert_primitive,
    primitive_distance,
    primitive_project,
    primitive_uv,
    snap_to_primitives,
)

Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])
FRAMES = {
    "plane": {"O": np.array([1.0, 2.0, 3.0]), "z": Z, "x": X},
    "cylinder": {"O": np.array([0.0, 0.0, 0.0]), "z": Z, "x": X, "R": 8.0},
    "cone": {"O": np.array([0.0, 0.0, 0.0]), "z": Z, "x": X, "R": 5.0, "alpha": 0.3},
    "sphere": {"O": np.array([1.0, -1.0, 2.0]), "z": Z, "x": X, "R": 6.0},
    "torus": {"O": np.array([0.0, 0.0, 0.0]), "z": Z, "x": X, "R": 9.0, "r": 2.0},
}


def _points(kind: str, n: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.2, 2 * np.pi - 0.2, n)
    v = rng.uniform(-0.8, 0.8, n) if kind in ("sphere", "torus") else rng.uniform(1.0, 9.0, n)
    if kind == "plane":
        u, v = rng.uniform(-8, 8, n), rng.uniform(-8, 8, n)
    return eval_primitive(kind, FRAMES[kind], u, v)


@pytest.mark.parametrize("kind", sorted(FRAMES))
def test_distance_projection_and_inversion_are_consistent(kind):
    prm = FRAMES[kind]
    P = _points(kind)
    assert np.abs(primitive_distance(kind, prm, P)).max() < 1e-12
    Q = P + 0.01 * np.array([0.3, -0.2, 0.5])
    S = primitive_project(kind, prm, Q)
    assert np.abs(primitive_distance(kind, prm, S)).max() < 1e-12
    u, v = invert_primitive(kind, prm, P)
    assert np.abs(eval_primitive(kind, prm, u, v) - P).max() < 1e-12
    uv = primitive_uv(kind, prm, P)
    assert np.abs(eval_primitive(kind, prm, uv[:, 0], uv[:, 1]) - P).max() < 1e-12


@pytest.mark.parametrize("kind", sorted(FRAMES))
def test_free_refit_recovers_a_moved_and_resized_primitive(kind):
    """A rigid shift: the refit is free (not tied to the nominal parameters)."""
    prm = FRAMES[kind]
    P = _points(kind)
    shift = np.array([0.02, -0.03, 0.01])
    Y = P + shift
    fit = fit_primitive(kind, prm, P, Y - P)
    assert fit is not None and fit.converged
    assert fit.max_error < 1e-9 and fit.cond < COND_MAX
    assert np.abs(primitive_distance(kind, fit.refit, Y)).max() < 1e-9


def test_refit_of_a_bent_cylinder_has_a_large_residual():
    P = _points("cylinder", 200)
    U = np.zeros_like(P)
    U[:, 0] = 0.1 * ((P[:, 2] - 5.0) / 4.0) ** 2
    fit = fit_primitive("cylinder", FRAMES["cylinder"], P, U)
    assert fit is not None and fit.max_error > 0.02


def test_collinear_nodes_do_not_determine_a_plane():
    t = np.linspace(0, 5, 20)
    P = np.c_[t, 2 * t, np.zeros_like(t)] + FRAMES["plane"]["O"]
    fit = fit_primitive("plane", FRAMES["plane"], P, np.zeros_like(P))
    assert fit is not None and fit.cond > COND_MAX


def test_too_few_nodes_give_no_fit():
    P = _points("torus", 5)
    assert fit_primitive("torus", FRAMES["torus"], P, np.zeros_like(P)) is None


def test_material_map_carries_local_coordinates_to_the_refit():
    prm = FRAMES["cylinder"]
    P = _points("cylinder", 80)
    shift = np.array([0.05, 0.0, 0.0])
    fit = fit_primitive("cylinder", prm, P, np.tile(shift, (len(P), 1)))
    af = AnalyticFace("cylinder", prm, fit.refit)
    Q = af.map_points(P)
    assert np.abs(af.distance(Q)).max() < 1e-9
    assert np.abs(Q - (P + shift)).max() < 1e-6  # a pure shift moves every material point


def test_snap_puts_points_on_the_intersection_of_two_surfaces():
    cyl, pl = FRAMES["cylinder"], {"O": np.array([0.0, 0.0, 4.0]), "z": Z, "x": X}
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    Q = np.c_[8.003 * np.cos(th), 8.003 * np.sin(th), 4.002 * np.ones_like(th)]
    S = snap_to_primitives(Q, [("cylinder", cyl), ("plane", pl)])
    assert np.abs(primitive_distance("cylinder", cyl, S)).max() < 1e-9
    assert np.abs(primitive_distance("plane", pl, S)).max() < 1e-9
    assert np.abs(S - Q).max() < 0.005
