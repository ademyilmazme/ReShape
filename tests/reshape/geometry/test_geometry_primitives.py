# ruff: noqa: PT018, PT011
"""Closed-form analytic surfaces, the free refit and the snap (VS3)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.primitives import (
    COND_MAX,
    AnalyticFace,
    _shown,
    eval_primitive,
    fit_primitive,
    identifiability,
    invert_primitive,
    primitive_distance,
    primitive_project,
    primitive_uv,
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


@pytest.mark.parametrize("kind", ["cylinder", "cone", "sphere", "torus"])
def test_free_refit_finds_sizes_that_changed_a_lot(kind):
    """The nodes show them, so the sizes of the reference have no say."""
    prm = FRAMES[kind]
    P = _points(kind)
    u, v = invert_primitive(kind, prm, P)
    sizes = {k: 1.1 * prm[k] for k in ("R", "r", "alpha") if k in prm}
    fit = fit_primitive(kind, prm, P, eval_primitive(kind, prm | sizes, u, v) - P)
    assert fit.converged and not fit.held
    assert fit.max_error < 1e-9
    if kind == "cone":
        del sizes["R"]  # measured where the origin went
    assert {k: fit.refit[k] for k in sizes} == pytest.approx(sizes, abs=1e-9)


def test_a_radius_the_nodes_do_not_show_stays_as_it_was():
    """Two rows of nodes 27 degrees apart: a cylinder of any radius fits them. The free fit went
    from 1.27 to 0.30 mm on SimJEB 345, with the same misfit."""
    prm = {**FRAMES["cylinder"], "R": 1.27}
    u, v = np.meshgrid(np.radians([0.0, 27.0]), np.linspace(0, 6, 8))
    P = eval_primitive("cylinder", prm, u.ravel(), v.ravel())
    rng = np.random.default_rng(3)
    turned = np.cross([0.004, -0.002, 0.003], P) + [0.1, 0.0, -0.05]
    fit = fit_primitive("cylinder", prm, P, turned + rng.normal(0, 2e-4, P.shape))
    assert fit.converged and fit.held
    assert fit.refit["R"] == pytest.approx(1.27, rel=0.01)
    assert fit.max_error < 1e-3
    assert fit.cond < 100  # of what the nodes do determine


def test_whether_a_size_is_shown_does_not_hang_on_the_last_bits():
    """Four rows of nodes on two degrees of a fillet, with noise. A second free fit from the tied
    one ended at once or went away, as the sums were rounded: with the nodes in another order the
    radius was held or it was not."""
    prm = {**FRAMES["cylinder"], "R": 3.0}
    u, v = np.meshgrid(np.radians(45 + 2 * np.linspace(-0.5, 0.5, 4)), np.linspace(0, 9.6, 30))
    P = eval_primitive("cylinder", prm, u.ravel(), v.ravel())
    U = np.random.default_rng(4).normal(0.0, 0.001, P.shape)
    for seed in range(8):
        i = np.random.default_rng(seed).permutation(len(P))
        fit = fit_primitive("cylinder", prm, P[i], U[i])
        assert fit.converged and fit.held
        assert fit.refit["R"] == pytest.approx(3.0, rel=1e-3)
        assert fit.cond < COND_MAX


@pytest.mark.parametrize(("width_deg", "noise", "shown"), [(90, 1e-3, True), (12, 5e-3, False),
                                                          (2, 1e-6, False)])  # fmt: skip
def test_a_size_is_shown_where_the_next_step_of_a_free_fit_leaves_it(width_deg, noise, shown):
    """A quarter of a cylinder shows its radius through noise. On 12 degrees the parameters are
    identifiable, but the noise moves the radius; on 2 degrees they are not."""
    prm = {**FRAMES["cylinder"], "R": 3.0}
    u, v = np.meshgrid(np.radians(np.linspace(0, width_deg, 6)), np.linspace(0, 9.6, 30))
    P = eval_primitive("cylinder", prm, u.ravel(), v.ravel())
    P = P + np.random.default_rng(1).normal(0.0, noise, P.shape)
    th = {"c": prm["O"], "a": prm["z"], "R": 3.0}
    assert (identifiability("cylinder", th, P, 9.6) > COND_MAX) == (width_deg == 2)
    assert _shown("cylinder", th, P, 9.6, np.array([0.002 * 3.0])) == shown


def test_sizes_that_only_the_fit_could_tell_apart_are_held():
    """One row of nodes round the tube of a torus: its major radius can be anything. The free fit
    leaves it alone, and yet nothing says that it is right."""
    v = np.linspace(-1.2, 1.2, 40)
    prm = FRAMES["torus"]
    P = eval_primitive("torus", prm, np.r_[0 * v, 0 * v + 1e-4], np.r_[v, v])
    fit = fit_primitive("torus", prm, P, np.zeros_like(P))
    assert fit.converged and fit.held
    assert (fit.refit["R"], fit.refit["r"]) == pytest.approx((9.0, 2.0), abs=1e-6)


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
