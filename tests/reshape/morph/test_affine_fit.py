# ruff: noqa: PT018, PT011
"""Rigid and similarity fits of a nodal field and the model selection (VS1)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.morph import assess_affine, split_holdout


def _rotation(axis, angle):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


@pytest.fixture
def cloud():
    return np.random.default_rng(3).uniform(-30, 30, (200, 3))


def _field(X, R, s, t):
    return s * X @ R.T + t - X  # U = Y - X


def test_rigid_motion_is_recovered_to_rounding(cloud):
    R, t = _rotation((1, 2, 3), 0.3), np.array([4.0, -1.0, 2.5])
    a = assess_affine(cloud, _field(cloud, R, 1.0, t), 0.005)
    assert a.is_affine and a.selected.model == "rigid"
    assert np.allclose(a.selected.rotation, R, atol=1e-12)
    assert np.allclose(a.selected.translation, t, atol=1e-10)
    assert a.selected.stats.max_all_mm < 1e-10


def test_uniform_expansion_and_contraction_select_similarity(cloud):
    for s in (1.02, 0.98):
        R, t = _rotation((0, 0, 1), 0.1), np.array([1.0, 2.0, 3.0])
        a = assess_affine(cloud, _field(cloud, R, s, t), 0.005)
        assert a.selected.model == "similarity" and a.selected.scale == pytest.approx(s, abs=1e-12)
        assert a.fits["rigid"].stats.max_all_mm > 0.005  # the simpler model was tried and failed


def test_simplest_model_within_the_budget_wins(cloud):
    U = _field(
        cloud, np.eye(3), 1.0 + 1e-6, np.zeros(3)
    )  # a sliver of scale, within a loose budget
    a = assess_affine(cloud, U, 0.05)
    assert a.selected.model == "rigid" and a.fits["similarity"].stats.max_all_mm < 1e-8


def test_non_affine_field_is_reported_not_raised(cloud):
    U = np.zeros_like(cloud)
    U[:, 0] = 0.01 * (cloud[:, 2] / 30) ** 2  # parabolic bending
    a = assess_affine(cloud, U, 0.005)
    assert not a.is_affine and a.selected is None and a.identifiable
    d = a.to_dict()
    assert d["fits"]["similarity"]["residuals"]["max_all_mm"] > 0.0005
    assert set(d["fits"]) == {"rigid", "similarity"}


def test_collinear_nodes_are_not_identifiable():
    X = np.column_stack([np.linspace(0, 10, 20), np.zeros(20), np.zeros(20)])
    a = assess_affine(X, np.full_like(X, 0.1), 0.005)
    assert not a.is_affine and not a.identifiable and "collinear" in a.note


def test_holdout_is_seeded_and_keeps_a_training_set():
    m1, m2 = split_holdout(100, 0.1, 7), split_holdout(100, 0.1, 7)
    assert (m1 == m2).all() and m1.sum() == 10
    assert split_holdout(8, 0.2, 0).sum() == 0  # fewer than 8 training nodes would remain


def test_heldout_residual_is_reported_separately_and_inputs_are_untouched(cloud):
    U = _field(cloud, _rotation((0, 1, 0), 0.2), 1.0, np.array([0.0, 1.0, 0.0]))
    X0, U0 = cloud.copy(), U.copy()
    a = assess_affine(cloud, U, 0.005, holdout_fraction=0.2, seed=1)
    st = a.selected.stats
    assert st.n_holdout == 40 and st.n_train == 160 and st.max_holdout_mm < 1e-9
    assert (cloud == X0).all() and (U == U0).all()  # never modified, never reversed


def test_far_from_origin_coordinates_are_conditioned(cloud):
    X = cloud + [1e5, -2e5, 5e4]
    R, t = _rotation((1, 1, 0), 0.05), np.array([0.3, 0.1, -0.2])
    a = assess_affine(X, _field(X, R, 1.0, t), 0.005)
    assert a.selected.model == "rigid" and a.selected.stats.max_all_mm < 1e-7
