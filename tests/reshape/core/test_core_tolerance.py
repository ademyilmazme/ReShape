# ruff: noqa: PT018, PT011
"""Tolerance spec, floor, measurement brackets and the four-valued verdict (07 section 2)."""

from __future__ import annotations

import math

import pytest
from rsbench import tolerances as rs

from reshape.core.tolerance import (
    EPS32,
    EPS64,
    TIERS_MM,
    ErrorBudget,
    InputCharacteristics,
    Measurement,
    ToleranceContext,
    ToleranceSpec,
    Verdict,
    floor,
    judge,
)


def test_tiers_are_the_five_pd3_targets():
    assert TIERS_MM == {
        "ultra": 0.001,
        "high": 0.005,
        "engineering": 0.010,
        "standard": 0.050,
        "coarse": 0.100,
    }
    for name, mm in TIERS_MM.items():
        spec = ToleranceSpec.tier(name)
        assert spec.value_mm(123.0) == mm and spec.name == name


def test_tier_aliases_and_unknown_tier():
    assert ToleranceSpec.tier("ultra_precision").absolute_mm == 0.001
    with pytest.raises(ValueError, match="unknown tolerance tier"):
        ToleranceSpec.tier("sloppy")


def test_spec_absolute_relative_combine():
    both = ToleranceSpec(absolute_mm=0.05, relative=1e-3)
    assert both.value_mm(100.0) == pytest.approx(0.05)  # relative 0.1 mm: stricter is 0.05
    assert both.value_mm(10.0) == pytest.approx(0.01)  # relative 0.01 mm is stricter
    looser = ToleranceSpec(absolute_mm=0.05, relative=1e-3, combine="looser")
    assert looser.value_mm(100.0) == pytest.approx(0.1)
    assert ToleranceSpec(relative=1e-4).value_mm(200.0) == pytest.approx(0.02)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"absolute_mm": 0.0},
        {"absolute_mm": -1.0},
        {"relative": math.nan},
        {"absolute_mm": 1.0, "combine": "average"},
    ],  # fmt: skip
)
def test_spec_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        ToleranceSpec(**kwargs)


def test_floor_exact_measurement_term():
    ch = InputCharacteristics(
        max_abs_coordinate_mm=500.0, diagonal_mm=800.0, shape_tolerance_mm=1e-7
    )
    f = floor(ch)
    r_meas = math.hypot(8 * EPS64 * 500.0, 1e-7)
    assert f.terms_mm["measurement"] == pytest.approx(r_meas)
    assert f.terms_mm["tessellation"] == 0.0
    expected = EPS64 * 500.0 + math.sqrt((1e3 * EPS64 * 800.0) ** 2 + r_meas**2)
    assert f.total_mm == pytest.approx(expected)


def test_floor_float32_far_from_origin_cannot_resolve_ultra():
    ch = InputCharacteristics(
        max_abs_coordinate_mm=50_000.0, diagonal_mm=100.0, coordinate_epsilon=EPS32
    )
    assert floor(ch).total_mm > TIERS_MM["ultra"]  # 50 m from the origin in float32 (07 section 2)
    near = InputCharacteristics(max_abs_coordinate_mm=100.0, diagonal_mm=100.0)
    assert floor(near).total_mm < 1e-6


@pytest.mark.parametrize("max_abs", [0.0, 10.0, 1e4])
@pytest.mark.parametrize("resolution", [0.0, 1e-4])
def test_sampled_floor_matches_rsbench_formula(max_abs, resolution):
    """Cross-test of the promoted copy against rsbench (same inputs, same formula)."""
    ch = InputCharacteristics(
        max_abs_coordinate_mm=max_abs,
        diagonal_mm=250.0,
        input_uncertainty_mm=2e-4,
        tessellation_deflection_mm=3e-4,
    )
    rs_ch = rs.InputCharacteristics(
        max_abs_coordinate_mm=max_abs,
        diagonal_mm=250.0,
        deflection_mm=3e-4,
        input_uncertainty_mm=2e-4,
        measurement_resolution_mm=resolution,
    )
    ours = floor(ch, method="sampled", measurement_resolution_mm=resolution).total_mm
    assert ours == pytest.approx(rs.floor(rs_ch, between_vertices=True).total_mm, rel=1e-12)


def test_floor_rejects_bad_method_and_inputs():
    ch = InputCharacteristics(1.0, 1.0)
    with pytest.raises(ValueError):
        floor(ch, method="guess")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InputCharacteristics(-1.0, 1.0)


def test_measurement_validation_and_exact_constructor():
    m = Measurement.exact(0.003, "brep_projection", 100)
    assert (m.lower_mm, m.upper_mm, m.basis) == (0.003, 0.003, "exact")
    with pytest.raises(ValueError):
        Measurement(0.2, 0.1, "exact", "x", 1)
    with pytest.raises(ValueError):
        Measurement(0.0, 0.1, "guess", "x", 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Measurement(math.nan, 0.1, "exact", "x", 1)
    assert Measurement(0.0, math.inf, "estimated", "x", 5).upper_mm == math.inf


def test_judge_all_four_verdicts():
    tau, f = 0.010, 1e-6
    assert judge(Measurement(0.001, 0.004, "bounded", "m", 9), tau, f) is Verdict.PASS
    assert judge(Measurement(0.020, 0.030, "bounded", "m", 9), tau, f) is Verdict.FAIL
    assert judge(Measurement(0.005, 0.020, "bounded", "m", 9), tau, f) is Verdict.INCONCLUSIVE
    assert judge(Measurement.exact(0.001, "m"), 1e-9, f) is Verdict.NOT_RESOLVABLE


def test_judge_interval_boundaries():
    tau = 0.01
    assert judge(Measurement(0.0, tau, "exact", "m", 1), tau, 0.0) is Verdict.PASS  # UB == tau
    assert judge(Measurement(tau, tau * 2, "bounded", "m", 1), tau, 0.0) is Verdict.INCONCLUSIVE
    just_over = math.nextafter(tau, 1.0)
    assert judge(Measurement(just_over, just_over, "exact", "m", 1), tau, 0.0) is Verdict.FAIL
    # target == floor is resolvable
    assert judge(Measurement.exact(0.0, "m"), tau, tau) is Verdict.PASS


def test_judge_not_resolvable_has_precedence_over_fail():
    assert judge(Measurement.exact(1.0, "m"), 0.001, 0.01) is Verdict.NOT_RESOLVABLE


def test_judge_rejects_bad_target_and_floor():
    m = Measurement.exact(0.0, "m")
    with pytest.raises(ValueError):
        judge(m, 0.0, 0.0)
    with pytest.raises(ValueError):
        judge(m, 1.0, -1.0)


def test_error_budget_defaults_and_validation():
    b = ErrorBudget()
    assert (b.surface_share, b.edge_share, b.reserve_share) == (0.5, 0.25, 0.25)
    assert ErrorBudget(0.6, 0.3).reserve_share == pytest.approx(0.1)
    with pytest.raises(ValueError):
        ErrorBudget(0.8, 0.4)
    with pytest.raises(ValueError):
        ErrorBudget(0.0, 0.25)


def test_tolerance_context_from_spec():
    ch = InputCharacteristics(max_abs_coordinate_mm=30.0, diagonal_mm=54.0, shape_tolerance_mm=1e-7)
    tc = ToleranceContext.from_spec(ToleranceSpec.tier("engineering"), ch, ErrorBudget(0.5, 0.25))
    assert tc.target_mm == 0.010 and tc.resolvable and tc.floor_mm < 1e-6
    assert tc.surface_budget_mm == pytest.approx(0.005)
    assert tc.edge_budget_mm == pytest.approx(0.0025)
    assert tc.vertex_tol_mm >= 1e-7
    assert all(tc.resolvable_tiers().values())
    low = ToleranceContext.from_spec(ToleranceSpec(absolute_mm=1e-9), ch)
    assert not low.resolvable
    far = InputCharacteristics(
        max_abs_coordinate_mm=5e4, diagonal_mm=100.0, coordinate_epsilon=EPS32
    )
    tiers = ToleranceContext.from_spec(ToleranceSpec.tier("coarse"), far).resolvable_tiers()
    assert tiers["coarse"] and not tiers["ultra"]
