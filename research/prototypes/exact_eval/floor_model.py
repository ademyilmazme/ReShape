"""How ``rsbench.tolerances.floor`` should treat measurement resolution with exact queries.

With exact queries the *evaluation* contributes only rounding-level resolution, so the
``measurement`` term of the floor must come from three explicit sources instead of the
tessellation deflection:

1. numerical resolution of the exact query: ``k * eps64 * max|x|`` (``k`` ~ 1 measured; 8 used, see
   ``numerics.floor_vs_offset``), plus the kernel tolerance of the B-Rep (``BRep_Tool.Tolerance``,
   1e-7 mm by default);
2. for sampled maxima: the *gap* between the certified lower bound and the upper bound (not a
   floor, a per-measurement uncertainty: it decides the verdict, see ``verdict``);
3. the quadrature uncertainty of RMS values (difference of two densities).

The existing ``floor`` (quantisation + RSS of conditioning, input uncertainty, measurement) is
reused unchanged; only ``measurement_resolution_mm`` is supplied by ``exact_measurement``.
"""

from __future__ import annotations

import math

from rsbench.tolerances import FLOAT64_RELATIVE, InputCharacteristics, ToleranceTarget, floor


def exact_measurement(
    max_abs_coordinate_mm: float, k_eval: float = 8.0, shape_tolerance_mm: float = 1e-7
) -> float:
    """Resolution of an exact point-to-surface query (RSS of rounding and kernel tolerance)."""
    num = k_eval * FLOAT64_RELATIVE * max_abs_coordinate_mm
    return math.hypot(num, shape_tolerance_mm)


def characteristics(
    max_abs_coordinate_mm: float,
    diagonal_mm: float,
    *,
    coordinate_precision: str = "float64",
    k_eval: float = 8.0,
    shape_tolerance_mm: float = 1e-7,
    quadrature_uncertainty_mm: float = 0.0,
    input_uncertainty_mm: float = 0.0,
) -> InputCharacteristics:
    meas = math.hypot(
        exact_measurement(max_abs_coordinate_mm, k_eval, shape_tolerance_mm),
        quadrature_uncertainty_mm,
    )
    return InputCharacteristics(
        max_abs_coordinate_mm=max_abs_coordinate_mm,
        diagonal_mm=diagonal_mm,
        coordinate_precision=coordinate_precision,
        measurement_resolution_mm=meas,
        input_uncertainty_mm=input_uncertainty_mm,
    )


def verdict(
    lb_mm: float, ub_mm: float, target_mm: float, ch: InputCharacteristics, *, ub_rigorous: bool
) -> dict:
    """Verdict from a bracket ``lb <= true max <= ub`` (never reports below the floor).

    ``not_resolvable``  target below the floor of the input and the exact measurement;
    ``fail``            ``lb > target``: certain (a lower bound is an exact evaluation);
    ``pass``            ``ub <= target`` (``pass_heuristic`` when ``ub`` is not rigorous);
    ``inconclusive``    the target lies inside [lb, ub]: refine the sampling.
    """
    f = floor(ch).total_mm
    t = ToleranceTarget(absolute_mm=target_mm).value_mm(ch.diagonal_mm)
    if t < f:
        s = "not_resolvable"
    elif lb_mm > t:
        s = "fail"
    elif ub_mm <= t:
        s = "pass" if ub_rigorous else "pass_heuristic"
    else:
        s = "inconclusive"
    return {"status": s, "target_mm": t, "floor_mm": f, "lb_mm": lb_mm, "ub_mm": ub_mm}
