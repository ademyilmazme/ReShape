"""Mode 3 self-validation against the input nodal field (architecture 09 s2, 4; criterion S7).

The nodal field is the *only* definition of the target, so only quantities at the nodes are
measured. Both are exact evaluations at the nodes:

(a) data misfit ``|P(X_i) - (X_i + U_i)|`` with ``P`` the predicted material point. For the
    affine path ``P`` is the transform that was applied, so this is exact at the nodes;
    training and held-out nodes are reported separately;
(b) distance from each displaced node ``X_i + U_i`` to the result surface by the exact B-Rep
    engine (``BRepDistance``: projection, trim test, boundary edges; no tessellation).

**Between the nodes the target geometry is not defined by the input, so no geometric claim is
made there.** The accuracy verdict is a statement about the measured nodes only.

Volume and area of reference and result are reported with the integrator precision used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.tolerance import TIERS_MM, Measurement, ToleranceContext, Verdict, judge
from ..kernel import BRepDistance, ShapeHandle, area_precision, volume_precision

NO_CLAIM_STATEMENT = (
    "The nodal field is the only definition of the target. Both measurements are exact at the "
    "listed nodes; between the nodes the target geometry is not defined by the input, so no "
    "geometric claim is made there."
)
MASS_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class DeviationReport:
    misfit_train: Measurement
    misfit_holdout: Measurement | None
    surface_distance: Measurement
    combined: Measurement
    verdict: Verdict  # at the target
    tier_verdicts: dict[str, Verdict]
    mass: dict[str, Any]
    n_nodes: int
    n_distance_nodes: int

    def to_dict(self) -> dict[str, Any]:
        def m(x: Measurement | None) -> dict[str, Any] | None:
            if x is None:
                return None
            ub = x.upper_mm if np.isfinite(x.upper_mm) else "inf"
            return {"lower_mm": x.lower_mm, "upper_mm": ub, "basis": x.basis,
                    "method": x.method, "n_samples": x.n_samples}  # fmt: skip

        return {
            "statement": NO_CLAIM_STATEMENT,
            "nodal_misfit_training": m(self.misfit_train),
            "nodal_misfit_heldout": m(self.misfit_holdout),
            "node_to_result_surface_distance": m(self.surface_distance),
            "combined_max_error": m(self.combined),
            "verdict_at_target": self.verdict.value,
            "tier_verdicts": {k: v.value for k, v in self.tier_verdicts.items()},
            "volume_area": self.mass,
            "n_nodes": self.n_nodes,
            "n_distance_nodes": self.n_distance_nodes,
        }


def _exact_max(d: np.ndarray, method: str, *, complete: bool = True) -> Measurement:
    mx = float(d.max()) if len(d) else 0.0
    return Measurement(mx, mx if complete else float("inf"), "exact", method, len(d))


def mass_report(reference: ShapeHandle, result: ShapeHandle, det: float | None) -> dict[str, Any]:
    v0, v1 = volume_precision(reference, MASS_EPS), volume_precision(result, MASS_EPS)
    a0, a1 = area_precision(reference, MASS_EPS), area_precision(result, MASS_EPS)
    out: dict[str, Any] = {
        "integrator_eps_relative": MASS_EPS,
        "volume_reference_mm3": v0.value,
        "volume_result_mm3": v1.value,
        "volume_rel_change": v1.value / v0.value - 1.0,
        "area_reference_mm2": a0.value,
        "area_result_mm2": a1.value,
        "area_rel_change": a1.value / a0.value - 1.0,
        "error_estimate_returned_volume": v1.error_estimate,
        "error_estimate_returned_area": a1.error_estimate,
        "note": "error estimates are upper limits returned by the integrator, not measured errors",
    }
    if det is not None:
        out["expected_volume_ratio_det_A"] = det
        out["volume_ratio_minus_det"] = v1.value / v0.value - det
    return out


def measure_deviation(
    result: ShapeHandle,
    reference: ShapeHandle,
    X: np.ndarray,
    U: np.ndarray,
    predicted: np.ndarray,
    holdout: np.ndarray,
    tolerance: ToleranceContext,
    *,
    max_distance_nodes: int = 100_000,
    seed: int = 0,
    det_a: float | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> DeviationReport:
    """Measure the result against the nodal field.

    ``predicted`` is ``P(X)`` (the applied transform at the nodes). When more than
    ``max_distance_nodes`` nodes exist the surface distance is evaluated on a seeded subset;
    its maximum is then only a lower bound of the maximum over all nodes (UB = inf).
    """
    X, U = np.asarray(X, float), np.asarray(U, float)
    target = X + U
    miss = np.linalg.norm(np.asarray(predicted, float) - target, axis=1)
    mf_train = _exact_max(miss[~holdout], "nodal data misfit |P(X)-(X+U)|, training nodes")
    mf_hold = (
        _exact_max(miss[holdout], "nodal data misfit |P(X)-(X+U)|, held-out nodes")
        if holdout.any()
        else None
    )
    n = len(X)
    if n > max_distance_nodes:
        sel = np.sort(np.random.default_rng(seed).choice(n, max_distance_nodes, replace=False))
    else:
        sel = np.arange(n)
    dist = BRepDistance(result).distance(target[sel], cancel_check=cancel_check).distance
    sd = _exact_max(
        dist, "distance of X+U to the result surface (exact B-Rep projection)",
        complete=len(sel) == n,
    )  # fmt: skip
    lo = max(mf_train.lower_mm, mf_hold.lower_mm if mf_hold else 0.0, sd.lower_mm)
    hi = max(mf_train.upper_mm, mf_hold.upper_mm if mf_hold else 0.0, sd.upper_mm)
    combined = Measurement(
        lo, hi, "exact", "max of nodal misfit and node-to-surface distance (exact at the nodes)", n
    )
    verdict = judge(combined, tolerance.target_mm, tolerance.floor_mm)
    tiers = {k: judge(combined, mm, tolerance.floor_mm) for k, mm in TIERS_MM.items()}
    return DeviationReport(
        mf_train, mf_hold, sd, combined, verdict, tiers, mass_report(reference, result, det_a),
        n, len(sel),
    )  # fmt: skip
