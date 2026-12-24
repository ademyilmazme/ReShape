"""Mode 3 self-validation against the input nodal field (architecture 09 s2, 4; criterion S7).

The nodal field is the *only* definition of the target, so only quantities at the nodes are
measured. Both are exact evaluations at the nodes:

(a) data misfit ``|P(X_i) - (X_i + U_i)|`` with ``P`` the predicted material point. For the
    affine path ``P`` is the transform that was applied; for the non-affine morph (VS2) ``P``
    is the result face surface evaluated at the node's fixed ``(u_i, v_i)`` (every face the node
    is associated with; the largest misfit counts). Both are exact at the nodes; training and
    held-out nodes are reported separately;
(b) distance from each displaced node ``X_i + U_i`` to the result surface by the exact B-Rep
    engine (``BRepDistance``: projection, trim test, boundary edges; no tessellation).

**Between the nodes the target geometry is not defined by the input, so no geometric claim is
made there.** The accuracy verdict is a statement about the measured nodes only.

Volume and area of reference and result are reported with the integrator precision used.
For the non-affine morph ``morph_consistency`` adds, per edge, the measured distance of the
edge's 3D curve from its adjacent faces (the tolerance the edge needs) and, across nominally G1
edges, the normal-angle jump at edge samples (exact at the samples, no claim between them).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.tolerance import TIERS_MM, Measurement, ToleranceContext, Verdict, judge
from ..kernel import (
    MASS_EPS,
    MASS_FINE_EPS,
    BRepDistance,
    ShapeHandle,
    area_precision,
    volume_precision,
)
from ..kernel.projection import edge_curve_deviation, normal_jump

NO_CLAIM_STATEMENT = (
    "The nodal field is the only definition of the target. Both measurements are exact at the "
    "listed nodes; between the nodes the target geometry is not defined by the input, so no "
    "geometric claim is made there."
)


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
    n_misfit_nodes: int = -1  # nodes with a predicted position (-1: all)
    n_unresolvable_nodes: int = 0  # excluded by the per-node floor (decision D1)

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
            "n_misfit_nodes": self.n_nodes if self.n_misfit_nodes < 0 else self.n_misfit_nodes,
            "n_unresolvable_nodes_excluded": self.n_unresolvable_nodes,
        }


def _exact_max(d: np.ndarray, method: str, *, complete: bool = True) -> Measurement:
    mx = float(d.max()) if len(d) else 0.0
    return Measurement(mx, mx if complete else float("inf"), "exact", method, len(d))


def mass_report(reference: ShapeHandle, result: ShapeHandle, det: float | None) -> dict[str, Any]:
    """Volume and area before and after; ``det``: the ratio of the volumes where it is known."""
    eps = MASS_EPS if det is None else MASS_FINE_EPS
    v0, v1 = volume_precision(reference, eps), volume_precision(result, eps)
    a0, a1 = area_precision(reference, eps), area_precision(result, eps)
    out: dict[str, Any] = {
        "integrator_eps_relative": eps,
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
    predicted: np.ndarray | None,
    holdout: np.ndarray,
    tolerance: ToleranceContext,
    *,
    max_distance_nodes: int = 100_000,
    seed: int = 0,
    det_a: float | None = None,
    cancel_check: Callable[[], None] | None = None,
    misfit: np.ndarray | None = None,
    misfit_method: str = "nodal data misfit |P(X)-(X+U)|",
    bounded: np.ndarray | None = None,
) -> DeviationReport:
    """Measure the result against the nodal field.

    ``predicted`` is ``P(X)`` (the applied transform at the nodes). When more than
    ``max_distance_nodes`` nodes exist the surface distance is evaluated on a seeded subset;
    its maximum is then only a lower bound of the maximum over all nodes (UB = inf).
    ``misfit`` (per node, NaN where no prediction exists, e.g. unassociated nodes) replaces
    ``|predicted - (X + U)|``. ``bounded`` (1.1) marks nodes whose misfit is the distance to a
    point of the result B-Rep, an upper bound of their node-to-surface distance: they enter the
    combined maximum through the misfit and are not projected again.
    """
    X, U = np.asarray(X, float), np.asarray(U, float)
    target = X + U
    if misfit is None:
        miss = np.linalg.norm(np.asarray(predicted, float) - target, axis=1)
    else:
        miss = np.asarray(misfit, float)
    n = len(X)
    keep = np.ones(n, bool)  # per-node floor (D1): nodes in loose entity zones are not judged
    keep[list(tolerance.unresolvable_nodes)] = False
    miss = np.where(keep, miss, np.nan)
    have = np.isfinite(miss)
    mf_train = _exact_max(miss[~holdout & have], f"{misfit_method}, training nodes")
    mf_hold = (
        _exact_max(miss[holdout & have], f"{misfit_method}, held-out nodes")
        if (holdout & have).any()
        else None
    )
    need = keep if bounded is None else keep & ~np.asarray(bounded, bool)
    judged = np.flatnonzero(need)
    if len(judged) > max_distance_nodes:
        sel = np.sort(np.random.default_rng(seed).choice(judged, max_distance_nodes, replace=False))
    else:
        sel = judged
    if len(sel):
        dist = BRepDistance(result).distance(target[sel], cancel_check=cancel_check).distance
    else:
        dist = np.zeros(0)
    how = "distance of X+U to the result surface (exact B-Rep projection)"
    if bounded is not None:
        how += (f"; {int((keep & ~need).sum())} nodes bounded by their misfit (distance to a "
                "point of the result face) are not projected")  # fmt: skip
    sd = _exact_max(dist, how, complete=len(sel) == len(judged))
    lo = max(mf_train.lower_mm, mf_hold.lower_mm if mf_hold else 0.0, sd.lower_mm)
    hi = max(mf_train.upper_mm, mf_hold.upper_mm if mf_hold else 0.0, sd.upper_mm)
    combined = Measurement(
        lo, hi, "exact", "max of nodal misfit and node-to-surface distance (exact at the nodes)", n
    )
    verdict = judge(combined, tolerance.target_mm, tolerance.floor_mm)
    tiers = {k: judge(combined, mm, tolerance.floor_for(mm)) for k, mm in TIERS_MM.items()}
    return DeviationReport(
        mf_train, mf_hold, sd, combined, verdict, tiers, mass_report(reference, result, det_a),
        n, len(sel), int(have.sum()), int((~keep).sum()),
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    """Edge consistency and G1 normal jumps of a morphed result (exact at the samples)."""

    edge_deviation_mm: dict[str, float]  # edge id -> max distance of the 3D curve from its faces
    normal_jump_deg: dict[str, float]  # nominally G1 edge id -> max normal angle at samples
    edge_budget_mm: float

    @property
    def edge_deviation_max_mm(self) -> float:
        return max(self.edge_deviation_mm.values(), default=0.0)

    @property
    def normal_jump_max_deg(self) -> float:
        vals = [v for v in self.normal_jump_deg.values() if np.isfinite(v)]
        return max(vals, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        worst = sorted(self.edge_deviation_mm.items(), key=lambda kv: (-round(kv[1], 12), kv[0]))[
            :10
        ]
        return {
            "edge_curve_to_face_distance": {
                "method": "ShapeAnalysis_Edge.CheckSameParameter at 23/47/101/257 points per "
                          "adjacent face (exact at the points, no claim between them)",
                "max_mm": self.edge_deviation_max_mm,
                "edge_budget_mm": self.edge_budget_mm,
                "n_edges": len(self.edge_deviation_mm),
                "worst_edges": dict(worst),
            },
            "g1_normal_jump": {
                "method": "angle between the outward normals of both faces at 25 edge samples "
                          "through the pcurves, on edges nominally G1 in the reference",
                "max_deg": self.normal_jump_max_deg,
                "per_edge_deg": dict(self.normal_jump_deg),
            },
        }  # fmt: skip


def morph_consistency(
    result: ShapeHandle, g1_edges: list[int], tolerance: ToleranceContext
) -> ConsistencyReport:
    """Per-edge curve-to-face distance and normal jumps across nominally G1 edges."""
    ids = result.index.edges
    dev = edge_curve_deviation(result)
    jump = normal_jump(result, sorted(g1_edges))
    return ConsistencyReport(
        {ids[e]: v for e, v in dev.items()},
        {ids[e]: v for e, v in jump.items()},
        tolerance.edge_budget_mm,
    )
