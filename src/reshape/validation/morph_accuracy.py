"""Accuracy of a CAD morph (Mode 3 non-affine): Gaun et al. 2014, Eq. (21), on the B-Rep.

The primary measure is Gaun's distance error: the distance of each displaced foot point
``d_k = S(u_k, v_k) + U_k`` (Eq. 28) to the morphed geometry, here the result B-Rep (exact
``BRepDistance``: projection, trim test, boundary edges). Gaun reports it on the fitting
nodes; it is reported here separately on the training and the held-out nodes, and the
accuracy verdict is judged on both (the held-out nodes measure the geometry between the
fitted nodes, which Gaun does not). Tangential sliding of the material parameter is not a
geometric error: Gaun states the fit residual ``d_k - C(u_k)`` is no error estimate (Sec. 2).

Reported, never judged:

- the distance of the displaced FE node ``X_k + U_k`` to the result (a sampled lower bound of
  its maximum): it differs from the primary measure by the node's offset from the reference
  CAD (an input property; the nodal check reports it);
- Gaun's fixed-parameter fitting residual ``|S'(u_k, v_k) - d_k|`` (contains the sliding).

Each maximum is exact: nodes are projected in decreasing order of their upper bound (the
distance to the result face's point at the node's fixed (u, v)) until no remaining bound can
exceed the largest measured distance (branch and bound); nodes with no bound are always
projected. Between the nodes the target geometry is not defined by the input, so no claim is
made there. Nodes in the tolerance zones of loose reference entities (decision D1) are not
judged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.tolerance import TIERS_MM, Measurement, ToleranceContext, Verdict, judge
from ..kernel import BRepDistance, ShapeHandle
from .deviation import mass_report

STATEMENT = (
    "Primary measure: Gaun et al. 2014 Eq. (21), the exact distance of each displaced foot point "
    "S(u_k, v_k) + U_k to the result B-Rep, at training and held-out nodes. The distance of the "
    "displaced FE nodes and the fixed-parameter fitting residual (which includes tangential "
    "sliding) are reported, not judged. Between the nodes the target geometry is not defined by "
    "the input, so no geometric claim is made there."
)
BATCH = 256
FE_TOP = 512  # reported FE-node distance: nodes with the largest bounds
FE_EVEN = 2000  # and an even sample


def exact_max(
    dist: BRepDistance,
    pts: np.ndarray,
    bound: np.ndarray,
    nodes: np.ndarray,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[float, int]:
    """Exact ``max_i d(pts[i], B-Rep)`` over ``nodes`` (branch and bound on ``bound``).
    Returns ``(max, number of exact projections)``."""
    if not len(nodes):
        return 0.0, 0
    order = nodes[np.argsort(-bound[nodes], kind="stable")]
    best, done, i = 0.0, 0, 0
    while i < len(order):
        if bound[order[i]] <= best:
            break
        chunk = order[i : i + BATCH]
        d = dist.distance(pts[chunk], cancel_check=cancel_check).distance
        best = max(best, float(d.max()))
        done += len(chunk)
        i += BATCH
    return best, done


def _over_share(dist, targets, nodes, target_mm, cancel_check, local: float = 0.05):
    """Exact share of ``nodes`` whose Eq. (21) distance exceeds the target; ``None`` once it is
    known to exceed ``local`` (the deviation is then not local). Only nodes whose bound exceeds
    the target can (an exact count)."""
    if not len(nodes):
        return 0.0
    cand = nodes[targets.bound_eq21[nodes] > target_mm]
    cap = local * len(nodes)
    over = 0
    for i in range(0, len(cand), BATCH):
        d = dist.distance(targets.eq21[cand[i : i + BATCH]], cancel_check=cancel_check).distance
        over += int((d > target_mm).sum())
        if over > cap:
            return None
    return over / len(nodes)


@dataclass(frozen=True, slots=True)
class MorphAccuracy:
    eq21_train: Measurement
    eq21_holdout: Measurement | None
    combined: Measurement  # the judged maximum (Eq. 21, training and held-out)
    fe_nodes: Measurement  # displaced FE nodes X + U (reported)
    fixed_residual: dict[str, float | None]  # Gaun fit residual incl. sliding (reported)
    offset_max_mm: float
    verdict: Verdict
    tier_verdicts: dict[str, Verdict]
    mass: dict[str, Any]
    n_nodes: int
    n_projected: int
    n_unresolvable_nodes: int
    over_fraction: float | None = None  # share of judged nodes above the target (None: > 5 %)

    def to_dict(self) -> dict[str, Any]:
        def m(x: Measurement | None) -> dict[str, Any] | None:
            if x is None:
                return None
            ub = x.upper_mm if np.isfinite(x.upper_mm) else "inf"
            return {"lower_mm": x.lower_mm, "upper_mm": ub, "basis": x.basis,
                    "method": x.method, "n_samples": x.n_samples}  # fmt: skip

        return {
            "statement": STATEMENT,
            "eq21_training": m(self.eq21_train),
            "eq21_heldout": m(self.eq21_holdout),
            "combined_max_error": m(self.combined),
            "fe_node_to_result_distance": m(self.fe_nodes),
            "fixed_parameter_residual_mm": self.fixed_residual,
            "node_to_cad_offset_max_mm": self.offset_max_mm,
            "verdict_at_target": self.verdict.value,
            "tier_verdicts": {k: v.value for k, v in self.tier_verdicts.items()},
            "volume_area": self.mass,
            "n_nodes": self.n_nodes,
            "n_exact_projections": self.n_projected,
            "n_unresolvable_nodes_excluded": self.n_unresolvable_nodes,
            "share_of_nodes_above_target": self.over_fraction,
        }


def measure_morph_accuracy(
    result: ShapeHandle,
    reference: ShapeHandle,
    targets,
    holdout: np.ndarray,
    tc: ToleranceContext,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> MorphAccuracy:
    """Measure ``result`` against ``targets`` (``morph.associate.NodeTargets``)."""
    n = len(targets.eq21)
    keep = np.ones(n, bool)
    keep[list(tc.unresolvable_nodes)] = False
    have = keep & np.all(np.isfinite(targets.eq21), axis=1)
    dist = BRepDistance(result)
    tr, ho = np.flatnonzero(have & ~holdout), np.flatnonzero(have & holdout)
    m_tr, p1 = exact_max(dist, targets.eq21, targets.bound_eq21, tr, cancel_check)
    m_ho, p2 = exact_max(dist, targets.eq21, targets.bound_eq21, ho, cancel_check)
    # reported only: an even sample of the nodes plus those with the largest bounds, exact at
    # them (a lower bound of the maximum over all nodes)
    allh = np.flatnonzero(have)
    top = allh[np.argsort(-targets.bound_fe[allh], kind="stable")[:FE_TOP]]
    even = allh[np.unique(np.linspace(0, len(allh) - 1, min(FE_EVEN, len(allh))).astype(int))] \
        if len(allh) else allh
    fe_sel = np.union1d(top, even)
    fe_d = dist.distance(targets.fe[fe_sel], cancel_check=cancel_check).distance if len(fe_sel) \
        else np.zeros(0)
    m_fe, p3 = (float(fe_d.max()) if len(fe_d) else 0.0), len(fe_sel)
    how = "exact distance of S(u_k, v_k) + U_k to the result B-Rep (Gaun Eq. 21)"
    e_tr = Measurement(m_tr, m_tr, "exact", f"{how}, training nodes", len(tr))
    e_ho = Measurement(m_ho, m_ho, "exact", f"{how}, held-out nodes", len(ho)) if len(ho) else None
    worst = max(m_tr, m_ho)
    combined = Measurement(worst, worst, "exact", f"{how}, max over training and held-out nodes",
                           int(have.sum()))  # fmt: skip
    fe = Measurement(m_fe, float("inf"), "estimated",
                     f"exact distance of X_k + U_k to the result B-Rep at {len(fe_sel)} nodes "
                     f"(an even sample and the {FE_TOP} with the largest bounds; includes the "
                     "node's offset from the reference CAD): a lower bound of the maximum",
                     len(fe_sel))  # fmt: skip
    fr = targets.fixed_residual

    def fmax(sel):
        v = fr[sel & np.isfinite(fr)]
        return float(v.max()) if len(v) else None

    over = _over_share(dist, targets, np.flatnonzero(have), tc.target_mm, cancel_check)
    verdict = judge(combined, tc.target_mm, tc.floor_mm)
    tiers = {k: judge(combined, mm, tc.floor_for(mm)) for k, mm in TIERS_MM.items()}
    off = targets.offset[have & np.isfinite(targets.offset)]
    return MorphAccuracy(
        e_tr, e_ho, combined, fe,
        {"training": fmax(have & ~holdout), "heldout": fmax(have & holdout)},
        float(off.max()) if len(off) else 0.0, verdict, tiers,
        mass_report(reference, result, None), n, p1 + p2 + p3, int((~keep).sum()), over,
    )  # fmt: skip


__all__ = ["MorphAccuracy", "exact_max", "measure_morph_accuracy"]
