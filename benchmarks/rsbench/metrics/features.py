"""Feature recovery: match predicted to ground-truth features by kind and parameters.

A feature is ``(kind, params)`` where ``params`` maps names to floats or small vectors.
A predicted feature matches a ground-truth feature of the same kind if every ground
truth parameter is present and ``|p - g| <= max(abs_tol, rel_tol * |g|)`` (vectors:
Euclidean norm of the difference, ``|g|`` the norm of the ground-truth vector).
Matching is one-to-one; it first maximises the number of in-tolerance pairs, then
minimises the normalised parameter error. Precision = TP / predicted, recall = TP /
ground truth, F1 their harmonic mean. Kind-matched pairs outside tolerance count as
FP and FN and are listed as ``param_mismatches``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

Tol = tuple[float, float]  # (absolute, relative)


@dataclass
class Feature:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


def _param_error(p: Any, g: Any) -> tuple[float, float]:
    pa, ga = (
        np.atleast_1d(np.asarray(p, dtype=np.float64)),
        np.atleast_1d(np.asarray(g, dtype=np.float64)),
    )
    if pa.shape != ga.shape:
        return float("inf"), float(np.linalg.norm(ga))
    return float(np.linalg.norm(pa - ga)), float(np.linalg.norm(ga))


def _pair_ratio(
    pred: Feature, gt: Feature, tol: dict[str, Tol], default: Tol
) -> tuple[float, dict]:
    """Worst error / tolerance ratio over the ground-truth parameters (<= 1 means match)."""
    worst = 0.0
    errs: dict[str, float] = {}
    for name, g in gt.params.items():
        if name not in pred.params:
            return float("inf"), errs
        err, mag = _param_error(pred.params[name], g)
        a, r = tol.get(name, default)
        allowed = max(a, r * mag)
        errs[name] = err
        worst = max(worst, err / allowed if allowed > 0 else (0.0 if err == 0 else float("inf")))
    return worst, errs


@dataclass
class FeatureReport:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    per_kind: dict[str, dict[str, float]]
    parameter_errors: list[dict[str, Any]]
    param_mismatches: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def match_features(
    predicted: list[Feature],
    truth: list[Feature],
    *,
    tolerances: dict[str, Tol] | None = None,
    default_tolerance: Tol = (1e-3, 1e-3),
) -> FeatureReport:
    tol = tolerances or {}
    kinds = sorted({f.kind for f in predicted} | {f.kind for f in truth})
    big = 1.0e6
    tp = fp = fn = mism = 0
    per_kind: dict[str, dict[str, float]] = {}
    perr: list[dict[str, Any]] = []
    for kind in kinds:
        P = [f for f in predicted if f.kind == kind]
        G = [f for f in truth if f.kind == kind]
        k_tp = 0
        if P and G:
            ratio = np.zeros((len(P), len(G)))
            errs: dict[tuple[int, int], dict] = {}
            for i, p in enumerate(P):
                for j, g in enumerate(G):
                    ratio[i, j], errs[i, j] = _pair_ratio(p, g, tol, default_tolerance)
            cost = np.where(ratio <= 1.0, ratio, big + np.minimum(ratio, big))
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if ratio[i, j] <= 1.0:
                    k_tp += 1
                    perr.append({"kind": kind, "gt_index": int(j), "errors": errs[i, j]})
                elif np.isfinite(ratio[i, j]):
                    mism += 1
        k_fp, k_fn = len(P) - k_tp, len(G) - k_tp
        p, r, f1 = _prf(k_tp, k_fp, k_fn)
        per_kind[kind] = {"tp": k_tp, "fp": k_fp, "fn": k_fn, "precision": p, "recall": r, "f1": f1}
        tp, fp, fn = tp + k_tp, fp + k_fp, fn + k_fn
    p, r, f1 = _prf(tp, fp, fn)
    return FeatureReport(tp, fp, fn, p, r, f1, per_kind, perr, mism)
