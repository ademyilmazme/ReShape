"""Confusion counting and precision/recall/F1 helpers for the E2 edge classes."""

from __future__ import annotations

import numpy as np

from .gt_edges import CLASS_NAMES

N_CLASS = 3
FACET_BINS = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5", 5, 5), ("6+", 6, 1000)]
ASPECT_BINS = [("<2", 0, 2), ("2-4", 2, 4), ("4-10", 4, 10), (">=10", 10, 1e18)]
DIHEDRAL_BINS = [
    ("<=1", 0, 1.0001),
    ("1-2", 1.0001, 2.0001),
    ("2-5", 2.0001, 5.0001),
    ("5-10", 5.0001, 10.0001),
    ("10-15", 10.0001, 15.0001),
    ("15-30", 15.0001, 30.0001),
    ("30-60", 30.0001, 60.0001),
    (">60", 60.0001, 181.0),
]


def confusion(gt: np.ndarray, pred: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """3x3 counts, rows ground truth (interior, sharp, tangent), columns prediction."""
    ok = gt >= 0
    if mask is not None:
        ok &= mask
    idx = gt[ok].astype(np.int64) * N_CLASS + pred[ok].astype(np.int64)
    return np.bincount(idx, minlength=N_CLASS * N_CLASS).reshape(N_CLASS, N_CLASS)


def prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp > 0 else float("nan")
    r = tp / (tp + fn) if tp + fn > 0 else float("nan")
    f = 2 * p * r / (p + r) if (p + r) > 0 else (0.0 if tp + fp + fn > 0 else float("nan"))
    return {"precision": p, "recall": r, "f1": f, "support": float(tp + fn)}


def class_prf(conf: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for c, name in CLASS_NAMES.items():
        tp = conf[c, c]
        out[name] = prf(tp, conf[:, c].sum() - tp, conf[c].sum() - tp)
    return out


def binary_sharp(conf: np.ndarray) -> dict[str, float]:
    """Sharp vs smooth (interior + tangent merged)."""
    tp = conf[1, 1]
    fp = conf[0, 1] + conf[2, 1]
    fn = conf[1, 0] + conf[1, 2]
    return prf(tp, fp, fn)


def binned_conf(gt, pred, values: np.ndarray, bins) -> dict[str, np.ndarray]:
    out = {}
    for name, lo, hi in bins:
        m = (values >= lo) & (values < hi) if hi < 1e17 else (values >= lo)
        out[name] = confusion(gt, pred, m & np.isfinite(values))
    return out
