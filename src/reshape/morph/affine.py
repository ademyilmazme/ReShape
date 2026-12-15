"""Affine test of a nodal field: rigid and similarity least-squares fits (architecture 06 s3).

The nodal field maps ``X_i -> Y_i = X_i + U_i``. Two models are fitted by least squares
(Kabsch for the rotation, Umeyama for the uniform scale), after centring both point sets and
dividing by one common length scale for conditioning:

- ``rigid``       ``Y = R X + t``  (6 parameters);
- ``similarity``  ``Y = s R X + t`` (7 parameters; covers uniform expansion and contraction).

Selection: the simplest model whose maximum nodal residual (over *all* nodes, training and
held-out) is within the surface budget share ``0.5 tau``. A field that no model meets is
"non-affine", which is not an error. A general affine map (12 parameters) is deliberately not
fitted: ``GTransform`` would re-represent planes as B-splines (VS1 deviation, see the log).

The fit uses the training nodes only; a seeded hold-out subset measures the transfer error.
Residuals are exact evaluations of the fitted map at the nodes (no sampling between nodes).
The nodes are never altered and the displacements are never reversed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

MODELS = ("rigid", "similarity")
_MIN_TRAIN = 8


@dataclass(frozen=True, slots=True)
class ResidualStats:
    n_train: int
    n_holdout: int
    max_train_mm: float
    rms_train_mm: float
    max_holdout_mm: float  # 0.0 with n_holdout == 0
    rms_holdout_mm: float
    max_all_mm: float

    def to_dict(self) -> dict[str, Any]:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True, eq=False)
class AffineFit:
    """One fitted model ``Y = scale * rotation @ X + translation``."""

    model: str
    rotation: np.ndarray  # (3, 3) proper rotation
    scale: float  # 1.0 for rigid
    translation: np.ndarray  # (3,)
    stats: ResidualStats

    @property
    def matrix(self) -> np.ndarray:
        return self.scale * self.rotation

    def to_dict(self) -> dict[str, Any]:
        angle = float(np.degrees(np.arccos(np.clip((np.trace(self.rotation) - 1) / 2, -1, 1))))
        return {
            "model": self.model,
            "scale": self.scale,
            "rotation_angle_deg": angle,
            "translation_mm": self.translation.tolist(),
            "n_parameters": 6 if self.model == "rigid" else 7,
            "residuals": self.stats.to_dict(),
        }


@dataclass(frozen=True, slots=True, eq=False)
class AffineAssessment:
    """All fitted models, the selected one (``None`` for a non-affine field) and the budget."""

    fits: dict[str, AffineFit]
    selected: AffineFit | None
    budget_mm: float
    train: np.ndarray  # bool mask (n,)
    holdout: np.ndarray  # bool mask (n,)
    identifiable: bool = True
    note: str = ""
    models_tried: tuple[str, ...] = field(default=MODELS)

    @property
    def is_affine(self) -> bool:
        return self.selected is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_affine": self.is_affine,
            "selected_model": None if self.selected is None else self.selected.model,
            "budget_mm": self.budget_mm,
            "criterion": "simplest model with max nodal residual (all nodes) <= surface budget",
            "identifiable": self.identifiable,
            "note": self.note,
            "n_train": int(self.train.sum()),
            "n_holdout": int(self.holdout.sum()),
            "fits": {k: v.to_dict() for k, v in self.fits.items()},
            "not_fitted": "general affine (12 parameters): GTransform converts planes to "
            "B-splines; such fields go to the B-spline morph",
        }


def split_holdout(n: int, fraction: float, seed: int) -> np.ndarray:
    """Seeded hold-out mask; empty when fewer than ``_MIN_TRAIN`` training nodes would remain."""
    k = int(round(fraction * n))
    k = k if n - k >= _MIN_TRAIN else 0
    mask = np.zeros(n, dtype=bool)
    if k:
        mask[np.random.default_rng(seed).choice(n, k, replace=False)] = True
    return mask


def _kabsch_umeyama(
    x: np.ndarray, y: np.ndarray, with_scale: bool
) -> tuple[np.ndarray, float, np.ndarray]:
    """Rotation, scale and translation with ``y ~ s R x + t``; both sets are centred and scaled
    by one common length for conditioning."""
    cx, cy = x.mean(axis=0), y.mean(axis=0)
    length = float(np.sqrt(np.mean(np.sum((x - cx) ** 2, axis=1))))
    xc, yc = (x - cx) / length, (y - cy) / length
    h = xc.T @ yc / len(x)
    u, sv, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    flip = np.diag([1.0, 1.0, d])
    rot = vt.T @ flip @ u.T
    var_x = float(np.mean(np.sum(xc**2, axis=1)))
    scale = float(np.sum(sv * np.diag(flip)) / var_x) if with_scale else 1.0
    return rot, scale, cy - scale * rot @ cx


def _residual(rot: np.ndarray, scale: float, t: np.ndarray, x: np.ndarray, y: np.ndarray):
    """|s R x + t - y| per node, evaluated about the node centroid to avoid cancellation."""
    c = x.mean(axis=0)
    pred = scale * (x - c) @ rot.T + (scale * rot @ c + t)
    return np.linalg.norm(pred - y, axis=1)


def _stats(res: np.ndarray, train: np.ndarray, hold: np.ndarray) -> ResidualStats:
    def mx(r: np.ndarray) -> float:
        return float(r.max()) if len(r) else 0.0

    def rms(r: np.ndarray) -> float:
        return float(np.sqrt(np.mean(r**2))) if len(r) else 0.0

    return ResidualStats(
        int(train.sum()), int(hold.sum()), mx(res[train]), rms(res[train]),
        mx(res[hold]), rms(res[hold]), mx(res),
    )  # fmt: skip


def assess_affine(
    X: np.ndarray,
    U: np.ndarray,
    surface_budget_mm: float,
    *,
    holdout_fraction: float = 0.1,
    seed: int = 0,
) -> AffineAssessment:
    """Fit the models on the training nodes and select the simplest within the budget."""
    X = np.asarray(X, dtype=np.float64)
    Y = X + np.asarray(U, dtype=np.float64)
    n = len(X)
    hold = split_holdout(n, holdout_fraction, seed)
    train = ~hold
    if n < 3:
        return AffineAssessment(
            {}, None, surface_budget_mm, train, hold, False, "fewer than 3 nodes"
        )
    sv = np.linalg.svd(X[train] - X[train].mean(axis=0), compute_uv=False)
    if sv[0] <= 0 or sv[1] / sv[0] < 1e-8:
        return AffineAssessment(
            {}, None, surface_budget_mm, train, hold, False,
            "training nodes are (nearly) collinear: a rotation is not identifiable",
        )  # fmt: skip
    fits: dict[str, AffineFit] = {}
    for model in MODELS:
        rot, scale, t = _kabsch_umeyama(X[train], Y[train], model == "similarity")
        res = _residual(rot, scale, t, X, Y)
        fits[model] = AffineFit(model, rot, scale, t, _stats(res, train, hold))
    selected = next((f for f in fits.values() if f.stats.max_all_mm <= surface_budget_mm), None)
    return AffineAssessment(fits, selected, surface_budget_mm, train, hold)
