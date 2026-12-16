"""Node-to-face association with fixed (u, v) and the deterministic held-out split (VS2).

Every node is projected exactly onto the converted faces (``kernel.FaceProjector``): it is
associated with each face whose exact distance is within ``d_min + max(tie, d_min)``; nodes on
an edge or a vertex therefore belong to all incident faces, with the (u, v) of the pcurves at
the foot (material point). The (u, v) stay fixed for the whole morph (preserved
parametrisation). Nodes farther than the nodal far-node distance from every face stay
unassociated and are reported.

The held-out split is by node (a held-out node is removed from every face it lies on), seeded,
with the fraction ``Mode3Options.holdout_fraction`` (VS1 ``split_holdout``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry.primitives import AnalyticFace
from ..kernel import ShapeHandle
from ..kernel.convert import NurbsModel
from ..kernel.projection import FaceProjector, surface_points
from .affine import split_holdout

TIE_MM = 1e-6  # nodes within d_min + max(TIE_MM, d_min) of several faces belong to all of them


@dataclass(frozen=True, slots=True, eq=False)
class Association:
    node: np.ndarray  # (m,) node row
    face: np.ndarray  # (m,) 0-based face index
    uv: np.ndarray  # (m, 2) fixed parameters
    distance: np.ndarray  # (m,) exact node-to-face distance at association
    on_boundary: np.ndarray  # (m,) bool
    holdout: np.ndarray  # (n,) bool per node
    nearest: np.ndarray  # (n,) distance to the nearest face or edge
    n_nodes: int

    def rows_of(self, k: int, *, training: bool = True) -> np.ndarray:
        """Association rows of face ``k`` (training nodes only, or all)."""
        sel = self.face == k
        if training:
            sel &= ~self.holdout[self.node]
        return np.flatnonzero(sel)

    @property
    def unassociated(self) -> np.ndarray:
        mask = np.ones(self.n_nodes, bool)
        mask[self.node] = False
        return np.flatnonzero(mask)

    def summary(self, n_faces: int) -> dict[str, Any]:
        per_face = np.bincount(self.face[~self.holdout[self.node]], minlength=n_faces)
        return {
            "method": "exact projection onto the converted faces (FClass2d trim test, edge "
                      "curves for boundary feet); edge/vertex nodes belong to all incident faces",
            "n_nodes": self.n_nodes,
            "n_rows": int(len(self.node)),
            "n_boundary_rows": int(self.on_boundary.sum()),
            "n_unassociated": int(len(self.unassociated)),
            "n_holdout": int(self.holdout.sum()),
            "distance_max_mm": float(self.distance.max()) if len(self.distance) else 0.0,
            "training_nodes_per_face": per_face.tolist(),
            "faces_without_training_nodes": [int(k) + 1 for k in np.flatnonzero(per_face == 0)],
        }  # fmt: skip


def associate(
    model: NurbsModel,
    X: np.ndarray,
    *,
    holdout_fraction: float,
    seed: int,
    max_mm: float,
    cancel_check: Callable[[], None] | None = None,
) -> Association:
    """Associate nodes ``X`` (nominal, mm) with the faces of ``model``."""
    X = np.asarray(X, float)
    proj = FaceProjector(model).project(X, tie_mm=TIE_MM, max_mm=max_mm,
                                        cancel_check=cancel_check)  # fmt: skip
    hold = split_holdout(len(X), holdout_fraction, seed)
    return Association(proj.node, proj.face, proj.uv, proj.distance, proj.on_boundary, hold,
                       proj.nearest, len(X))  # fmt: skip


def nodal_misfit(
    result: ShapeHandle,
    assoc: Association,
    target: np.ndarray,
    analytic: Mapping[int, AnalyticFace] | None = None,
) -> np.ndarray:
    """Per node: max over its associated faces of ``|S_f(u, v) - (X + U)|`` on the result
    faces at the fixed (u, v) (exact evaluation; NaN for an unassociated node).

    Faces kept analytic (``analytic``, VS3) do not preserve the fixed (u, v) of the nodes (a
    refit cannot follow a tangential displacement, e.g. torsion about a cylinder axis): for
    them the misfit is the distance of the target to the refitted surface, and the fixed-(u, v)
    slip is reported separately (``analytic_slip``)."""
    out = np.full(assoc.n_nodes, -np.inf)
    if len(assoc.node):
        p = surface_points(result, assoc.face, assoc.uv)
        d = np.linalg.norm(p - target[assoc.node], axis=1)
        for k, af in (analytic or {}).items():
            sel = assoc.face == k
            if sel.any():
                d[sel] = np.abs(af.distance(target[assoc.node[sel]]))
        np.maximum.at(out, assoc.node, d)
    out[np.isneginf(out)] = np.nan
    return out


def misfit_bounds_distance(
    assoc: Association, misfit: np.ndarray, analytic: Mapping[int, AnalyticFace] | None = None
) -> np.ndarray:
    """Per node (1.1): is its ``nodal_misfit`` an upper bound of its distance to the result
    B-Rep? Yes on morphed faces (the misfit is the distance to the result face's point at the
    node's fixed (u, v), which lies in the face's domain); no for unassociated nodes and for
    nodes on a kept analytic face (distance to the untrimmed refitted surface)."""
    out = np.isfinite(np.asarray(misfit, float))
    for k in analytic or {}:
        out[assoc.node[assoc.face == k]] = False
    return out


def analytic_slip(
    result: ShapeHandle, assoc: Association, target: np.ndarray, kept: Mapping[int, AnalyticFace]
) -> dict[int, dict[str, float]]:
    """Fixed-(u, v) distance of the result to the target on the kept analytic faces: the part of
    the nodal displacement that a refit does not carry (training and held-out, max and rms)."""
    out: dict[int, dict[str, float]] = {}
    if not kept or not len(assoc.node):
        return out
    p = surface_points(result, assoc.face, assoc.uv)
    d = np.linalg.norm(p - target[assoc.node], axis=1)
    for k in kept:
        row: dict[str, float] = {}
        for name, hold in (("training", False), ("heldout", True)):
            sel = (assoc.face == k) & (assoc.holdout[assoc.node] == hold)
            if sel.any():
                row[f"{name}_max_mm"] = float(d[sel].max())
                row[f"{name}_rms_mm"] = float(np.sqrt(np.mean(d[sel] ** 2)))
        out[k + 1] = row
    return out


__all__ = [
    "TIE_MM",
    "Association",
    "analytic_slip",
    "associate",
    "misfit_bounds_distance",
    "nodal_misfit",
]
