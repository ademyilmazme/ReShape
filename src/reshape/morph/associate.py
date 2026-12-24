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

from ..geometry.bspline import project_points
from ..geometry.primitives import AnalyticFace, primitive_project
from ..kernel import ShapeHandle
from ..kernel.convert import NurbsModel
from ..kernel.projection import FaceProjector, inside_faces, surface_points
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
    # edge feet (Gaun Eq. 4): node, edge and foot parameter of every edge a node lies on
    e_node: np.ndarray | None = None
    e_edge: np.ndarray | None = None
    e_t: np.ndarray | None = None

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
                       proj.nearest, len(X), proj.e_node, proj.e_edge, proj.e_t)  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class NodeTargets:
    """Per node: the points the morph is measured against (``validation.morph_accuracy``).

    ``eq21`` are Gaun's displaced foot points ``S(u_k, v_k) + U_k`` (Eqs. 28, 21): the CAD
    point a node stands for, moved by its displacement. ``fe`` are the displaced FE nodes
    ``X_k + U_k``; they differ from ``eq21`` by the node's offset from the CAD (the input
    mesh does not lie on the reference), which the morph cannot remove. ``bound_*`` are upper
    bounds of the distance to the result B-Rep: the distance to the result face's point at the
    node's fixed (u, v), which lies in the face's domain; on a kept analytic face, the
    distance to the node's foot on the refit when that foot lies inside the trimmed face
    (``inf`` where neither applies: the node is projected exactly). ``fixed_residual`` is Gaun's fitting residual ``|S'(u_k, v_k) - d_k|`` on the
    morphed faces: it contains the tangential sliding of the material parameter, which is not
    a geometric error (Gaun Sec. 2, p. 5), so it is reported, never judged."""

    eq21: np.ndarray  # (n, 3), NaN for an unassociated node
    fe: np.ndarray  # (n, 3)
    bound_eq21: np.ndarray  # (n,)
    bound_fe: np.ndarray  # (n,)
    fixed_residual: np.ndarray  # (n,), NaN where no morphed face holds the node
    offset: np.ndarray  # (n,) |X - foot|, NaN for an unassociated node


def node_targets(
    nominal_patches,
    result: ShapeHandle,
    assoc: Association,
    X: np.ndarray,
    U: np.ndarray,
    analytic: Mapping[int, AnalyticFace] | None = None,
    morphed_patches=None,
) -> NodeTargets:
    """``NodeTargets`` of every node (``nominal_patches``: the reference geometry per face as
    the morph used it, so ``S(u, v)`` is the foot point; ``morphed_patches``: the result's
    B-spline faces, whose Newton foot gives a tight bound where it lies inside the face)."""
    n = assoc.n_nodes
    X, U = np.asarray(X, float), np.asarray(U, float)
    feet = np.full((n, 3), np.nan)
    _, first = np.unique(assoc.node, return_index=True)
    for k in np.unique(assoc.face[first]):
        r = first[assoc.face[first] == k]
        feet[assoc.node[r]] = nominal_patches[int(k)].evaluate(assoc.uv[r, 0], assoc.uv[r, 1])
    eq21, fe = feet + U, X + U
    b21, bfe = np.full(n, np.inf), np.full(n, np.inf)
    fres = np.full(n, -np.inf)
    keep = set(analytic or {})
    rows = np.flatnonzero(~np.isin(assoc.face, list(keep)))
    if len(rows):
        p = surface_points(result, assoc.face[rows], assoc.uv[rows])
        nodes = assoc.node[rows]
        foot_r = np.empty((len(rows), 3))
        for k in np.unique(assoc.face[rows]):
            sel = assoc.face[rows] == k
            r = rows[sel]
            foot_r[sel] = nominal_patches[int(k)].evaluate(assoc.uv[r, 0], assoc.uv[r, 1])
        d_res = np.linalg.norm(p - (foot_r + U[nodes]), axis=1)
        np.minimum.at(b21, nodes, np.linalg.norm(p - eq21[nodes], axis=1))
        np.minimum.at(bfe, nodes, np.linalg.norm(p - fe[nodes], axis=1))
        np.maximum.at(fres, nodes, d_res)
        if morphed_patches is not None:  # tighter: the foot on the morphed patch, if inside
            for k in np.unique(assoc.face[rows]):
                sel = assoc.face[rows] == k
                r = rows[sel]
                for tgt, bound in ((eq21, b21), (fe, bfe)):
                    pts = tgt[assoc.node[r]]
                    uv2, dist = project_points(morphed_patches[int(k)], pts, assoc.uv[r])
                    inside = inside_faces(result, np.full(len(r), int(k)), uv2)
                    np.minimum.at(bound, assoc.node[r], np.where(inside, dist, np.inf))
    for k, af in (analytic or {}).items():  # kept faces: foot on the refit, if inside the face
        r = np.flatnonzero(assoc.face == k)
        if len(r):
            nodes = assoc.node[r]
            for tgt, bound in ((eq21, b21), (fe, bfe)):
                pts = tgt[nodes]
                ok = np.all(np.isfinite(pts), axis=1)
                if not ok.any():
                    continue
                foot = primitive_project(af.kind, af.refit, pts[ok])
                inside = _inside_refit(result, k, af, foot)
                d = np.where(inside, np.linalg.norm(foot - pts[ok], axis=1), np.inf)
                np.minimum.at(bound, nodes[ok], d)
    fres[np.isneginf(fres)] = np.nan
    return NodeTargets(eq21, fe, b21, bfe, fres, np.linalg.norm(X - feet, axis=1))


_PERIODIC = {"cylinder": (True, False), "cone": (True, False), "sphere": (True, False),
             "torus": (True, True), "plane": (False, False)}  # fmt: skip


def _inside_refit(result: ShapeHandle, k: int, af: AnalyticFace, foot: np.ndarray) -> np.ndarray:
    """Do points on the refit of a kept face lie inside its trimmed result face? Periodic
    parameters are tried at their whole-period shifts (the face's pcurves may use any)."""
    uv = af.uv_of(foot)
    if (pole := np.isnan(uv[:, 0])).any():  # every u is right there: one the face has
        uv[pole, 0] = 0.0 if pole.all() else np.median(uv[~pole, 0])
    pu, pv = _PERIODIC.get(af.kind, (False, False))
    shifts = [(du, dv) for du in ((0.0, 2 * np.pi, -2 * np.pi) if pu else (0.0,))
              for dv in ((0.0, 2 * np.pi, -2 * np.pi) if pv else (0.0,))]  # fmt: skip
    inside = np.zeros(len(foot), bool)
    face = np.full(len(foot), k)
    for du, dv in shifts:
        todo = ~inside
        if not todo.any():
            break
        inside[todo] = inside_faces(result, face[todo], uv[todo] + [du, dv])
    return inside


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
    "NodeTargets",
    "analytic_slip",
    "associate",
    "node_targets",
]
