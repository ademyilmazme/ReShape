"""Per-node floor (Phase 5, decision D1).

A reference entity is *loose* for a target when its own tolerance puts the achievability floor
above the target (the floor's ``shape_tol`` term is the largest entity tolerance). Without
D1 one loose edge makes the whole run ``NOT_RESOLVABLE``. With D1 the floor of the run is computed
without the loose entities, and the nodes inside their tolerance zones (within the entity's
tolerance of it) are not judged: they are excluded from the accuracy verdict and listed. If they
are more than ``MAX_FRACTION`` of the nodes, the run stays ``NOT_RESOLVABLE``.

The zone of a vertex is the ball around it. The others are found by sampling: edges at a spacing
of at most half their tolerance, a node counts
when it lies within the tolerance of a sample (so within it of the edge as well: the sampled
zone is inside the true zone, and nodes it misses stay in the accuracy check). Loose faces: the
nodes whose nearest reference face (exact B-Rep distance) is that face, within its tolerance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..core.tolerance import InputCharacteristics, ToleranceContext, floor
from ..kernel import BRepDistance, ShapeHandle, entity_tolerances, vertex_positions
from ..kernel.facegeom import edge_points

MAX_FRACTION = 0.05  # D1: the run may succeed if at most 5 % of the nodes are not resolvable
MAX_EDGE_SAMPLES = 20_000
METHOD = ("vertices: node within tol; edges sampled at <= tol/2, node within tol of a sample; "
          "faces: nearest reference face (exact distance) within tol")  # fmt: skip


@dataclass(frozen=True, slots=True)
class NodeFloor:
    loose_mm: dict[str, float]  # loose entity id -> tolerance
    core_floor_mm: float  # floor without the loose entities
    mask: np.ndarray  # (n,) bool, node inside a loose zone
    applied: bool  # D1 applied (fraction <= MAX_FRACTION and target >= core floor)

    @property
    def fraction(self) -> float:
        return float(self.mask.mean()) if len(self.mask) else 0.0

    def summary(self, node_ids: np.ndarray, limit: int = 200) -> dict[str, Any]:
        idx = np.flatnonzero(self.mask)
        worst = sorted(self.loose_mm.items(), key=lambda kv: (-kv[1], kv[0]))[:50]
        return {
            "decision": "D1 per-node floor",
            "applied": self.applied,
            "loose_entities_mm": dict(worst),
            "n_loose_entities": len(self.loose_mm),
            "core_floor_mm": self.core_floor_mm,
            "n_nodes_unresolvable": int(len(idx)),
            "fraction": self.fraction,
            "max_fraction": MAX_FRACTION,
            "node_ids": [int(i) for i in node_ids[idx[:limit]]],
            "node_ids_truncated": bool(len(idx) > limit),
            "method": METHOD,
        }


def loose_entities(
    reference: ShapeHandle, ch: InputCharacteristics, target_mm: float
) -> tuple[dict[str, float], float]:
    """Loose faces, edges and vertices (id -> tolerance) and the floor computed without them."""
    tols = entity_tolerances(reference)

    def fl(shape_tol: float) -> float:
        return floor(replace(ch, shape_tolerance_mm=shape_tol), method="exact").total_mm

    loose = {k: v for k, v in tols.items() if fl(v) > target_mm}
    core = max((v for k, v in tols.items() if k not in loose), default=0.0)
    return loose, fl(core)


def zone_mask(
    reference: ShapeHandle,
    loose: dict[str, float],
    X: np.ndarray,
    cancel_check: Callable[[], None] | None = None,
) -> np.ndarray:
    """Nodes inside the tolerance zone of a loose entity (sampled, see the module notes)."""
    cancel = cancel_check or (lambda: None)
    X = np.asarray(X, float)
    mask = np.zeros(len(X), bool)
    idx = reference.index
    edge_of = {eid: i for i, eid in enumerate(idx.edges)}
    vertex_of = {vid: i for i, vid in enumerate(idx.vertices)}
    corners = vertex_positions(reference)
    face_of = {fid: i for i, fid in enumerate(idx.faces)}
    loose_faces: dict[int, float] = {}
    for eid, tol in loose.items():
        cancel()
        if eid in face_of:
            loose_faces[face_of[eid]] = tol
            continue
        if eid in vertex_of:
            mask |= np.linalg.norm(X - corners[vertex_of[eid]], axis=1) <= tol
            continue
        e = edge_of.get(eid)
        if e is None:
            continue
        _, coarse = edge_points(reference, e, 64)
        length = float(np.linalg.norm(np.diff(coarse, axis=0), axis=1).sum())
        n = min(MAX_EDGE_SAMPLES, max(2, math.ceil(length / (0.5 * tol)) + 1))
        _, pts = edge_points(reference, e, n)
        lo, hi = pts.min(axis=0) - tol, pts.max(axis=0) + tol
        near = np.flatnonzero(((X >= lo) & (X <= hi)).all(axis=1) & ~mask)
        if len(near):
            d = cKDTree(pts).query(X[near], distance_upper_bound=tol)[0]
            mask[near[d <= tol]] = True
    if loose_faces:
        cancel()
        res = BRepDistance(reference).distance(X, cancel_check=cancel)
        for f, tol in loose_faces.items():
            mask |= (res.face == f) & (res.distance <= tol)
    return mask


def node_floor(
    reference: ShapeHandle,
    loose: dict[str, float],
    core_floor_mm: float,
    X: np.ndarray,
    cancel_check: Callable[[], None] | None = None,
) -> NodeFloor:
    """D1 for a run whose target is below the whole-reference floor but not below the floor
    without the ``loose`` entities (``loose_entities``)."""
    core = core_floor_mm
    mask = zone_mask(reference, loose, X, cancel_check)
    nf = NodeFloor(loose, core, mask, False)
    return replace(nf, applied=nf.fraction <= MAX_FRACTION)


def apply(tc: ToleranceContext, nf: NodeFloor) -> ToleranceContext:
    """The tolerance context of a run where D1 applies: core floor, zone nodes excluded."""
    return replace(
        tc,
        floor_mm=nf.core_floor_mm,
        resolvable=True,
        loose_entities_mm=dict(nf.loose_mm),
        unresolvable_nodes=tuple(int(i) for i in np.flatnonzero(nf.mask)),
        full_floor_mm=tc.floor_mm,
    )


__all__ = ["MAX_FRACTION", "NodeFloor", "apply", "loose_entities", "node_floor", "zone_mask"]
