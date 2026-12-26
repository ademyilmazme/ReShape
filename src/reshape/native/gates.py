"""How near the part is to the cold shape, both ways (report 43, sections 8 and 21).

Points on the faces and edges of the cold solid are measured from the part, points on the part from
the cold solid, and the displaced nodes that Mode 3 itself met from the part. All of it in the frame
of the files: nothing is moved to fit. The largest distances are estimates from these points, not
certificates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..kernel import BRepDistance
from ..kernel.facepoints import solid_points
from .targets import Anchors, Target
from .workpart import Session

POINTS = 4000
EDGE_SHARE = 0.9  # of the limit, for an edge that was found too far off
LEAST = 40  # on every face: the trailing edge of a blade, 0.4 % of its surface, bulged by 0.7 mm
# where eight points of it saw nothing


@dataclass(frozen=True, slots=True, eq=False)
class Closeness:
    """Distances in mm: ``to_part`` from the cold solid, ``to_cold`` from the part, ``nodes``;
    ``astray``: the places beyond the limit, as anchors."""

    limit_mm: float
    to_part: np.ndarray
    to_cold: np.ndarray
    nodes: np.ndarray
    astray: Anchors

    @property
    def worst(self) -> float:
        return max(float(d.max(initial=0.0)) for d in (self.to_part, self.to_cold, self.nodes))

    @property
    def ok(self) -> bool:
        return bool(np.isfinite(self.worst)) and self.worst <= self.limit_mm

    def to_dict(self) -> dict[str, Any]:
        def line(d: np.ndarray) -> dict[str, Any]:
            if not len(d):
                return {"points": 0}
            return {"points": len(d), "max_mm": float(d.max()),
                    "p99_mm": float(np.quantile(d, 0.99)),
                    "rms_mm": float(np.sqrt(np.mean(d**2))),
                    "beyond_limit": int((d > self.limit_mm).sum())}  # fmt: skip

        return {"limit_mm": self.limit_mm, "within": self.ok, "largest_mm": self.worst,
                "cold_shape_to_part": line(self.to_part), "part_to_cold_shape": line(self.to_cold),
                "nodes_to_part": line(self.nodes),
                "kind": "largest of the sampled points, an estimate"}  # fmt: skip


def _far(session: Session, points: np.ndarray) -> np.ndarray:
    if not len(points):
        return np.zeros(0)
    return np.frombuffer(session.distances(points.astype(float).tobytes()), float).copy()


def _on_edges(target: Target, points: np.ndarray, edges: np.ndarray, off: np.ndarray,
              limit_mm: float) -> list[tuple[np.ndarray, int, float]]:  # fmt: skip
    """Points of cold edges that are ``off`` by more than the limit, once for every face there, and
    how near that face has to come. An edge is off by more than its faces are: two of them at right
    angles, each off by 0.08 mm, put it off by 0.11 mm."""
    faces = target.shape.index.edge_faces
    return [(p, int(f), EDGE_SHARE * limit_mm * limit_mm / d)
            for p, e, d in zip(points, edges, off, strict=True) for f in set(faces[e])]


def closeness(session: Session, target: Target, limit_mm: float, *, n: int = POINTS,
              seed: int = 1) -> Closeness:  # fmt: skip
    """Measure the open part against the cold solid and its nodes."""
    on = solid_points(target.shape, n, least=LEAST, seed=seed)
    inner, along = _far(session, on.points), _far(session, on.edge_points)
    judged = target.nodes[target.node_miss <= limit_mm]
    nodes = _far(session, judged)
    rows = np.frombuffer(session.sample(n, LEAST, seed)["rows"], float).reshape(-1, 4)
    near = BRepDistance(target.shape).distance(rows[:, 1:])
    out = Anchors(on.points[inner > limit_mm], on.normals[inner > limit_mm],
                  on.faces[inner > limit_mm], np.full(int((inner > limit_mm).sum()), limit_mm),
                  np.zeros(int((inner > limit_mm).sum()), bool))  # fmt: skip
    far = near.distance > limit_mm
    places = [(near.foot[k], int(near.face[k]), limit_mm)
              for k in np.flatnonzero(far & (near.face >= 0))]  # fmt: skip
    rim = far & (near.face < 0) & (near.edge >= 0)  # beyond the end of a cold face
    places += _on_edges(target, near.foot[rim], near.edge[rim], near.distance[rim], limit_mm)
    far = along > limit_mm
    places += _on_edges(target, on.edge_points[far], on.edges[far], along[far], limit_mm)
    if places:
        point, face, its = zip(*places, strict=True)
        out = out.with_more(np.array(point), np.full((len(point), 3), np.nan),
                            np.array(face), np.array(its), False)  # fmt: skip
    met = target.node_miss <= limit_mm
    bad = np.flatnonzero(nodes > limit_mm)
    face = target.node_face[met][bad]
    bad, face = bad[face >= 0], face[face >= 0]
    out = out.with_more(judged[bad], np.full((len(bad), 3), np.nan), face, limit_mm, True)
    return Closeness(limit_mm, np.concatenate([inner, along]), near.distance, nodes, out)


__all__ = ["POINTS", "Closeness", "closeness"]
