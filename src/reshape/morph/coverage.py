"""Faces of the reference that the nodes leave bare: no data says how such a face moves inside.

A node on a common edge belongs to both faces, so a face can have nodes on its border only, or on
all but a large part of it, and still count as one that has nodes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..core.issues import Issue, Severity
from ..kernel.sampling import triangle_points
from ..kernel.shapes import ShapeHandle
from ..kernel.tessellate import FaceMesh
from ..mesh.spatial import TriangleIndex
from .nodal_report import NodalValidationReport

BARE_SPACINGS = 4.0  # a point farther than this from all nodes on its face is bare
MAX_POINTS = 200_000  # about the most points of the surface that are looked at
NEAREST = 6  # nodes that say how far apart nodes are at a point
NEIGHBOURS = 8  # of a node on a face. At the rim of a regular mesh the last is two spacings away


@dataclass(frozen=True, slots=True)
class BareFace:
    """A face with a part that is far from every node."""

    face: str
    area_mm2: float  # of the part
    share: float  # of the area of the face
    reach_mm: float  # from its farthest point to the nearest node
    spacing_mm: float  # of the nodes nearest to that point

    def to_dict(self) -> dict[str, Any]:
        return {"face": self.face, "area_mm2": self.area_mm2, "share_of_face": self.share,
                "reach_mm": self.reach_mm, "node_spacing_mm": self.spacing_mm}  # fmt: skip


def _on_faces(mesh: FaceMesh, index: TriangleIndex, X: np.ndarray, off: np.ndarray) -> list:
    """The nodes on each face, those on its border too: no farther from it than from the nearest
    face by more than the tessellation is off."""
    node, tri = index.touching(X, off + mesh.linear_deflection_mm)
    pairs = np.unique(np.c_[mesh.face_index[tri], node], axis=0)
    ends = np.cumsum(np.bincount(pairs[:, 0], minlength=mesh.n_faces))
    return np.split(pairs[:, 1], ends[:-1])


def bare_faces(
    reference: ShapeHandle,
    mesh: FaceMesh,
    index: TriangleIndex,
    X: np.ndarray,
    off: np.ndarray,
    *,
    spacings: float = BARE_SPACINGS,
    cancel_check: Callable[[], None] | None = None,
) -> list[BareFace]:
    """The faces with points farther than ``spacings`` node spacings from every node on the face
    (of a face without any: from those on the faces that share an edge with it), the largest bare
    part first. ``mesh`` is a tessellation of ``reference``, ``index`` holds its triangles, and
    ``off`` is the distance of each node from them. Nodes on the other side of a wall do not count,
    unless the wall is thinner than the tessellation is off. The spacing is that of the nodes
    nearest to the point, but no less than the median of all, each from its neighbours on the same
    face: across a thin wall, or along the short side of long elements, nodes are close without a
    fine mesh. A face with fewer nodes than that says nothing of it."""
    X, first = np.unique(X, axis=0, return_index=True)
    on, apart = _on_faces(mesh, index, X, off[first]), np.full(len(X), np.inf)
    for own in on:
        if len(own) > NEIGHBOURS:
            d = cKDTree(X[own]).query(X[own], k=NEIGHBOURS + 1)[0][:, -1]
            apart[own] = np.minimum(apart[own], 0.5 * d)
    if not np.isfinite(apart).any():
        return []
    usual = float(np.median(apart[np.isfinite(apart)]))

    a, b, c = np.moveaxis(mesh.vertices[mesh.triangles], 1, 0)
    size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    step = max(usual, float(np.sqrt(size.sum() / 2.0 / MAX_POINTS)))
    points, tri = triangle_points(mesh.vertices, mesh.triangles, step)
    area = size[tri] / 2.0 / np.bincount(tri, minlength=len(size))[tri]
    face = mesh.face_index[tri]
    ends = np.cumsum(np.bincount(face, minlength=mesh.n_faces))
    of = np.split(np.argsort(face, kind="stable"), ends[:-1])
    found = []
    for k in np.unique(face).tolist():
        if cancel_check:
            cancel_check()
        own = on[k]
        if not len(own):
            beside = {f for pair in reference.index.edge_faces if k in pair for f in pair} - {k}
            own = np.unique(np.concatenate([own, *(on[f] for f in sorted(beside))]))
        if not len(own):
            own = np.arange(len(X))
        near = min(NEAREST, len(own))
        d, j = (v.reshape(-1, near) for v in cKDTree(X[own]).query(points[of[k]], k=near))
        if d[:, 0].max() <= spacings * usual:
            continue
        spacing = np.maximum(np.median(apart[own[j]], axis=1), usual)
        bare = d[:, 0] > spacings * spacing
        if bare.any():
            part, far = float(area[of[k]][bare].sum()), np.argmax(np.where(bare, d[:, 0], 0.0))
            found.append(BareFace(reference.index.faces[k], part, part / float(area[of[k]].sum()),
                                  float(d[far, 0]), float(spacing[far])))  # fmt: skip
    return sorted(found, key=lambda f: -f.area_mm2)


def describe(bare: list[BareFace], spacings: float) -> str:
    most = bare[0]
    return (
        f"{len(bare)} have parts farther than {spacings:g} node spacings from their nodes, the "
        f"largest {most.area_mm2:.3g} mm2 of {most.face} ({100 * most.share:.0f} % of it), up to "
        f"{most.reach_mm:.3g} mm from the nearest node where nodes are {most.spacing_mm:.3g} mm "
        "apart"
    )


def bare_warnings(report: NodalValidationReport | None, stage: str) -> tuple[Issue, ...]:
    """The warning of a run that gives such faces a shape all the same; none when the validation
    of the nodes (``report``) has warned of faces without nodes already."""
    code = "NODAL.UNCOVERED_FACES"
    if report is None or report.issues_with(code):
        return ()
    check = report.get("face_coverage")
    names = tuple(f["face"] for f in check.values["faces_far_from_nodes"][:20])
    return (Issue(code, Severity.WARNING, stage, check.message, names),) if names else ()


__all__ = ["BARE_SPACINGS", "BareFace", "bare_faces", "bare_warnings", "describe"]
