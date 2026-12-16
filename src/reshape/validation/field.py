"""Deviation fields for display: the result's surface coloured by a per-vertex scalar.

The scalar is the signed distance of every vertex of the result's tessellation to a target
triangle mesh (Modes 1 and 2: the input STL; positive outside the target, negative inside it)
or, for a nodal field (Mode 3), the displacement magnitude carried to the result's vertices.
Everything is returned as plain NumPy arrays so that a front end can draw it without any
knowledge of the kernel. This is a visual aid: the accuracy claim of a run stays with the
validation report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..kernel import bounding_box, read_step, tessellate
from ..mesh import TriangleIndex

#: Vertices of the result tessellation above which the deflection is relaxed.
MAX_VERTICES = 20_000
#: Linear deflection of the display tessellation as a fraction of the bounding-box diagonal.
DEFLECTION_FRACTION = 1.0 / 400.0
IDW_NEIGHBOURS = 4


@dataclass(frozen=True, slots=True)
class DeviationField:
    """Triangle mesh of the result with one value per vertex. Units: millimetres."""

    vertices: np.ndarray  # (n, 3) float64
    triangles: np.ndarray  # (m, 3) int64
    face_index: (
        np.ndarray
    )  # (m,) int64, 0-based B-Rep face of each triangle (smooth shading per face)
    values: np.ndarray  # (n,) float64, signed distance or displacement magnitude
    kind: str  # "distance" (to a target mesh) or "displacement" (nodal field magnitude)
    signed: bool
    minimum: float
    maximum: float
    mean_abs: float
    rms: float
    p95_abs: float
    linear_deflection_mm: float

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)


def statistics(values: np.ndarray) -> dict[str, float]:
    """Minimum, maximum, mean |v|, RMS and 95th percentile of |v| of a value array."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"minimum": 0.0, "maximum": 0.0, "mean_abs": 0.0, "rms": 0.0, "p95_abs": 0.0}
    a = np.abs(v)
    return {
        "minimum": float(v.min()),
        "maximum": float(v.max()),
        "mean_abs": float(a.mean()),
        "rms": float(np.sqrt(np.mean(v * v))),
        "p95_abs": float(np.percentile(a, 95.0)),
    }


def result_surface(
    step_file: str | Path, linear_deflection_mm: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Tessellation (vertices, triangles, face index per triangle, deflection used) of a STEP file.

    The default deflection is 1/400 of the bounding-box diagonal and is doubled (at most five
    times) while the mesh has more than ``MAX_VERTICES`` vertices.
    """
    handle = read_step(Path(step_file)).handle
    diag = bounding_box(handle).diagonal
    lin = (
        float(linear_deflection_mm)
        if linear_deflection_mm
        else max(diag * DEFLECTION_FRACTION, 1e-4)
    )
    for _ in range(6):
        mesh = tessellate(handle, lin)
        if len(mesh.vertices) <= MAX_VERTICES or linear_deflection_mm:
            break
        lin *= 2.0
    return np.array(mesh.vertices), np.array(mesh.triangles), np.array(mesh.face_index), lin


def signed_distance_to_mesh(
    points: np.ndarray,
    target_vertices: np.ndarray,
    target_triangles: np.ndarray,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> np.ndarray:
    """Distance of each point to the nearest triangle, negative on the inner side of the
    target's (outward) triangle normal."""
    tv = np.asarray(target_vertices, dtype=np.float64)
    tt = np.asarray(target_triangles, dtype=np.int64)
    index = TriangleIndex(tv, tt)
    near = index.nearest(points, cancel_check=cancel_check)
    a, b, c = tv[tt[near.triangle, 0]], tv[tt[near.triangle, 1]], tv[tt[near.triangle, 2]]
    normal = np.cross(b - a, c - a)
    norm = np.linalg.norm(normal, axis=1)
    norm[norm == 0.0] = 1.0
    normal = normal / norm[:, None]
    side = np.einsum("ij,ij->i", np.asarray(points, dtype=np.float64) - near.point, normal)
    return np.where(side < 0.0, -near.distance, near.distance)


def displacement_magnitude_at(
    points: np.ndarray, nodes: np.ndarray, displacements: np.ndarray
) -> np.ndarray:
    """Magnitude of the nodal displacement carried to ``points`` by inverse-distance weighting
    of the nearest nodes (``nodes`` are the positions the displacements belong to)."""
    nodes = np.asarray(nodes, dtype=np.float64)
    mag = np.linalg.norm(np.asarray(displacements, dtype=np.float64), axis=1)
    k = min(IDW_NEIGHBOURS, len(nodes))
    dist, idx = cKDTree(nodes).query(np.asarray(points, dtype=np.float64), k=k)
    if k == 1:
        return mag[np.asarray(idx).reshape(-1)]
    w = 1.0 / np.maximum(dist, 1e-12)
    return (w * mag[idx]).sum(axis=1) / w.sum(axis=1)


def mesh_deviation_field(
    step_file: str | Path,
    target_vertices: np.ndarray,
    target_triangles: np.ndarray,
    *,
    linear_deflection_mm: float | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> DeviationField:
    """The result's surface coloured by its signed distance to a target triangle mesh."""
    v, t, faces, lin = result_surface(step_file, linear_deflection_mm)
    values = signed_distance_to_mesh(
        v, target_vertices, target_triangles, cancel_check=cancel_check
    )
    return DeviationField(
        v, t, faces, values, "distance", True, linear_deflection_mm=lin, **statistics(values)
    )


def nodal_displacement_field(
    step_file: str | Path,
    nodes: np.ndarray,
    displacements: np.ndarray,
    *,
    linear_deflection_mm: float | None = None,
) -> DeviationField:
    """The result's surface coloured by the displacement magnitude of a nodal field. The
    displaced nodes (``nodes + displacements``) are where the result lies."""
    v, t, faces, lin = result_surface(step_file, linear_deflection_mm)
    moved = np.asarray(nodes, dtype=np.float64) + np.asarray(displacements, dtype=np.float64)
    values = displacement_magnitude_at(v, moved, displacements)
    return DeviationField(
        v, t, faces, values, "displacement", False, linear_deflection_mm=lin, **statistics(values)
    )


@dataclass(frozen=True, slots=True)
class MeshArrays:
    """A triangle mesh as arrays with its summary (counts, bounding box, watertightness)."""

    vertices: np.ndarray  # (n, 3) float64, mm
    triangles: np.ndarray  # (m, 3) int64
    summary: dict[str, object]


@dataclass(frozen=True, slots=True)
class PointField:
    """A nodal field as arrays: positions, displacements and magnitudes (mm)."""

    points: np.ndarray  # (n, 3)
    displacement: np.ndarray  # (n, 3)
    magnitude: np.ndarray  # (n,)
    summary: dict[str, object]


def bounds_of(points: np.ndarray) -> dict[str, list[float]]:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return {"min": p.min(axis=0).tolist(), "max": p.max(axis=0).tolist()}


def point_field(points: np.ndarray, displacement: np.ndarray) -> PointField:
    """A ``PointField`` of nodal positions and displacements (magnitudes and summary derived)."""
    mag = np.linalg.norm(np.asarray(displacement, dtype=np.float64), axis=1)
    summary = {"n_nodes": int(len(mag)), "bounds": bounds_of(points), **statistics(mag)}
    return PointField(points, displacement, mag, summary)
