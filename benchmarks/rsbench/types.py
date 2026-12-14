"""Data contracts shared by the generator, the deformation tools and the metrics.

Units are millimetres throughout. B-Rep faces are identified by their 1-based
index in ``occ_utils.face_map(shape)`` (OpenCascade ``TopExp::MapShapes`` order),
which is stable for a given shape object and for a shape re-read from the same
STEP file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FaceGT:
    """Ground truth for one B-Rep face."""

    index: int  # 1-based face index in face_map(shape)
    # plane, cylinder, cone, sphere, torus, bspline, bezier, revolution, extrusion, offset, other
    surface_type: str
    params: dict[str, Any] = field(default_factory=dict)  # exact analytic parameters
    area_mm2: float = 0.0
    feature_id: str | None = None  # feature that created the face, if any
    role: str = "primary"  # primary, fillet, chamfer, ...


@dataclass
class EdgeGT:
    """Ground truth for one B-Rep edge between two faces."""

    index: int  # 1-based edge index in edge_map(shape)
    faces: tuple[int, ...]  # adjacent face indices (usually two)
    continuity: str  # "C0" (sharp), "G1" (tangent), "G2", or "seam"
    dihedral_deg: float | None = None  # angle between the face normals at the edge midpoint


@dataclass
class FeatureGT:
    """Ground truth for one modelling feature (Design Intent)."""

    feature_id: str
    kind: str  # extrude, revolve, hole, slot, pocket, fillet, chamfer, pattern, ...
    params: dict[str, Any] = field(default_factory=dict)
    faces: tuple[int, ...] = ()


@dataclass
class MeshGT:
    """Triangle mesh with exact per-triangle face labels.

    ``face_ids[t]`` is the 1-based B-Rep face index that triangle ``t`` was
    generated from. Vertices of OpenCascade tessellations lie on the exact
    surface; ``deflection_mm`` is the requested chord deviation.
    """

    vertices: np.ndarray  # (n, 3) float64
    triangles: np.ndarray  # (m, 3) int64
    face_ids: np.ndarray  # (m,) int64
    linear_deflection_mm: float = 0.0
    angular_deflection_rad: float = 0.0
    relative: bool = False

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.triangles = np.asarray(self.triangles, dtype=np.int64)
        self.face_ids = np.asarray(self.face_ids, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if self.triangles.ndim != 2 or self.triangles.shape[1] != 3:
            raise ValueError("triangles must have shape (m, 3)")
        if self.face_ids.shape != (self.triangles.shape[0],):
            raise ValueError("face_ids must have one entry per triangle")


@dataclass
class PartGT:
    """A synthetic or curated benchmark part with its ground truth."""

    part_id: str
    family: str
    params: dict[str, Any]
    faces: list[FaceGT]
    edges: list[EdgeGT]
    features: list[FeatureGT]
    volume_mm3: float
    area_mm2: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    seed: int | None = None
    units: str = "mm"
    notes: list[str] = field(default_factory=list)

    @property
    def diagonal_mm(self) -> float:
        return float(np.linalg.norm(np.subtract(self.bbox_max, self.bbox_min)))
