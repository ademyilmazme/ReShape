"""Face-labelled tessellation as NumPy arrays (for bulk nodal-proximity checks).

Modelled on ``rsbench.occ_utils.tessellate`` (re-implemented, not imported). Differences:
the shape is tessellated on a *copy*, so the reference never receives a triangulation (05:
the reference shape is never mutated); a face without triangulation is an error instead of an
``AttributeError``; the arrays are read-only; face labels are 0-based and equal the
``TopologyIndex`` face order. Nodes on shared edges are welded by exact coordinate equality,
as an STL reader would weld them (OpenCascade builds shared edge nodes once).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from ..core.errors import KernelError
from .guard import check_done, occ_guard
from .shapes import ShapeHandle


@dataclass(frozen=True, slots=True)
class FaceMesh:
    """Welded triangle mesh whose triangles carry the index of their B-Rep face."""

    vertices: np.ndarray  # (n, 3) float64, mm
    triangles: np.ndarray  # (m, 3) int64, outward-oriented per face orientation
    face_index: np.ndarray  # (m,) int64, 0-based ``TopologyIndex`` face index
    linear_deflection_mm: float
    angular_deflection_rad: float
    n_faces: int


def _frozen(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def tessellate(
    shape: ShapeHandle | TopoDS_Shape,
    linear_deflection_mm: float,
    angular_deflection_rad: float = 0.5,
    *,
    parallel: bool = False,
) -> FaceMesh:
    """Tessellate a copy of ``shape`` and return numpy arrays with per-triangle face labels.

    ``parallel`` enables OCC's internal parallel meshing; it is off by default because it can
    change the order of results (05 section 5).
    """
    if not linear_deflection_mm > 0:
        raise ValueError("linear_deflection_mm must be positive")
    raw = shape.shape if isinstance(shape, ShapeHandle) else shape
    with occ_guard("tessellate"):
        copier = BRepBuilderAPI_Copy(raw, True, False)
        check_done(copier, "tessellate")
        work = copier.Shape()
        BRepMesh_IncrementalMesh(
            work, float(linear_deflection_mm), False, float(angular_deflection_rad), parallel
        )
        fmap = TopTools_IndexedMapOfShape()
        topexp.MapShapes(work, TopAbs_FACE, fmap)
        points: list[np.ndarray] = []
        tris: list[np.ndarray] = []
        owner: list[np.ndarray] = []
        offset = 0
        for fi in range(fmap.Size()):
            face = topods.Face(fmap.FindKey(fi + 1))
            location = TopLoc_Location()
            tri = BRep_Tool.Triangulation(face, location)
            if tri is None:
                raise KernelError.create(
                    "KERNEL.TESSELLATION_FAILED",
                    f"tessellate: face {fi + 1} has no triangulation",
                    entities=(f"ref:F{fi + 1}",),
                )
            trsf = location.Transformation()
            nodes = np.array(
                [tri.Node(n).Transformed(trsf).Coord() for n in range(1, tri.NbNodes() + 1)],
                dtype=np.float64,
            ).reshape(-1, 3)
            t = np.array(
                [tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)], dtype=np.int64
            ).reshape(-1, 3)
            if face.Orientation() == TopAbs_REVERSED:
                t = t[:, [0, 2, 1]]
            points.append(nodes)
            tris.append(t - 1 + offset)
            owner.append(np.full(len(t), fi, dtype=np.int64))
            offset += len(nodes)
    if not points:
        raise KernelError.create("KERNEL.TESSELLATION_FAILED", "tessellate: the shape has no faces")
    all_points = np.concatenate(points)
    unique, inverse = np.unique(all_points, axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[np.concatenate(tris)]
    return FaceMesh(
        vertices=_frozen(unique),
        triangles=_frozen(triangles),
        face_index=_frozen(np.concatenate(owner)),
        linear_deflection_mm=float(linear_deflection_mm),
        angular_deflection_rad=float(angular_deflection_rad),
        n_faces=fmap.Size(),
    )
