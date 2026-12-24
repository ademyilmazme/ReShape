"""Face-labelled tessellation as NumPy arrays (for bulk nodal-proximity checks).

Modelled on ``rsbench.occ_utils.tessellate`` (re-implemented, not imported). Differences:
the shape is tessellated on a *copy*, so the reference never receives a triangulation (05:
the reference shape is never mutated); a face without triangulation is an error instead of an
``AttributeError``; the arrays are read-only; face labels are 0-based and equal the
``TopologyIndex`` face order. Nodes on shared edges are welded by exact coordinate equality,
as an STL reader would weld them (OpenCascade builds shared edge nodes once).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.gp import gp_Pnt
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
    uv: np.ndarray  # (m, 3, 2): the triangles' corners in the parameters of their faces' surfaces
    linear_deflection_mm: float
    angular_deflection_rad: float
    n_faces: int
    requested_angular_rad: float = 0.0  # differs from the used value after a fallback
    fallback_faces: tuple[int, ...] = ()  # 0-based faces that needed the larger angle


def _frozen(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


#: Larger angular deflections tried (in this order) when OpenCascade's mesher leaves a face
#: without triangulation (VS5: SimJEB 121 face 68, a B-spline face the mesher drops at angular
#: deflection 0.2 and meshes at 0.5). The linear deflection is never relaxed.
ANGULAR_FALLBACKS_RAD = (0.35, 0.5, 1.0)
#: Parts of the linear deflection tried when no angle helps: a strip of a torus with a corner of 12
#: degrees in its parameter plane is meshed at 0.05 mm and at 0.01 mm, but not at 0.02 mm (report
#: 39: SimJEB 205, where a valid face was given up for facets).
LINEAR_FALLBACKS = (0.5, 0.25, 0.125)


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
    first_error: KernelError | None = None
    for k, ang in enumerate((angular_deflection_rad, *ANGULAR_FALLBACKS_RAD)):
        if k and ang <= angular_deflection_rad:
            continue
        try:
            mesh = _tessellate_once(shape, linear_deflection_mm, ang, parallel)
        except KernelError as exc:
            if "no triangulation" not in str(exc):
                raise
            first_error = first_error or exc
            continue
        if k == 0:
            return replace(mesh, requested_angular_rad=angular_deflection_rad)
        missing = _faces_missing(shape, linear_deflection_mm, angular_deflection_rad)
        return replace(mesh, requested_angular_rad=angular_deflection_rad, fallback_faces=missing)
    assert first_error is not None
    missing = _faces_missing(shape, linear_deflection_mm, angular_deflection_rad)
    alone = _faces(shape, missing)
    for part in LINEAR_FALLBACKS:
        lin = part * linear_deflection_mm
        if any(_faces_missing(f, lin, angular_deflection_rad) for f in alone):
            continue  # (it costs little to ask the faces themselves first)
        try:
            mesh = _tessellate_once(shape, lin, angular_deflection_rad, parallel)
        except KernelError:
            continue
        return replace(mesh, requested_angular_rad=angular_deflection_rad, fallback_faces=missing)
    raise first_error


def _faces(shape, which: tuple[int, ...]) -> list[TopoDS_Shape]:
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape.shape if isinstance(shape, ShapeHandle) else shape, TopAbs_FACE, fmap)
    return [fmap.FindKey(i + 1) for i in which]


def _faces_missing(shape, lin: float, ang: float) -> tuple[int, ...]:
    """0-based faces without triangulation at the requested angle (for the fallback record)."""
    raw = shape.shape if isinstance(shape, ShapeHandle) else shape
    with occ_guard("tessellate"):
        work = BRepBuilderAPI_Copy(raw, True, False).Shape()
        BRepMesh_IncrementalMesh(work, float(lin), False, float(ang), False)
        fmap = TopTools_IndexedMapOfShape()
        topexp.MapShapes(work, TopAbs_FACE, fmap)
        return tuple(
            i for i in range(fmap.Size())
            if BRep_Tool.Triangulation(topods.Face(fmap.FindKey(i + 1)), TopLoc_Location()) is None
        )  # fmt: skip


def _tessellate_once(
    shape: ShapeHandle | TopoDS_Shape,
    linear_deflection_mm: float,
    angular_deflection_rad: float,
    parallel: bool,
) -> FaceMesh:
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
        params: list[np.ndarray] = []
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
            nodes = np.array(tri.MapNodeArray().to_numpy_array(), float).reshape(-1, 3)
            if not location.IsIdentity():
                trsf = location.Transformation()
                nodes = np.array([gp_Pnt(*p).Transformed(trsf).Coord() for p in nodes.tolist()])
            t = np.array(tri.MapTriangleArray().to_numpy_array(), np.int64).reshape(-1, 3) - 1
            if face.Orientation() == TopAbs_REVERSED:
                t = t[:, [0, 2, 1]]
            params.append(np.array(tri.MapUVNodeArray().to_numpy_array(), float).reshape(-1, 2)[t])
            points.append(nodes)
            tris.append(t + offset)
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
        uv=_frozen(np.concatenate(params)),
        linear_deflection_mm=float(linear_deflection_mm),
        angular_deflection_rad=float(angular_deflection_rad),
        n_faces=fmap.Size(),
    )
