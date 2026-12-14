"""Small OpenCascade helpers shared by all benchmark modules.

Only exact kernel queries and the kernel tessellator are used here; no fitting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_OffsetSurface,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .types import MeshGT

SURFACE_TYPE_NAMES = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
    GeomAbs_BSplineSurface: "bspline",
    GeomAbs_BezierSurface: "bezier",
    GeomAbs_SurfaceOfRevolution: "revolution",
    GeomAbs_SurfaceOfExtrusion: "extrusion",
    GeomAbs_OffsetSurface: "offset",
}


def face_map(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    """1-based indexed map of the faces of ``shape`` (TopExp::MapShapes order)."""
    faces = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, faces)
    return faces


def edge_map(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    edges = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, edges)
    return edges


def surface_type(face) -> str:
    return SURFACE_TYPE_NAMES.get(BRepAdaptor_Surface(topods.Face(face)).GetType(), "other")


def volume_mm3(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    brepgprop.VolumeProperties(shape, props)
    return props.Mass()


def area_mm2(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    brepgprop.SurfaceProperties(shape, props)
    return props.Mass()


def bounding_box(shape: TopoDS_Shape, optimal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    box = Bnd_Box()
    if optimal:
        brepbndlib.AddOptimal(shape, box, False, False)
    else:
        brepbndlib.Add(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return np.array([xmin, ymin, zmin]), np.array([xmax, ymax, zmax])


def is_valid(shape: TopoDS_Shape) -> bool:
    return bool(BRepCheck_Analyzer(shape).IsValid())


def tessellate(
    shape: TopoDS_Shape,
    linear_deflection_mm: float,
    angular_deflection_rad: float = 0.5,
    *,
    relative: bool = False,
    clean: bool = True,
) -> MeshGT:
    """Kernel tessellation with exact per-triangle face labels.

    Nodes on shared edges are welded by exact coordinate equality, as an STL
    reader would weld them. Vertices lie on the exact surfaces (CAD-export case).
    """
    if clean:
        breptools.Clean(shape)
    BRepMesh_IncrementalMesh(shape, linear_deflection_mm, relative, angular_deflection_rad, True)
    faces = face_map(shape)
    points: list[np.ndarray] = []
    tris: list[np.ndarray] = []
    owner: list[np.ndarray] = []
    offset = 0
    for fi in range(1, faces.Size() + 1):
        face = topods.Face(faces.FindKey(fi))
        location = TopLoc_Location()
        tri = BRep_Tool.Triangulation(face, location)
        if tri is None:
            raise RuntimeError(f"face {fi} has no triangulation")
        trsf = location.Transformation()
        nodes = np.array(
            [tri.Node(n).Transformed(trsf).Coord() for n in range(1, tri.NbNodes() + 1)],
            dtype=np.float64,
        )
        t = np.array(
            [tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)], dtype=np.int64
        )
        if face.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        points.append(nodes)
        tris.append(t - 1 + offset)
        owner.append(np.full(len(t), fi, dtype=np.int64))
        offset += len(nodes)
    allpts = np.concatenate(points)
    unique, inverse = np.unique(allpts, axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[np.concatenate(tris)]
    return MeshGT(
        vertices=unique,
        triangles=triangles,
        face_ids=np.concatenate(owner),
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
        relative=relative,
    )


def write_step(shape: TopoDS_Shape, path: str | Path) -> None:
    Interface_Static.SetCVal("write.step.unit", "MM")
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise OSError(f"STEP write failed: {path}")


def read_step(path: str | Path) -> TopoDS_Shape:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise OSError(f"STEP read failed: {path}")
    reader.TransferRoots()
    return reader.OneShape()


def write_stl_binary(mesh: MeshGT, path: str | Path, vertices: np.ndarray | None = None) -> None:
    """Binary STL (float32, as CAD systems export). ``vertices`` overrides mesh.vertices."""
    v = np.asarray(mesh.vertices if vertices is None else vertices, dtype=np.float64)
    tri = v[mesh.triangles]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"] = n
    rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(b"ReShape benchmark binary STL".ljust(80, b" "))
        fh.write(np.uint32(len(tri)).tobytes())
        fh.write(rec.tobytes())
