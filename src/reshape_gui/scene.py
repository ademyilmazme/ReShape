# ruff: noqa: E501
"""Display-side OpenCascade helpers: reading a STEP shape for the viewer, turning plain arrays
into displayable shapes (a triangle mesh, contour bands, a coloured point cloud) and reading the
properties of a picked face. Everything computed (distances, fields, results) comes from
``reshape.api``; this module only draws it."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from OCC.Core.AIS import AIS_PointCloud
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCC.Core.gp import gp_Dir, gp_Pnt
from OCC.Core.GProp import GProp_GProps
from OCC.Core.Graphic3d import Graphic3d_ArrayOfPoints
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Poly import Poly_Triangle, Poly_Triangulation
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Face, TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .icons import RAMP

BANDS = 24
#: Largest mesh drawn whole; a bigger one is thinned (building a Poly_Triangulation is a Python loop).
MAX_MESH_TRIANGLES = 120_000

_SURFACE_NAMES = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
    GeomAbs_BezierSurface: "Bezier surface",
    GeomAbs_BSplineSurface: "B-spline surface",
    GeomAbs_SurfaceOfRevolution: "surface of revolution",
    GeomAbs_SurfaceOfExtrusion: "surface of extrusion",
}


def read_step(path: str | os.PathLike[str]) -> TopoDS_Shape:
    """Read a STEP file into a ``TopoDS_Shape``; raises ``ValueError`` if it cannot be read."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"cannot read STEP file {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"no shape in STEP file {path}")
    return shape


def colour(hex_color: str) -> Quantity_Color:
    h = hex_color.lstrip("#")
    return Quantity_Color(
        int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, Quantity_TOC_sRGB
    )


def ramp_rgb(t: float) -> tuple[float, float, float]:
    """The contour colour at ``t`` in [0, 1] (blue to red through green)."""
    t = min(max(t, 0.0), 1.0) * (len(RAMP) - 1)
    k = min(int(t), len(RAMP) - 2)
    f = t - k
    a, b = RAMP[k].lstrip("#"), RAMP[k + 1].lstrip("#")
    return tuple(  # type: ignore[return-value]
        (int(a[i : i + 2], 16) * (1 - f) + int(b[i : i + 2], 16) * f) / 255 for i in (0, 2, 4)
    )


def ramp_colour(t: float) -> Quantity_Color:
    r, g, b = ramp_rgb(t)
    return Quantity_Color(r, g, b, Quantity_TOC_sRGB)


def face_map(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fmap)
    return fmap


def shape_bounds(
    shape: TopoDS_Shape,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    box = Bnd_Box()
    brepbndlib.Add(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return (x0, y0, z0), (x1, y1, z1)


def _face_of(
    vertices: np.ndarray, triangles: np.ndarray, group: np.ndarray, builder: BRep_Builder
) -> TopoDS_Face:
    """One face carrying only a triangulation of ``triangles``. Vertices are shared only between
    triangles of the same ``group`` (a B-Rep face: smooth shading; one group per triangle: flat
    shading), so sharp edges are not smoothed over; the vertex normals are set explicitly."""
    t = np.asarray(triangles, dtype=np.int64)
    g = np.asarray(group, dtype=np.int64)
    span = int(g.max()) + 1
    keys = (t * span + g[:, None]).ravel()
    unique, inverse = np.unique(keys, return_inverse=True)
    corners = inverse.reshape(-1, 3)
    pos = vertices[unique // span]
    face_normal = np.cross(
        pos[corners[:, 1]] - pos[corners[:, 0]], pos[corners[:, 2]] - pos[corners[:, 0]]
    )
    acc = np.zeros((len(unique), 3))
    for k in range(3):
        np.add.at(acc, corners[:, k], face_normal)
    length = np.linalg.norm(acc, axis=1)
    normals = acc / np.where(length > 0.0, length, 1.0)[:, None]
    tri = Poly_Triangulation(len(unique), len(corners), False)
    tri.AddNormals()
    for k, ((x, y, z), (nx, ny, nz)) in enumerate(
        zip(pos.tolist(), normals.tolist(), strict=True), start=1
    ):
        tri.SetNode(k, gp_Pnt(x, y, z))
        tri.SetNormal(k, gp_Dir(nx, ny, nz) if (nx, ny, nz) != (0.0, 0.0, 0.0) else gp_Dir(0, 0, 1))
    for k, (a, b, c) in enumerate(corners.tolist(), start=1):
        tri.SetTriangle(k, Poly_Triangle(a + 1, b + 1, c + 1))
    face = TopoDS_Face()
    builder.MakeFace(face, tri)
    return face


def display_subset(triangles: np.ndarray, limit: int = MAX_MESH_TRIANGLES) -> np.ndarray:
    """``triangles`` thinned to at most ``limit`` rows (every k-th), so that building the display
    shape cannot stall the window for a very large mesh."""
    t = np.asarray(triangles)
    return t if len(t) <= limit else t[:: -(-len(t) // limit)]


def mesh_shape(vertices: np.ndarray, triangles: np.ndarray) -> TopoDS_Compound:
    """A displayable shape of a triangle mesh (one triangulated face, flat shading)."""
    t = display_subset(triangles)
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    face = _face_of(np.asarray(vertices, float), t, np.arange(len(t)), builder)
    builder.Add(compound, face)
    return compound


def nice_limit(value: float) -> float:
    """``value`` rounded up to 1, 1.25, 2, 2.5, 4, 5, 8 or 10 times a power of ten."""
    if not value > 0.0 or not math.isfinite(value):
        return 1.0
    e = 10.0 ** math.floor(math.log10(value))
    for m in (1.0, 1.25, 2.0, 2.5, 4.0, 5.0, 8.0, 10.0):
        if value <= m * e * (1 + 1e-9):
            return m * e
    return 10.0 * e


def banded_shape(
    vertices: np.ndarray,
    triangles: np.ndarray,
    groups: np.ndarray,
    values: np.ndarray,
    low: float,
    high: float,
) -> tuple[TopoDS_Compound, list[tuple[TopoDS_Face, int]]]:
    """The mesh split into contour bands: one triangulated face per band, the band's index in
    ``range(BANDS)`` of the colour ramp over [low, high] (the triangle's mean value decides).
    ``groups`` (one per triangle, e.g. the B-Rep face) limits the smoothing of vertex normals."""
    v = np.asarray(vertices, float)
    t = np.asarray(triangles, np.int64)
    gr = np.asarray(groups, np.int64)
    span = high - low if high > low else 1.0
    mean = np.asarray(values, float)[t].mean(axis=1)
    band = np.clip(((mean - low) / span * BANDS).astype(int), 0, BANDS - 1)
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    faces: list[tuple[TopoDS_Face, int]] = []
    for b in np.unique(band):
        pick = band == b
        face = _face_of(v, t[pick], gr[pick], builder)
        builder.Add(compound, face)
        faces.append((face, int(b)))
    return compound, faces


def band_colour(band: int) -> Quantity_Color:
    return ramp_colour((band + 0.5) / BANDS)


def point_cloud(points: np.ndarray, values: np.ndarray, low: float, high: float) -> AIS_PointCloud:
    """Points coloured by value on the contour ramp."""
    pts = np.asarray(points, float)
    span = high - low if high > low else 1.0
    array = Graphic3d_ArrayOfPoints(len(pts), True)
    for (x, y, z), val in zip(pts.tolist(), np.asarray(values, float).tolist(), strict=True):
        array.AddVertex(gp_Pnt(x, y, z), ramp_colour((val - low) / span))
    cloud = AIS_PointCloud()
    cloud.SetPoints(array)
    return cloud


def face_info(shape: TopoDS_Shape, face: TopoDS_Shape, index: int) -> list[tuple[str, str]]:
    """Ordered (name, value) rows describing a picked face of ``shape``."""
    f = topods.Face(face)
    surf = BRepAdaptor_Surface(f, True)
    kind = surf.GetType()
    props = GProp_GProps()
    brepgprop.SurfaceProperties(f, props)
    c = props.CentreOfMass()
    (x0, y0, z0), (x1, y1, z1) = shape_bounds(f)
    rows = [
        ("Face", f"#{index}"),
        ("Surface type", _SURFACE_NAMES.get(kind, "other")),
        ("Area", f"{props.Mass():.4g} mm²"),
        ("Centroid", f"({c.X():.4g}, {c.Y():.4g}, {c.Z():.4g}) mm"),
        ("Extent", f"{x1 - x0:.4g} x {y1 - y0:.4g} x {z1 - z0:.4g} mm"),
    ]
    if kind == GeomAbs_Cylinder:
        rows.append(("Radius", f"{surf.Cylinder().Radius():.5g} mm"))
    elif kind == GeomAbs_Sphere:
        rows.append(("Radius", f"{surf.Sphere().Radius():.5g} mm"))
    elif kind == GeomAbs_Cone:
        cone = surf.Cone()
        rows.append(("Semi-angle", f"{math.degrees(cone.SemiAngle()):.4g}°"))
    elif kind == GeomAbs_Torus:
        torus = surf.Torus()
        rows.append(("Radii", f"{torus.MajorRadius():.5g} / {torus.MinorRadius():.5g} mm"))
    elif kind == GeomAbs_Plane:
        n = surf.Plane().Axis().Direction()
        rows.append(("Normal", f"({n.X():.3f}, {n.Y():.3f}, {n.Z():.3f})"))
    return rows


def as_face(shape: Any) -> TopoDS_Shape | None:
    """The picked object as a face, or ``None`` if it is another shape type."""
    return shape if shape.ShapeType() == TopAbs_FACE else None
