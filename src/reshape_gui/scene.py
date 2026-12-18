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
from OCC.Core.BRepTools import breptools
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
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Face, TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .icons import RAMP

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


def read_brep(path: str | os.PathLike[str]) -> TopoDS_Shape:
    """Read an OpenCascade BREP file (a version of the repair workspace); ``ValueError`` if it
    cannot be read."""
    shape = TopoDS_Shape()
    if not breptools.Read(shape, str(path), BRep_Builder()) or shape.IsNull():
        raise ValueError(f"cannot read BREP file {path}")
    return shape


def read_shape(path: str | os.PathLike[str]) -> TopoDS_Shape:
    """A STEP or BREP file (by its suffix)."""
    return read_brep(path) if str(path).lower().endswith((".brep", ".brp")) else read_step(path)


FACE, EDGE = TopAbs_FACE, TopAbs_EDGE


def face_map(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fmap)
    return fmap


def edge_map(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    emap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, emap)
    return emap


def compound(shapes: Any) -> TopoDS_Compound:
    """One compound of ``shapes`` (an overlay of edges)."""
    comp, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(comp)
    for s in shapes:
        bld.Add(comp, s)
    return comp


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
    # a triangle wound against its neighbours (a sliver of a tessellation) would bend the
    # averaged normals: align each with the sums at its corners, rewind it, average again
    flip = np.einsum("ij,ij->i", face_normal, acc[corners].sum(1)) < 0
    if flip.any():
        face_normal[flip] *= -1.0
        corners[flip] = corners[flip][:, [0, 2, 1]]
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


def _clip(poly: list, t: float, above: bool, cache: dict, pts: list, level: int) -> list:
    """Sutherland-Hodgman on a linear field: the part of ``poly`` with value >= ``t``
    (``above``) or <= ``t``. A point is ``(id, edge, position, value)``; ``edge`` is the original
    mesh edge it lies on (``(a, b)``, ``a < b``) or ``None`` for an original vertex. Points cut on
    the same original edge at the same threshold are shared (one vertex, smooth shading)."""
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        p_in = p[3] >= t if above else p[3] <= t
        q_in = q[3] >= t if above else q[3] <= t
        if p_in:
            out.append(p)
        if p_in == q_in:
            continue
        edge = p[1] or q[1]
        if p[1] is None and q[1] is None:
            edge = (min(p[0], q[0]), max(p[0], q[0]))
        key = (edge, level)
        if key not in cache:
            s = (t - p[3]) / (q[3] - p[3])
            pts.append(p[2] + s * (q[2] - p[2]))
            cache[key] = len(pts) - 1
        out.append((cache[key], edge, pts[cache[key]], t))
    return out


def band_split(vertices: np.ndarray, triangles: np.ndarray, groups: np.ndarray, values: np.ndarray,
               scale: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The mesh cut along the band boundaries of ``scale`` (the value is linear on each
    triangle): ``(vertices, triangles, groups, band)``, every new triangle in one band. A
    triangle whose corners share a band is kept as it is."""
    v = np.asarray(vertices, float)
    t = np.asarray(triangles, np.int64)
    g = np.asarray(groups, np.int64)
    f = np.asarray(values, float)
    corner = scale.band_of(f[t])
    simple = corner.min(1) == corner.max(1)
    tri, grp, band = [t[simple]], [g[simple]], [corner[simple, 0]]
    edges = scale.boundaries()
    pts: list = list(v)
    cache: dict = {}
    new_t, new_g, new_b = [], [], []
    for idx in np.flatnonzero(~simple).tolist():
        a, b, c = (int(x) for x in t[idx])
        base = [(n, None, v[n], f[n]) for n in (a, b, c)]
        for k in range(int(corner[idx].min()), int(corner[idx].max()) + 1):
            poly = base
            if k > 0:
                poly = _clip(poly, edges[k], True, cache, pts, k)
            if k < scale.intervals - 1 and len(poly) >= 3:
                poly = _clip(poly, edges[k + 1], False, cache, pts, k + 1)
            ids = [q[0] for q in poly]
            for m in range(1, len(ids) - 1):
                if len({ids[0], ids[m], ids[m + 1]}) == 3:
                    new_t.append((ids[0], ids[m], ids[m + 1]))
                    new_g.append(g[idx])
                    new_b.append(k)
    if new_t:
        tri.append(np.asarray(new_t, np.int64))
        grp.append(np.asarray(new_g, np.int64))
        band.append(np.asarray(new_b, np.int64))
    return np.asarray(pts, float), np.concatenate(tri), np.concatenate(grp), np.concatenate(band)


def banded_shape(
    vertices: np.ndarray, triangles: np.ndarray, groups: np.ndarray, values: np.ndarray, scale: Any
) -> tuple[TopoDS_Compound, list[tuple[TopoDS_Face, int]]]:
    """The mesh in the bands of ``scale`` (a ``legend.ContourScale``), cut exactly along the
    band boundaries (``band_split``): one triangulated face per band and the band's index.
    ``groups`` (one per triangle, e.g. the B-Rep face) limits the smoothing of vertex normals."""
    v, t, gr, band = band_split(vertices, triangles, groups, values, scale)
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


def band_colour(scale: Any, band: int) -> Quantity_Color:
    r, g, b = scale.band_rgb(band)
    return Quantity_Color(r, g, b, Quantity_TOC_sRGB)


def point_cloud(
    points: np.ndarray, values: np.ndarray, scale: Any, plain: str = ""
) -> AIS_PointCloud:
    """Points in the band colours of ``scale`` (the legend's colours), or all in ``plain``."""
    pts = np.asarray(points, float)
    if plain:
        colours, bands = [colour(plain)], [0] * len(pts)
    else:
        colours = [band_colour(scale, b) for b in range(scale.intervals)]
        bands = scale.band_of(values).tolist()
    array = Graphic3d_ArrayOfPoints(len(pts), True)
    for (x, y, z), b in zip(pts.tolist(), bands, strict=True):
        array.AddVertex(gp_Pnt(x, y, z), colours[b])
    cloud = AIS_PointCloud()
    cloud.SetPoints(array)
    return cloud


def bodies(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    """The bodies of a shape shown and hidden one by one: its solids, else its shells, else the
    shape itself."""
    for kind in (TopAbs_SOLID, TopAbs_SHELL):
        found, exp = [], TopExp_Explorer(shape, kind)
        while exp.More():
            found.append(exp.Current())
            exp.Next()
        if found:
            return found
    return [shape]


def body_rows(shape: TopoDS_Shape) -> list[tuple[str, str]]:
    """Type, counts and measures of one body."""
    kind = {TopAbs_SOLID: "solid", TopAbs_SHELL: "shell"}.get(shape.ShapeType(), "shape")
    fmap = face_map(shape)
    rows = [("Type", kind), ("Faces", str(fmap.Size()))]
    props = GProp_GProps()
    if kind == "solid":
        brepgprop.VolumeProperties(shape, props)
        rows.append(("Volume", f"{props.Mass():.5g} mm\u00b3"))
        props = GProp_GProps()
    brepgprop.SurfaceProperties(shape, props)
    rows.append(("Surface area", f"{props.Mass():.5g} mm\u00b2"))
    (x0, y0, z0), (x1, y1, z1) = shape_bounds(shape)
    rows.append(("Extent", f"{x1 - x0:.4g} x {y1 - y0:.4g} x {z1 - z0:.4g} mm"))
    return rows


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


# -- segmentation (Mode 1 inspection) ----------------------------------------------------------
SEGMENT_LINES_MAX = 60_000  # edge segments drawn per edge set
REGION_KINDS = {"plane": "Plane", "cylinder": "Cylinder", "cone": "Cone", "sphere": "Sphere",
                "torus": "Torus", "bspline": "B-spline (freeform)",
                "freeform": "None (stays faceted)"}  # fmt: skip


def region_colour(k: int) -> Quantity_Color:
    """Colour of region ``k``: hues a golden angle apart, so neighbours in numbering (and
    usually in space) differ clearly."""
    import colorsys

    r, g, b = colorsys.hsv_to_rgb((0.07 + 0.381966 * k) % 1.0, 0.55 + 0.25 * (k % 2), 0.92)
    return Quantity_Color(r, g, b, Quantity_TOC_sRGB)


def region_faces(
    vertices: np.ndarray, triangles: np.ndarray, labels: np.ndarray, regions: list[int]
) -> list[TopoDS_Face]:
    """One triangulated face per region of ``regions`` (smooth shading inside a region, an
    edge between regions). Above ``MAX_MESH_TRIANGLES`` triangles every region is thinned
    alike (every k-th triangle)."""
    V = np.asarray(vertices, float)
    T = np.asarray(triangles)
    L = np.asarray(labels)
    step = max(1, -(-len(T) // MAX_MESH_TRIANGLES))
    builder = BRep_Builder()
    out = []
    for r in regions:
        t = T[L == r][::step]
        out.append(_face_of(V, t, np.zeros(len(t), int), builder))
    return out


def polylines(pairs: np.ndarray) -> list[list[int]]:
    """Mesh edges (vertex index pairs) chained into polylines: walks start at vertices not of
    degree 2 (ends and branch points), then the closed loops that remain."""
    adj: dict[int, list[int]] = {}
    for a, b in np.asarray(pairs).tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    used: set[tuple[int, int]] = set()
    out: list[list[int]] = []

    def walk(v: int, w: int) -> list[int]:
        line = [v]
        while True:
            used.add((min(v, w), max(v, w)))
            line.append(w)
            if len(adj[w]) != 2:
                return line
            nxt = [x for x in adj[w] if (min(w, x), max(w, x)) not in used]
            if not nxt:
                return line
            v, w = w, nxt[0]

    starts = [v for v, n in adj.items() if len(n) != 2] + list(adj)
    for v in starts:
        for w in adj[v]:
            if (min(v, w), max(v, w)) not in used:
                out.append(walk(v, w))
    return out


def segment_lines(vertices: np.ndarray, pairs: np.ndarray) -> TopoDS_Compound | None:
    """Mesh edges ``pairs`` (vertex index pairs) as a compound of polygon edges, one per chained
    polyline (thinned above ``SEGMENT_LINES_MAX`` segments); ``None`` when there are none."""
    from OCC.Core.Poly import Poly_Polygon3D
    from OCC.Core.TopoDS import TopoDS_Edge

    P = np.asarray(pairs)
    if not len(P):
        return None
    P = P[:: max(1, -(-len(P) // SEGMENT_LINES_MAX))]
    V = np.asarray(vertices, float)
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for line in polylines(P):
        poly = Poly_Polygon3D(len(line), False)
        nodes = poly.ChangeNodes()
        for i, (x, y, z) in enumerate(V[line].tolist(), start=1):
            nodes.SetValue(i, gp_Pnt(x, y, z))
        edge = TopoDS_Edge()
        builder.MakeEdge(edge, poly)
        builder.Add(compound, edge)
    return compound


def compound_of(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for sh in shapes:
        builder.Add(compound, sh)
    return compound


def shape_edges(shape: TopoDS_Shape) -> TopoDS_Compound:
    """The edges of a shape as one compound (the face boundaries of a CAD result)."""
    from OCC.Core.TopAbs import TopAbs_EDGE

    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, m)
    for i in range(1, m.Size() + 1):
        builder.Add(compound, m.FindKey(i))
    return compound


def region_rows(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Property rows of one region of a segmentation (``api.mesh_segmentation``)."""
    err = row.get("max_error_mm")
    return [
        ("Region", f"R{row['region']}"),
        ("Surface type", REGION_KINDS.get(row["kind"], row["kind"])),
        ("Triangles", f"{row['n_triangles']:,}"),
        ("Area", f"{row['area_mm2']:.4g} mm²"),
        ("Fit error (max)", "—" if err is None else f"{err:.3g} mm"),
        ("Fit error (RMS)", "—" if err is None else f"{row['rms_error_mm']:.3g} mm"),
    ]
