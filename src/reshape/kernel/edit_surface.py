"""Surface read-outs for the CAD repair workspace (``reshape.edit``): a face's own surface,
points on faces (tessellation vertices: they lie on their face) and distances to an untrimmed
surface."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_ON
from OCC.Core.TopoDS import topods

from .guard import occ_guard
from .shapes import ShapeHandle
from .tessellate import tessellate

MAX_POINTS = 3_000  # points sampled inside the faces, at most (each is an exact distance query)


def face_surface(handle: ShapeHandle, face: int):
    """The OCC surface of face ``face`` (0-based; its location applied)."""
    with occ_guard("face_surface"):
        return BRep_Tool.Surface(handle.index.face(handle.index.faces[int(face)]))


def sample_faces(handle: ShapeHandle, faces, deflection_mm: float,
                 max_points: int = MAX_POINTS, inside=None) -> np.ndarray:  # fmt: skip
    """Points on the faces ``faces`` (0-based): the vertices of a tessellation with chord error
    ``deflection_mm`` (they lie on their faces) and, on ``inside`` (default: all of them), points
    inside its triangles placed by area (seeded; ``max_points`` at most) and projected onto their
    face's surface. A plane or a ruled face is meshed with boundary vertices only, and a mesh
    triangle of a curved face can stray from it (BRepMesh on a closed B-spline: 0.15 mm at
    0.01 mm deflection): the inside is sampled on the surface, never at triangle points. A
    triangle can reach past its face where the boundary is concave (the chords of a hole's circle
    cut into the hole), so a projected point outside the face's trimmed domain is dropped."""
    fm = tessellate(handle, max(float(deflection_mm), 1e-4), 0.2)
    keep = np.isin(fm.face_index, np.asarray(list(faces), np.int64))
    V, T, F = fm.vertices, fm.triangles, fm.face_index
    corners = V[np.unique(T[keep])] if keep.any() else np.zeros((0, 3))
    inner = list(faces) if inside is None else list(inside)
    sel = np.flatnonzero(np.isin(F, np.asarray(inner, np.int64))) if inner else np.zeros(0, int)
    if not len(sel):
        return corners
    a, b, c = V[T[sel, 0]], V[T[sel, 1]], V[T[sel, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        return corners
    rng = np.random.default_rng(0)
    k = rng.choice(len(sel), int(max_points), p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(len(k)))[:, None], rng.random(len(k))[:, None]
    pts = (1 - r1) * a[k] + r1 * (1 - r2) * b[k] + r1 * r2 * c[k]
    face_of = F[sel[k]]
    out = []
    with occ_guard("sample_faces"):
        for f in np.unique(face_of):
            sas = ShapeAnalysis_Surface(face_surface(handle, int(f)))
            face = handle.index.face(handle.index.faces[int(f)])
            cls = BRepTopAdaptor_FClass2d(topods.Face(face.Oriented(TopAbs_FORWARD)), 1e-9)
            for p in pts[face_of == f]:
                uv = sas.ValueOfUV(gp_Pnt(*map(float, p)), 1e-7)
                if cls.Perform(uv, True) in (TopAbs_IN, TopAbs_ON):
                    out.append(sas.Value(uv).Coord())
    return np.concatenate([corners, np.asarray(out, float).reshape(-1, 3)])


CLOSED_FORM = ("plane", "cylinder", "sphere", "torus")  # whole surfaces: the formula is exact


def surface_distance(surface, points: np.ndarray) -> np.ndarray:
    """Distance of each point to the untrimmed ``surface`` (its nearest orthogonal foot; inf
    where it has none). A bare plane, cylinder, sphere or torus is measured in closed form
    (``geometry.primitives.primitive_distance``; report 33, item 10), anything else (a cone:
    the formula ignores its other nappe; a torus with a tube larger than its ring: it ignores the
    inner sheet) by ``GeomAPI_ProjectPointOnSurf``."""
    from ..geometry.primitives import primitive_distance
    from .analytic import surface_primitive

    prim = surface_primitive(surface)
    if prim is not None and prim[0] == "torus" and prim[1]["r"] > prim[1]["R"]:
        prim = None
    if prim is not None and prim[0] in CLOSED_FORM and len(points):
        return np.abs(primitive_distance(prim[0], prim[1], np.asarray(points, float)))
    out = np.full(len(points), np.inf)
    with occ_guard("surface_distance"):
        pr = GeomAPI_ProjectPointOnSurf()
        for i, p in enumerate(np.asarray(points, float)):
            pr.Init(gp_Pnt(*map(float, p)), surface)
            if pr.NbPoints():
                out[i] = pr.LowerDistance()
    return out


__all__ = ["face_surface", "sample_faces", "surface_distance"]
