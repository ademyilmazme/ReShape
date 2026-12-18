"""Surface read-outs for the CAD repair workspace (``reshape.edit``): a face's own surface,
points on faces (tessellation vertices: they lie on their face) and distances to an untrimmed
surface."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface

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
    triangle lies inside its face's boundary, so the projection stays on the face."""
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
            for p in pts[face_of == f]:
                uv = sas.ValueOfUV(gp_Pnt(*map(float, p)), 1e-7)
                out.append(sas.Value(uv).Coord())
    return np.concatenate([corners, np.asarray(out, float).reshape(-1, 3)])


def surface_distance(surface, points: np.ndarray) -> np.ndarray:
    """Distance of each point to the untrimmed ``surface`` (its nearest orthogonal foot; inf
    where it has none)."""
    out = np.full(len(points), np.inf)
    with occ_guard("surface_distance"):
        pr = GeomAPI_ProjectPointOnSurf()
        for i, p in enumerate(np.asarray(points, float)):
            pr.Init(gp_Pnt(*map(float, p)), surface)
            if pr.NbPoints():
                out[i] = pr.LowerDistance()
    return out


__all__ = ["face_surface", "sample_faces", "surface_distance"]
