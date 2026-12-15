"""Face meshes with (u, v) and node-to-face association by exact projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from rsbench.occ_utils import face_map


@dataclass
class FaceMesh:
    V: np.ndarray  # (n, 3) nominal points on the face surface
    UV: np.ndarray  # (n, 2) surface parameters
    T: np.ndarray  # (t, 3) 0-based triangles (orientation as stored by OCC, not flipped)


def face_meshes(shape: TopoDS_Shape, lin_mm: float, ang_rad: float = 0.3) -> list[FaceMesh]:
    breptools.Clean(shape)
    BRepMesh_IncrementalMesh(
        shape, lin_mm, False, ang_rad, False
    )  # serial: parallel meshing stalled
    fm = face_map(shape)
    out = []
    for i in range(1, fm.Size() + 1):
        face = topods.Face(fm.FindKey(i))
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(face, loc)
        if tri is None:
            raise RuntimeError(f"face {i} has no triangulation")
        trsf = loc.Transformation()
        V = np.array(
            [tri.Node(k).Transformed(trsf).Coord() for k in range(1, tri.NbNodes() + 1)], float
        )
        UV = np.array([tri.UVNode(k).Coord() for k in range(1, tri.NbNodes() + 1)], float)
        T = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)], np.int64) - 1
        out.append(FaceMesh(V, UV, T))
    return out


@dataclass
class Association:
    node: np.ndarray  # (m,) node index (row of X)
    face: np.ndarray  # (m,) 0-based face index
    u: np.ndarray
    v: np.ndarray
    dist: np.ndarray  # exact distance node -> untrimmed face surface
    mesh_dist: np.ndarray  # distance node -> face tessellation

    def for_face(self, f: int) -> np.ndarray:
        return np.flatnonzero(self.face == f)


def project_points(
    surface, X: np.ndarray, urange, vrange
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest point parameters and distance of ``X`` on a ``Geom_Surface``."""
    n = len(X)
    u = np.full(n, np.nan)
    v = np.full(n, np.nan)
    d = np.full(n, np.inf)
    for i in range(n):
        proj = GeomAPI_ProjectPointOnSurf(
            gp_Pnt(*X[i].tolist()), surface, urange[0], urange[1], vrange[0], vrange[1]
        )
        if proj.NbPoints() > 0:
            u[i], v[i] = proj.LowerDistanceParameters()
            d[i] = proj.LowerDistance()
    return u, v, d


def associate(
    X: np.ndarray,
    surfaces: list,
    ranges: list,
    meshes: list[FaceMesh],
    tol_mm: float,
    mesh_slack_mm: float,
) -> Association:
    """Assign each node to every face within ``tol_mm`` (shared-edge nodes get both faces).

    A node qualifies for a face if its distance to the face tessellation is at most
    ``tol_mm + mesh_slack_mm`` (this respects the trimming) and its exact distance to the face
    surface is at most ``tol_mm``. ``surfaces[f]`` is a ``Geom_Surface``, ``ranges[f]`` its
    ``(urange, vrange)``.
    """
    nodes, faces, us, vs, ds, mds = [], [], [], [], [], []
    margin = tol_mm + mesh_slack_mm
    for f, (surf, (ur, vr), mesh) in enumerate(zip(surfaces, ranges, meshes, strict=True)):
        lo, hi = mesh.V.min(axis=0) - margin, mesh.V.max(axis=0) + margin
        cand = np.flatnonzero(np.all((X >= lo) & (X <= hi), axis=1))
        if len(cand) == 0:
            continue
        tm = trimesh.Trimesh(mesh.V, mesh.T, process=False)
        _, md, _ = trimesh.proximity.closest_point(tm, X[cand])
        keep = md <= margin
        cand, md = cand[keep], md[keep]
        if len(cand) == 0:
            continue
        u, v, d = project_points(surf, X[cand], ur, vr)
        ok = d <= tol_mm
        nodes.append(cand[ok])
        faces.append(np.full(int(ok.sum()), f, np.int64))
        us.append(u[ok])
        vs.append(v[ok])
        ds.append(d[ok])
        mds.append(md[ok])
    cat = np.concatenate
    if not nodes:
        z = np.zeros(0)
        return Association(z.astype(np.int64), z.astype(np.int64), z, z, z, z)
    return Association(cat(nodes), cat(faces), cat(us), cat(vs), cat(ds), cat(mds))


def refine_mesh(mesh: FaceMesh, patch, h_mm: float, max_iter: int = 40) -> FaceMesh:
    """Bisect the longest edge of every triangle whose longest edge exceeds ``h_mm``.

    Needed because a kernel tessellation of a flat face has no interior vertices, while the
    morphed face may bend; evaluating the deformed mesh then misses the bow. New vertices are
    placed at the (u, v) midpoint of the edge and evaluated on the nominal patch. Longest-edge
    bisection keeps needle triangles from exploding in number. T-junctions at unsplit
    neighbours are tolerated (the chord error is measured and reported by the caller).
    """
    V, UV, T = mesh.V, mesh.UV, mesh.T
    for _ in range(max_iter):
        idx = np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)  # (t, 3, 2)
        el = np.linalg.norm(V[idx[:, :, 0]] - V[idx[:, :, 1]], axis=2)  # (t, 3)
        k = el.argmax(axis=1)
        split = el.max(axis=1) > h_mm
        if not split.any():
            break
        keep, sp_t, sk = T[~split], T[split], k[split]
        n = len(sp_t)
        r = np.arange(n)
        a = sp_t[r, sk]
        b = sp_t[r, (sk + 1) % 3]
        c = sp_t[r, (sk + 2) % 3]
        edges = np.sort(np.c_[a, b], axis=1)
        uniq, inv = np.unique(edges, axis=0, return_inverse=True)
        inv = inv.ravel()
        mid_uv = 0.5 * (UV[uniq[:, 0]] + UV[uniq[:, 1]])
        mid_v = patch.evaluate(mid_uv[:, 0], mid_uv[:, 1])
        m = len(V) + inv
        V = np.vstack([V, mid_v])
        UV = np.vstack([UV, mid_uv])
        T = np.vstack([keep, np.c_[a, m, c], np.c_[m, b, c]])
    return FaceMesh(V, UV, T)
