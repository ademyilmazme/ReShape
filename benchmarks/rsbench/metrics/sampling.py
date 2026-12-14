"""Surface sampling of B-Rep shapes.

Two samplers are provided.

``sample_brep_area_uniform``
    Area-uniform random samples. A fine kernel tessellation (the *evaluation
    deflection*) is built, triangles are drawn proportionally to their area and a
    barycentric point is drawn inside each. The point is then projected onto the
    exact (untrimmed) face surface with ``GeomAPI_ProjectPointOnSurf``, so every sample
    lies on the exact surface. The evaluation deflection is recorded as the
    measurement resolution: it bounds the error in the *area density* (not in the
    position of the samples), and it is the sagitta of the mesh used for drawing.

``sample_brep_uv_grid``
    Deterministic (u, v) grid on each face, kept where the point is inside the
    trimmed face (``BRepClass_FaceClassifier``). Exact positions; the density is not
    area-uniform across faces.

Cost: the projection runs one OpenCascade call per sample (about 20-50 us per
sample on analytic surfaces); 1e5 samples take a few seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_Surface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCC.Core.TopoDS import TopoDS_Shape, topods

from ..occ_utils import face_map, tessellate


@dataclass
class SurfaceSamples:
    """Points on the exact surface of a shape, with face ids and outward normals."""

    points: np.ndarray  # (n, 3)
    normals: np.ndarray  # (n, 3) outward unit normals (face orientation applied)
    face_ids: np.ndarray  # (n,) 1-based face index in face_map(shape)
    uv: np.ndarray  # (n, 2) parameters on the face surface
    method: str
    measurement_resolution_mm: float  # evaluation deflection (area-uniform) or 0 (grid)
    projection_shift_max_mm: float = 0.0  # largest move caused by the exact projection
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.points)

    def to_dict(self) -> dict:
        return {
            "n": len(self),
            "method": self.method,
            "measurement_resolution_mm": self.measurement_resolution_mm,
            "projection_shift_max_mm": self.projection_shift_max_mm,
            "notes": self.notes,
        }


def face_normal_at(face, u: float, v: float) -> np.ndarray:
    """Outward unit normal of a face at (u, v); NaN vector where undefined."""
    adaptor = BRepAdaptor_Surface(face)
    props = BRepLProp_SLProps(adaptor, u, v, 1, 1e-9)
    if not props.IsNormalDefined():
        return np.full(3, np.nan)
    n = np.array(props.Normal().Coord())
    return -n if face.Orientation() == TopAbs_REVERSED else n


def sample_brep_area_uniform(
    shape: TopoDS_Shape,
    n: int,
    *,
    evaluation_deflection_mm: float = 0.01,
    angular_deflection_rad: float = 0.2,
    seed: int = 0,
    project: bool = True,
) -> SurfaceSamples:
    """Area-uniform samples of ``shape`` lying on the exact surface (see module doc)."""
    mesh = tessellate(shape, evaluation_deflection_mm, angular_deflection_rad)
    tri = mesh.vertices[mesh.triangles]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(area), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1.0
    r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
    t = tri[pick]
    pts = t[:, 0] + r1[:, None] * (t[:, 1] - t[:, 0]) + r2[:, None] * (t[:, 2] - t[:, 0])
    fids = mesh.face_ids[pick]
    uv = np.zeros((n, 2))
    normals = np.zeros((n, 3))
    shift = 0.0
    faces = face_map(shape)
    for fi in np.unique(fids):
        face = topods.Face(faces.FindKey(int(fi)))
        surf: Geom_Surface = BRep_Tool.Surface(face)  # location already applied
        proj = GeomAPI_ProjectPointOnSurf()
        idx = np.nonzero(fids == fi)[0]
        for k in idx:
            proj.Init(gp_Pnt(*pts[k]), surf)
            if proj.NbPoints() == 0:
                continue
            u, v = proj.LowerDistanceParameters()
            q = surf.Value(u, v)
            qc = np.array(q.Coord())
            if project:
                shift = max(shift, float(np.linalg.norm(qc - pts[k])))
                pts[k] = qc
            uv[k] = (u, v)
            normals[k] = face_normal_at(face, u, v)
    return SurfaceSamples(
        points=pts,
        normals=normals,
        face_ids=fids,
        uv=uv,
        method="area_uniform_projected" if project else "area_uniform_mesh",
        measurement_resolution_mm=float(evaluation_deflection_mm),
        projection_shift_max_mm=shift,
        notes=[
            "area density follows the evaluation mesh; samples lie on the exact face surface",
            "projection is onto the untrimmed surface: samples next to a trim edge may leave",
            "the trim by at most the projection shift",
        ],
    )


def sample_brep_uv_grid(shape: TopoDS_Shape, nu: int = 20, nv: int = 20) -> SurfaceSamples:
    """Exact (u, v) grid samples inside the trimmed faces (cell-centred grid)."""
    pts, nrm, fids, uvs = [], [], [], []
    faces = face_map(shape)
    for fi in range(1, faces.Size() + 1):
        face = topods.Face(faces.FindKey(fi))
        umin, umax, vmin, vmax = breptools.UVBounds(face)
        adaptor = BRepAdaptor_Surface(face)
        # unbounded parameters (infinite planes never occur for B-Rep faces) are not handled
        us = umin + (np.arange(nu) + 0.5) / nu * (umax - umin)
        vs = vmin + (np.arange(nv) + 0.5) / nv * (vmax - vmin)
        for u in us:
            for v in vs:
                clf = BRepClass_FaceClassifier(face, gp_Pnt2d(float(u), float(v)), 1e-9)
                if clf.State() not in (TopAbs_IN, TopAbs_ON):
                    continue
                pts.append(adaptor.Value(float(u), float(v)).Coord())
                nrm.append(face_normal_at(face, float(u), float(v)))
                fids.append(fi)
                uvs.append((u, v))
    return SurfaceSamples(
        points=np.array(pts, dtype=np.float64).reshape(-1, 3),
        normals=np.array(nrm, dtype=np.float64).reshape(-1, 3),
        face_ids=np.array(fids, dtype=np.int64),
        uv=np.array(uvs, dtype=np.float64).reshape(-1, 2),
        method="uv_grid",
        measurement_resolution_mm=0.0,
        notes=["exact positions; density is uniform in (u, v), not in area"],
    )
