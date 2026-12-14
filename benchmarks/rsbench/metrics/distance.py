"""Point-to-surface distances and their one-sided / bidirectional statistics.

Targets may be a mesh (``MeshGT``, ``trimesh.Trimesh`` or ``(vertices, triangles)``),
an OpenCascade shape (exact) or a point cloud (nearest sample, no interpolation).

Cost notes
- mesh targets: ``trimesh.proximity.closest_point`` (rtree candidate search, exact
  point-triangle distance); fast for regular meshes, slower for needle-heavy CAD
  tessellations (see experiment E9);
- B-Rep targets: ``BRepExtrema_DistShapeShape`` per point, exact on the trimmed faces;
  roughly 0.1-2 ms per point depending on face count, so use it for sets of up to
  about 1e4 points and use a fine mesh beyond that (adds the mesh deflection to the
  measurement resolution).

Conventions
- Hausdorff: maximum of the two sampled one-sided maxima (a lower bound of the true
  Hausdorff distance; the gap is bounded by the sample spacing times a slope term).
- Chamfer: unsquared L2 distance, mean of the two directional means
  ``0.5 * (mean d(A->B) + mean d(B->A))``. Not comparable with published values that
  square, sum or rescale the distances.
- RMS (symmetric): ``sqrt(0.5 * (rms_ab^2 + rms_ba^2))``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import trimesh
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_IN
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shape, topods
from scipy.spatial import cKDTree

from ..occ_utils import area_mm2, bounding_box
from ..tolerances import InputCharacteristics, tier_report
from ..types import MeshGT
from .sampling import SurfaceSamples, face_normal_at, sample_brep_area_uniform

PERCENTILES = (50.0, 90.0, 95.0, 99.0, 99.9)

CONVENTIONS = {
    "chamfer": "unsquared L2, 0.5*(mean d(A->B) + mean d(B->A))",
    "hausdorff": "max(max d(A->B), max d(B->A)) over samples (lower bound of the true value)",
    "rms": "sqrt(0.5*(rms_ab^2 + rms_ba^2))",
}


@dataclass
class DistanceStats:
    n: int
    rms: float
    mean: float
    max: float
    percentiles: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def one_sided_stats(d: np.ndarray) -> DistanceStats:
    d = np.abs(np.asarray(d, dtype=np.float64))
    if d.size == 0:
        raise ValueError("no distances")
    return DistanceStats(
        n=int(d.size),
        rms=float(np.sqrt(np.mean(d**2))),
        mean=float(d.mean()),
        max=float(d.max()),
        percentiles={f"p{p:g}": float(np.percentile(d, p)) for p in PERCENTILES},
    )


@dataclass
class BidirectionalDistance:
    a_to_b: DistanceStats
    b_to_a: DistanceStats
    hausdorff_mm: float
    chamfer_mm: float
    rms_mm: float
    measurement_resolution_mm: float
    sampling_spacing_mm: dict[str, float] = field(default_factory=dict)
    conventions: dict[str, str] = field(default_factory=lambda: dict(CONVENTIONS))
    verdicts: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bidirectional_stats(
    d_ab: np.ndarray,
    d_ba: np.ndarray,
    *,
    measurement_resolution_mm: float = 0.0,
    sampling_spacing_mm: dict[str, float] | None = None,
    characteristics: InputCharacteristics | None = None,
) -> BidirectionalDistance:
    """Combine two directional distance arrays; adds tier verdicts if characteristics given."""
    sa, sb = one_sided_stats(d_ab), one_sided_stats(d_ba)
    out = BidirectionalDistance(
        a_to_b=sa,
        b_to_a=sb,
        hausdorff_mm=max(sa.max, sb.max),
        chamfer_mm=0.5 * (sa.mean + sb.mean),
        rms_mm=math.sqrt(0.5 * (sa.rms**2 + sb.rms**2)),
        measurement_resolution_mm=float(measurement_resolution_mm),
        sampling_spacing_mm=dict(sampling_spacing_mm or {}),
    )
    if characteristics is not None:
        out.verdicts = {
            "hausdorff": tier_report(out.hausdorff_mm, characteristics, between_vertices=False),
            "rms": tier_report(out.rms_mm, characteristics, between_vertices=False),
        }
    return out


# ----------------------------------------------------------------------------- targets


def as_trimesh(mesh: Any) -> trimesh.Trimesh:
    if isinstance(mesh, trimesh.Trimesh):
        return mesh
    if isinstance(mesh, MeshGT):
        return trimesh.Trimesh(mesh.vertices, mesh.triangles, process=False)
    vertices, triangles = mesh
    return trimesh.Trimesh(np.asarray(vertices), np.asarray(triangles), process=False)


def _is_mesh(obj: Any) -> bool:
    return isinstance(obj, (MeshGT, trimesh.Trimesh)) or (
        isinstance(obj, tuple) and len(obj) == 2 and np.ndim(obj[1]) == 2
    )


def distance_to_mesh(
    points: np.ndarray, mesh: Any, *, signed: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Distances (unsigned, or signed along the triangle normal) and closest points."""
    tm = as_trimesh(mesh)
    pts = np.asarray(points, dtype=np.float64)
    closest, dist, tri_id = trimesh.proximity.closest_point(tm, pts)
    if signed:
        sign = np.sign(np.einsum("ij,ij->i", pts - closest, tm.face_normals[tri_id]))
        sign[sign == 0] = 1.0
        dist = dist * sign
    return dist, closest


def _faces_compound(shape: TopoDS_Shape) -> TopoDS_Compound:
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        builder.Add(comp, exp.Current())
        exp.Next()
    return comp


def distance_to_brep(
    points: np.ndarray, shape: TopoDS_Shape, *, signed: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Exact distances to a B-Rep via ``BRepExtrema_DistShapeShape`` (see module doc).

    Signed distances are positive outside. Where the closest feature is an edge or a
    vertex the sign comes from a solid classifier (needs a closed solid; otherwise +).
    """
    pts = np.asarray(points, dtype=np.float64)
    dss = BRepExtrema_DistShapeShape()
    # distance to the *surface*: a solid would report 0 for points inside it
    dss.LoadS1(_faces_compound(shape))
    out = np.zeros(len(pts))
    closest = np.zeros((len(pts), 3))
    for i, p in enumerate(pts):
        dss.LoadS2(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex())
        dss.Perform()
        if not dss.IsDone() or dss.NbSolution() == 0:
            raise RuntimeError("BRepExtrema_DistShapeShape failed")
        d = dss.Value()
        cp = np.array(dss.PointOnShape1(1).Coord())
        closest[i] = cp
        if signed:
            sgn = 1.0
            if dss.SupportTypeShape1(1) == TopAbs_FACE and d > 1e-12:
                face = topods.Face(dss.SupportOnShape1(1))
                u, v = dss.ParOnFaceS1(1)
                n = face_normal_at(face, u, v)
                sgn = 1.0 if float(np.dot(p - cp, n)) >= 0 else -1.0
            elif d > 1e-12:
                clf = BRepClass3d_SolidClassifier(shape, gp_Pnt(*p), 1e-9)
                sgn = -1.0 if clf.State() == TopAbs_IN else 1.0
            d = d * sgn
        out[i] = d
    return out, closest


def distance_to_points(points: np.ndarray, cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(np.asarray(cloud, dtype=np.float64))
    d, idx = tree.query(np.asarray(points, dtype=np.float64))
    return d, np.asarray(cloud)[idx]


def distance_to(
    points: np.ndarray, target: Any, *, signed: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch on the target type: shape (exact), mesh, or point cloud."""
    if isinstance(target, TopoDS_Shape):
        return distance_to_brep(points, target, signed=signed)
    if _is_mesh(target):
        return distance_to_mesh(points, target, signed=signed)
    if signed:
        raise ValueError("signed distance needs a surface target")
    return distance_to_points(points, np.asarray(target))


# ----------------------------------------------------------------------------- sampling


@dataclass
class SampledSurface:
    points: np.ndarray
    area_mm2: float
    resolution_mm: float  # evaluation deflection of the sampling (0 for exact/mesh)
    n: int


def sample_any(
    obj: Any,
    n: int,
    *,
    seed: int = 0,
    evaluation_deflection_mm: float = 0.01,
) -> SampledSurface:
    """Area-uniform samples of a shape, a mesh, or pass through a point array."""
    if isinstance(obj, TopoDS_Shape):
        s: SurfaceSamples = sample_brep_area_uniform(
            obj, n, evaluation_deflection_mm=evaluation_deflection_mm, seed=seed
        )
        return SampledSurface(s.points, area_mm2(obj), s.measurement_resolution_mm, len(s))
    if _is_mesh(obj):
        tm = as_trimesh(obj)
        pts, _ = trimesh.sample.sample_surface(tm, n, seed=seed)
        return SampledSurface(np.asarray(pts), float(tm.area), 0.0, len(pts))
    pts = np.asarray(obj, dtype=np.float64)
    return SampledSurface(pts, float("nan"), 0.0, len(pts))


def _extent(obj: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(obj, TopoDS_Shape):
        return bounding_box(obj)
    if _is_mesh(obj):
        v = as_trimesh(obj).vertices
    else:
        v = np.asarray(obj)
    return v.min(axis=0), v.max(axis=0)


def _mesh_deflection(obj: Any) -> float:
    return float(getattr(obj, "linear_deflection_mm", 0.0)) if isinstance(obj, MeshGT) else 0.0


def compare_surfaces(
    a: Any,
    b: Any,
    *,
    n: int = 5000,
    seed: int = 0,
    evaluation_deflection_mm: float = 0.01,
    exact_brep: bool = True,
    coordinate_precision: str = "float64",
) -> BidirectionalDistance:
    """Sampled bidirectional comparison of two shapes / meshes / point clouds.

    Samples of ``a`` are measured to ``b`` and vice versa. For a shape target the
    exact distance is used when ``exact_brep`` is True; otherwise the shape is
    replaced by a mesh at the evaluation deflection and that deflection enters the
    measurement resolution. A mesh target contributes its own ``linear_deflection_mm``
    only when that attribute is set (``MeshGT``): a mesh that *is* the data under test
    has no such error and is measured as given.
    """
    sa = sample_any(a, n, seed=seed, evaluation_deflection_mm=evaluation_deflection_mm)
    sb = sample_any(b, n, seed=seed + 1, evaluation_deflection_mm=evaluation_deflection_mm)
    res_terms = [sa.resolution_mm, sb.resolution_mm]
    targets = []
    for obj in (b, a):
        if isinstance(obj, TopoDS_Shape) and not exact_brep:
            from ..occ_utils import tessellate

            m = tessellate(obj, evaluation_deflection_mm, 0.2)
            res_terms.append(evaluation_deflection_mm)
            targets.append(m)
        else:
            targets.append(obj)
    d_ab, _ = distance_to(sa.points, targets[0])
    d_ba, _ = distance_to(sb.points, targets[1])
    lo = np.minimum(*(_extent(x)[0] for x in (a, b)))
    hi = np.maximum(*(_extent(x)[1] for x in (a, b)))
    ch = InputCharacteristics(
        max_abs_coordinate_mm=float(max(np.abs(lo).max(), np.abs(hi).max())),
        diagonal_mm=float(np.linalg.norm(hi - lo)),
        coordinate_precision=coordinate_precision,
        deflection_mm=max(_mesh_deflection(a), _mesh_deflection(b)),
        measurement_resolution_mm=math.sqrt(sum(t * t for t in res_terms)),
    )
    spacing = {}
    for name, s in (("a", sa), ("b", sb)):
        if not math.isnan(s.area_mm2):
            spacing[name] = math.sqrt(s.area_mm2 / s.n)
    return bidirectional_stats(
        d_ab,
        d_ba,
        measurement_resolution_mm=ch.measurement_resolution_mm,
        sampling_spacing_mm=spacing,
        characteristics=ch,
    )
