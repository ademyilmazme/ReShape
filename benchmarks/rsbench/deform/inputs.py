"""Benchmark input generation for Mode 2 (deformed STL) and Mode 3 (nodal data).

Ground truth is independent of any reconstruction algorithm: it comes from exact points of the
nominal B-Rep (a (u, v) grid inside each trimmed face, plus edge samples) mapped by the exact
analytic field, and, for affine fields, from the exact transformed CAD. Design Intent ground
truth is the nominal CAD itself.

Inverse (round-trip) data is generated here from the analytic field only, as test data for
hot/cold experiments; it is not a reconstruction capability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCC.Core.TopoDS import TopoDS_Shape, topods

from ..occ_utils import edge_map, face_map, tessellate, write_step, write_stl_binary
from ..types import MeshGT
from .fields import DeformationField, make_inverse
from .nodal_io import write_nodal_file

# -- placement ----------------------------------------------------------------------------


def place_far(
    shape: TopoDS_Shape, fld: DeformationField, offset
) -> tuple[TopoDS_Shape, DeformationField]:
    """Move the part and its field by ``offset`` (mm): far-from-origin test cases."""
    o = np.asarray(offset, dtype=np.float64)
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(*o.tolist()))
    moved = BRepBuilderAPI_Transform(shape, trsf, True).Shape()
    return moved, fld.translated(o)


# -- Mode 2 -------------------------------------------------------------------------------


@dataclass
class Mode2Input:
    stl_path: Path
    nominal_mesh: MeshGT  # tessellation of the nominal CAD (nominal vertex positions)
    deformed_vertices: np.ndarray  # exact X + u(X), float64
    written_vertices: np.ndarray  # after optional noise, before the float32 cast in the STL
    noise: np.ndarray | None
    metadata: dict[str, Any] = field(default_factory=dict)


def make_mode2_input(
    shape: TopoDS_Shape,
    fld: DeformationField,
    stl_path: str | Path,
    *,
    deflection_mm: float = 0.2,
    angular_rad: float = 0.3,
    relative: bool = False,
    noise_sigma_mm: float = 0.0,
    seed: int = 0,
) -> Mode2Input:
    """Deformed STL: the exact field applied to the exact vertices of a nominal tessellation.

    The tessellation deflection is independent of every other tessellation or sampling used
    for ground truth (GT samples come from (u, v) grids, not from this mesh). The STL is
    float32; ``metadata['float32_quantisation_max_mm']`` reports the rounding this causes.
    """
    mesh = tessellate(shape, deflection_mm, angular_rad, relative=relative)
    V0 = mesh.vertices
    V = V0 + fld.displacement(V0)
    noise = None
    W = V
    if noise_sigma_mm > 0:
        noise = np.random.default_rng(seed).normal(0.0, noise_sigma_mm, V.shape)
        W = V + noise
    stl_path = Path(stl_path)
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    write_stl_binary(mesh, stl_path, vertices=W)
    q = float(np.max(np.abs(W.astype(np.float32).astype(np.float64) - W)))
    meta = {
        "field": fld.spec(),
        "direction": fld.direction,
        "units": "mm",
        "tessellation": {
            "linear_deflection_mm": deflection_mm,
            "angular_deflection_rad": angular_rad,
            "relative": relative,
        },
        "noise_sigma_mm": noise_sigma_mm,
        "seed": seed,
        "n_vertices": len(V),
        "n_triangles": len(mesh.triangles),
        "float32_quantisation_max_mm": q,
    }
    return Mode2Input(stl_path, mesh, V, W, noise, meta)


# -- Mode 3 -------------------------------------------------------------------------------


@dataclass
class Mode3Input:
    csv_path: Path
    ids: np.ndarray
    X: np.ndarray  # coordinates as written (rounded if digits given)
    U: np.ndarray  # displacements as written
    X_exact: np.ndarray
    U_exact: np.ndarray
    face_ids: np.ndarray | None  # owning face for surface samples, else None
    metadata: dict[str, Any] = field(default_factory=dict)


def _snap_samples(shape: TopoDS_Shape, mesh: MeshGT, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform surface samples snapped onto the exact faces (kept only if inside the face)."""
    faces = face_map(shape)
    tri = mesh.vertices[mesh.triangles]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    p = area / area.sum()
    cache: dict[int, tuple[Any, BRepTopAdaptor_FClass2d]] = {}
    pts: list[np.ndarray] = []
    fids: list[int] = []
    attempts = 0
    while len(pts) < n and attempts < 20:
        attempts += 1
        m = int(np.ceil((n - len(pts)) * 1.2)) + 8
        t = rng.choice(len(tri), size=m, p=p)
        r1, r2 = rng.random(m), rng.random(m)
        flip = r1 + r2 > 1
        r1, r2 = np.where(flip, 1 - r1, r1), np.where(flip, 1 - r2, r2)
        q = (
            tri[t, 0]
            + r1[:, None] * (tri[t, 1] - tri[t, 0])
            + r2[:, None] * (tri[t, 2] - tri[t, 0])
        )
        for pt, ti in zip(q, t, strict=True):
            if len(pts) >= n:
                break
            fi = int(mesh.face_ids[ti])
            if fi not in cache:
                face = topods.Face(faces.FindKey(fi))
                cache[fi] = (BRep_Tool.Surface(face), BRepTopAdaptor_FClass2d(face, 1e-9))
            surf, cls = cache[fi]
            proj = GeomAPI_ProjectPointOnSurf(gp_Pnt(*pt.tolist()), surf)
            if proj.NbPoints() == 0:
                continue
            u, v = proj.LowerDistanceParameters()
            if cls.Perform(gp_Pnt2d(u, v)) not in (TopAbs_IN, TopAbs_ON):
                continue
            s = proj.NearestPoint()
            pts.append(np.array([s.X(), s.Y(), s.Z()]))
            fids.append(fi)
    if len(pts) < n:
        raise RuntimeError(f"only {len(pts)} of {n} surface samples fell inside their faces")
    return np.array(pts), np.array(fids, dtype=np.int64)


def make_mode3_input(
    shape: TopoDS_Shape,
    fld: DeformationField,
    csv_path: str | Path,
    *,
    source: str = "tessellation",
    deflection_mm: float = 0.5,
    angular_rad: float = 0.3,
    n_samples: int = 2000,
    seed: int = 0,
    digits: int | None = None,
    direction: str | None = None,
    shuffle: bool = False,
    first_id: int = 1,
    delimiter: str = "comma",
    extra_metadata: dict[str, Any] | None = None,
) -> Mode3Input:
    """FE-like node set with displacement vectors, written as Node ID, X, Y, Z, UX, UY, UZ.

    ``source='tessellation'``: vertices of an independent tessellation of the nominal CAD
    (choose a deflection different from the Mode 2 mesh). ``source='surface_sample'``:
    ``n_samples`` seeded area-uniform points on the exact surface. Nodes are nominal positions;
    ``U = u(X)`` is exact (before optional rounding to ``digits`` decimals).
    """
    rng = np.random.default_rng(seed)
    face_ids = None
    if source == "tessellation":
        mesh = tessellate(shape, deflection_mm, angular_rad)
        X = mesh.vertices.copy()
    elif source == "surface_sample":
        mesh = tessellate(shape, deflection_mm, angular_rad)
        X, face_ids = _snap_samples(shape, mesh, n_samples, rng)
    else:
        raise ValueError("source must be 'tessellation' or 'surface_sample'")
    if shuffle:
        perm = rng.permutation(len(X))
        X = X[perm]
        face_ids = None if face_ids is None else face_ids[perm]
    U = fld.displacement(X)
    ids = np.arange(first_id, first_id + len(X), dtype=np.int64)
    meta: dict[str, Any] = {
        "units": "mm",
        "direction": direction or fld.direction,
        "source": f"synthetic:{source}",
        "coordinate_system": "global (same frame as the reference CAD)",
        "field": fld.name,
        "generated_by": "rsbench.deform (analytic field, not an FE result)",
    }
    meta.update(extra_metadata or {})
    path = write_nodal_file(csv_path, ids, X, U, meta, delimiter=delimiter, digits=digits)
    if digits is None:
        Xw, Uw = X, U
    else:
        Xw, Uw = np.round(X, digits), np.round(U, digits)
    info = {**meta, "n_nodes": len(X), "digits": digits, "seed": seed, "field_spec": fld.spec()}
    return Mode3Input(path, ids, Xw, Uw, X, U, face_ids, info)


def make_roundtrip_data(
    shape: TopoDS_Shape,
    forward: DeformationField,
    forward_csv: str | Path,
    inverse_csv: str | Path,
    **mode3_kwargs,
) -> dict[str, Any]:
    """Forward nodal file on the nominal CAD and an inverse file on the deformed nodes.

    The inverse vectors v(Y) are computed from the analytic field (exact for affine, fixed-point
    iteration otherwise) so that Y + v(Y) = X. They are benchmark test data for hot/cold round
    trips, labelled ``generated_test_data``; no reconstruction capability is implied.
    """
    fwd = make_mode3_input(shape, forward, forward_csv, **mode3_kwargs)
    inv, record = make_inverse(forward, sample=fwd.X_exact)
    Y = fwd.X_exact + fwd.U_exact
    V = inv.displacement(Y)
    record["residual_max_mm"] = float(np.max(np.linalg.norm(Y + V - fwd.X_exact, axis=1)))
    meta = {
        "units": "mm",
        "direction": inv.direction,
        "source": "synthetic:inverse_of_forward_field",
        "coordinate_system": "global (same frame as the reference CAD)",
        "generated_test_data": "true",
        "inverse_method": record["method"],
        "inverse_residual_max_mm": f"{record['residual_max_mm']:.3e}",
    }
    path = write_nodal_file(
        inverse_csv,
        fwd.ids,
        Y,
        V,
        meta,
        digits=mode3_kwargs.get("digits"),
        delimiter=mode3_kwargs.get("delimiter", "comma"),
    )
    return {"forward": fwd, "inverse_csv": path, "inverse_field": inv, "record": record,
            "inverse_nodes": Y, "inverse_U": V}  # fmt: skip


# -- ground truth ---------------------------------------------------------------------------


@dataclass
class GroundTruthSamples:
    """Exact samples of the nominal B-Rep and their images under the exact field."""

    face_ids: np.ndarray  # (n,) 1-based face index in face_map(shape)
    uv: np.ndarray  # (n, 2)
    points_nominal: np.ndarray  # (n, 3)
    normals_nominal: np.ndarray  # (n, 3) outward-oriented unit normals (nan if degenerate)
    points_deformed: np.ndarray  # (n, 3) X + u(X)
    normals_deformed: np.ndarray  # (n, 3) unit, transformed with the field Jacobian
    edge_ids: np.ndarray  # (m,) 1-based edge index in edge_map(shape)
    edge_t: np.ndarray  # (m,) curve parameter
    edge_points_nominal: np.ndarray
    edge_points_deformed: np.ndarray
    spacing_mm: float
    field_spec: dict[str, Any]

    def save_npz(self, path: str | Path) -> None:
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(
            path,
            **arrays,
            spacing_mm=self.spacing_mm,
            field_spec=json.dumps(self.field_spec),
        )


def ground_truth_samples(
    shape: TopoDS_Shape,
    fld: DeformationField,
    spacing_mm: float = 1.0,
    *,
    max_per_direction: int = 400,
    edge_spacing_mm: float | None = None,
) -> GroundTruthSamples:
    """Dense cell-centre (u, v) grid inside every trimmed face (classified with
    ``BRepTopAdaptor_FClass2d``), plus samples along every edge, mapped by the exact field."""
    faces = face_map(shape)
    F, uvs, P, N = [], [], [], []
    for fi in range(1, faces.Size() + 1):
        face = topods.Face(faces.FindKey(fi))
        surf = BRepAdaptor_Surface(face, True)
        umin, umax, vmin, vmax = breptools.UVBounds(face)
        cls = BRepTopAdaptor_FClass2d(face, 1e-9)
        p, vu, vv = gp_Pnt(), gp_Vec(), gp_Vec()
        surf.D1(0.5 * (umin + umax), 0.5 * (vmin + vmax), p, vu, vv)
        nu = int(
            np.clip(np.ceil((umax - umin) * vu.Magnitude() / spacing_mm), 2, max_per_direction)
        )
        nv = int(
            np.clip(np.ceil((vmax - vmin) * vv.Magnitude() / spacing_mm), 2, max_per_direction)
        )
        us = umin + (np.arange(nu) + 0.5) * (umax - umin) / nu
        vs = vmin + (np.arange(nv) + 0.5) * (vmax - vmin) / nv
        sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        for u in us:
            for v in vs:
                if cls.Perform(gp_Pnt2d(float(u), float(v))) != TopAbs_IN:
                    continue
                surf.D1(float(u), float(v), p, vu, vv)
                n = np.cross([vu.X(), vu.Y(), vu.Z()], [vv.X(), vv.Y(), vv.Z()])
                nn = np.linalg.norm(n)
                F.append(fi)
                uvs.append((u, v))
                P.append((p.X(), p.Y(), p.Z()))
                N.append(sign * n / nn if nn > 1e-12 else np.full(3, np.nan))
    pts0 = np.array(P, dtype=np.float64).reshape(-1, 3)
    n0 = np.array(N, dtype=np.float64).reshape(-1, 3)
    pts1 = pts0 + fld.displacement(pts0)
    Fm = np.eye(3)[None] + fld.jacobian(pts0)
    n1 = np.einsum("nji,nj->ni", np.linalg.inv(Fm), n0)  # F^{-T} n
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True)

    edges = edge_map(shape)
    espace = edge_spacing_mm or spacing_mm
    E, T, EP = [], [], []
    for ei in range(1, edges.Size() + 1):
        edge = topods.Edge(edges.FindKey(ei))
        if BRep_Tool.Degenerated(edge):
            continue
        c = BRepAdaptor_Curve(edge)
        t0, t1 = c.FirstParameter(), c.LastParameter()
        m = int(np.clip(np.ceil(_arc_length(c, t0, t1) / espace) + 1, 2, 4000))
        for t in np.linspace(t0, t1, m):
            q = c.Value(float(t))
            E.append(ei)
            T.append(t)
            EP.append((q.X(), q.Y(), q.Z()))
    ep0 = np.array(EP, dtype=np.float64).reshape(-1, 3)
    return GroundTruthSamples(
        face_ids=np.array(F, dtype=np.int64),
        uv=np.array(uvs, dtype=np.float64).reshape(-1, 2),
        points_nominal=pts0,
        normals_nominal=n0,
        points_deformed=pts1,
        normals_deformed=n1,
        edge_ids=np.array(E, dtype=np.int64),
        edge_t=np.array(T, dtype=np.float64),
        edge_points_nominal=ep0,
        edge_points_deformed=ep0 + fld.displacement(ep0),
        spacing_mm=spacing_mm,
        field_spec=fld.spec(),
    )


def _arc_length(c: BRepAdaptor_Curve, t0: float, t1: float, n: int = 64) -> float:
    ts = np.linspace(t0, t1, n)
    q = np.array([[p.X(), p.Y(), p.Z()] for p in (c.Value(float(t)) for t in ts)])
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def exact_deformed_shape(shape: TopoDS_Shape, fld: DeformationField) -> TopoDS_Shape:
    """Exact deformed CAD for affine fields (Design Intent stays the nominal CAD)."""
    if not fld.is_affine:
        raise ValueError("an exact deformed B-Rep exists only for affine fields")
    return fld.transform_shape(shape)  # type: ignore[attr-defined]


# -- complete case --------------------------------------------------------------------------


def write_case(
    shape: TopoDS_Shape,
    fld: DeformationField,
    out_dir: str | Path,
    *,
    mode2_deflection_mm: float = 0.2,
    mode3_deflection_mm: float = 0.7,
    gt_spacing_mm: float = 1.0,
    noise_sigma_mm: float = 0.0,
    seed: int = 0,
    digits: int | None = None,
    nodal_source: str = "tessellation",
    n_samples: int = 2000,
) -> dict[str, Any]:
    """Write nominal STEP, Mode 2 STL, Mode 3 CSV, GT samples (npz), deformed STEP if affine."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_step(shape, out / "nominal.step")
    m2 = make_mode2_input(shape, fld, out / "mode2_deformed.stl", deflection_mm=mode2_deflection_mm,
                          noise_sigma_mm=noise_sigma_mm, seed=seed)  # fmt: skip
    m3 = make_mode3_input(shape, fld, out / "mode3_nodes.csv", source=nodal_source,
                          deflection_mm=mode3_deflection_mm, n_samples=n_samples, seed=seed,
                          digits=digits)  # fmt: skip
    gt = ground_truth_samples(shape, fld, gt_spacing_mm)
    gt.save_npz(out / "gt_as_is_samples.npz")
    files = ["nominal.step", "mode2_deformed.stl", "mode3_nodes.csv", "gt_as_is_samples.npz"]
    exact = None
    if fld.is_affine:
        exact = exact_deformed_shape(shape, fld)
        write_step(exact, out / "gt_as_is_deformed.step")
        files.append("gt_as_is_deformed.step")
    info = {
        "field": fld.spec(),
        "files": files,
        "design_intent_ground_truth": "nominal.step",
        "mode2": m2.metadata,
        "mode3": {k: v for k, v in m3.metadata.items() if k != "field_spec"},
        "gt_samples": {
            "n_face_points": len(gt.face_ids),
            "n_edge_points": len(gt.edge_ids),
            "spacing_mm": gt_spacing_mm,
        },  # fmt: skip
    }
    (out / "case.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return info
