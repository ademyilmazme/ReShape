"""Benchmark cases with ground truth for the reconstruction redesign.

Every case yields the mesh exactly as Mode 1 reads it (written as binary STL and read back
by ``reshape.mesh.stl.read_stl``) plus, where a B-Rep exists, the per-triangle ground-truth
face of that B-Rep and its surface type:

* ``synth:<family>:<index>:<setting>``  generated part, kernel tessellation (CAD export)
* ``step:<dataset>:<id>:<setting>``     ABC / Fusion 360 STEP, kernel tessellation
* ``fe:simjeb:<model>``                  SimJEB FE surface mesh, faces by projection on STEP
* ``nasa:<model>:<resolution>``          NASA EEE mesh as published (no face ground truth)

STEP is read in millimetres (the reader converts the declared unit); SimJEB and NASA meshes
are in millimetres as documented by their sources. Nothing is rescaled or guessed.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data")))  # data/ of another tree
SUBSETS = DATA / "benchmarks" / "subsets"
ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")
# the target tier of a benchmark run (the 1.3 baseline rows are at "standard", 0.05 mm)
TIER = os.environ.get("RESHAPE_BENCH_TIER", "standard")
# synthetic parts: absolute settings of the 1.2/1.3 segmentation benchmark (mm, rad, sigma mm)
SYNTH_SETTINGS = {"fine": (0.05, 0.5, 0.0), "coarse": (0.5, 0.5, 0.0), "noisy": (0.05, 0.5, 0.005)}
# STEP parts: the same deflections relative to the 150 mm typical synthetic diagonal
STEP_SETTINGS = {"fine": (0.05 / 150, 0.5), "coarse": (0.5 / 150, 0.5)}


@dataclass
class Case:
    case_id: str
    V: np.ndarray
    T: np.ndarray
    stl_path: Path | None = None
    shape: object | None = None  # TopoDS_Shape of the ground truth, if any
    gt: np.ndarray | None = None  # ground-truth face index per triangle
    gt_types: dict[int, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    sagitta_mm: float = 0.0
    quantisation_mm: float = 0.0


def gt_type(name: str) -> str:
    return name if name in ANALYTIC else "freeform"


def _vertex_normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, T[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)


def _write_stl(path: Path, V, T) -> None:
    tri = V[T].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).astype(np.float32)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + np.uint32(len(T)).tobytes() + rec.tobytes())


def _as_read(case_id: str, V0, T0, owner, work: Path | None) -> Case:
    """Write ``V0, T0`` as binary STL, read it as Mode 1 does, carry labels over."""
    from scipy.spatial import cKDTree

    from reshape.mesh.stl import read_stl

    d = Path(work) if work else Path(tempfile.mkdtemp(prefix="rsx_"))
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{case_id.replace(':', '_')}.stl"
    _write_stl(path, V0, T0)
    stl = read_stl(path)
    V, T = stl.vertices, stl.triangles
    gt = None
    meta = {}
    if owner is not None:
        dist, idx = cKDTree(V0[T0].mean(axis=1)).query(V[T].mean(axis=1))
        gt = np.asarray(owner)[idx]
        meta["gt_match_max_mm"] = float(dist.max())
    return Case(case_id, V, T, stl_path=path, gt=gt, meta=meta, sagitta_mm=stl.sagitta_mm,
                quantisation_mm=stl.quantisation_mm)  # fmt: skip


def _face_types(shape) -> dict[int, str]:
    from rsbench import occ_utils as ou

    fm = ou.face_map(shape)
    return {i: gt_type(ou.surface_type(fm.FindKey(i))) for i in range(1, fm.Size() + 1)}


def _diag(shape) -> float:
    from rsbench import occ_utils as ou

    lo, hi = ou.bounding_box(shape)
    return float(np.linalg.norm(hi - lo))


def step_path(dataset: str, ident: str) -> Path:
    if dataset == "fusion":
        return SUBSETS / "fusion_seg" / "step" / f"{ident}.stp"
    if dataset == "abc":
        return next((SUBSETS / "abc" / "step").glob(f"{ident.rsplit('_', 1)[0]}_step_"
                                                    f"{ident.rsplit('_', 1)[1]}.step"))  # fmt: skip
    raise ValueError(dataset)


def load_step_solid(path: Path):
    """The single solid of a STEP file, or None (several solids, shells only, invalid)."""
    from OCC.Core.TopAbs import TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer

    from rsbench import occ_utils as ou

    shape = ou.read_step(path)
    solids = []
    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        solids.append(ex.Current())
        ex.Next()
    if len(solids) != 1 or not ou.is_valid(solids[0]):
        return None
    return solids[0]


def build(case_id: str, work: Path | None = None) -> Case:
    kind, rest = case_id.split(":", 1)
    if kind == "synth":
        from rsbench import occ_utils as ou
        from rsbench.synth.generate import generate_part

        family, index, setting = rest.split(":")
        part = generate_part(family, int(index))
        lin, ang, sigma = SYNTH_SETTINGS[setting]
        m = ou.tessellate(part.shape, lin, ang)
        V0 = np.asarray(m.vertices, float)
        if sigma > 0:  # the noise of the 1.2/1.3 benchmark (seeded by the part)
            rng = np.random.default_rng(1000 * int(index) + len(family))
            V0 = V0 + _vertex_normals(V0, m.triangles) * rng.normal(0, sigma, (len(V0), 1))
        c = _as_read(case_id, V0, m.triangles, m.face_ids, work)
        c.shape = part.shape
        c.gt_types = {f.index: gt_type(f.surface_type) for f in part.gt.faces}
        c.meta.update(group="synth", family=family, setting=setting)
        return c
    if kind == "step":
        from rsbench import occ_utils as ou

        dataset, ident, setting = rest.split(":")
        shape = load_step_solid(step_path(dataset, ident))
        if shape is None:
            raise ValueError(f"{case_id}: not a single valid solid")
        rel, ang = STEP_SETTINGS[setting]
        diag = _diag(shape)
        m = ou.tessellate(shape, rel * diag, ang)
        c = _as_read(case_id, np.asarray(m.vertices, float), m.triangles, m.face_ids, work)
        c.shape = shape
        c.gt_types = _face_types(shape)
        c.meta.update(group=dataset, setting=setting, diag_mm=diag, lin_mm=rel * diag)
        return c
    if kind == "fe":
        import trimesh

        from rsbench import occ_utils as ou

        _, model = rest.split(":")
        shape = load_step_solid(SUBSETS / "simjeb" / "step" / f"{model}.stp")
        if shape is None:
            raise ValueError(f"{case_id}: not a single valid solid")
        fe = trimesh.load(SUBSETS / "simjeb" / "obj" / f"{model}.obj", force="mesh",
                          process=True)  # fmt: skip
        ref = ou.tessellate(shape, 0.002 * _diag(shape), 0.1)
        rm = trimesh.Trimesh(ref.vertices, ref.triangles, process=False)
        c = _as_read(case_id, np.asarray(fe.vertices, float), np.asarray(fe.faces), None, work)
        _, dist, tri = trimesh.proximity.closest_point(rm, c.V[c.T].mean(axis=1))
        c.gt = np.asarray(ref.face_ids)[tri]
        c.shape = shape
        c.gt_types = _face_types(shape)
        c.meta.update(group="simjeb_fe", gt_match_max_mm=float(dist.max()),
                      gt_match_p99_mm=float(np.percentile(dist, 99)))  # fmt: skip
        return c
    if kind == "nasa":  # the published meshes are this kernel tessellation of the reference
        import sys

        from rsbench import occ_utils as ou

        sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
        from run_nasa_eee import RESOLUTIONS, reference

        model, res = rest.split(":")
        shape = ou.read_step(reference(model))
        lin, ang = RESOLUTIONS[res]
        lo, hi = ou.bounding_box(shape, optimal=False)
        m = ou.tessellate(shape, lin * float(np.linalg.norm(hi - lo)), ang)
        c = _as_read(case_id, np.asarray(m.vertices, float), m.triangles, m.face_ids, work)
        c.shape = shape
        c.gt_types = _face_types(shape)
        c.meta.update(group="nasa", model=model, resolution=res)
        return c
    raise ValueError(case_id)


def tolerance_context(c: Case):
    from reshape.core.tolerance import (
        EPS64,
        InputCharacteristics,
        ToleranceContext,
        ToleranceSpec,
    )

    lo, hi = c.V.min(axis=0), c.V.max(axis=0)
    ch = InputCharacteristics(
        max_abs_coordinate_mm=float(abs(c.V).max()),
        diagonal_mm=float(math.dist(lo.tolist(), hi.tolist())),
        coordinate_epsilon=EPS64,
        input_uncertainty_mm=math.hypot(c.quantisation_mm, c.sagitta_mm),
    )
    return ToleranceContext.from_spec(ToleranceSpec.tier(TIER), ch)
