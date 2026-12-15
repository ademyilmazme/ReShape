"""Mode 3 benchmark, stages 1-3 (VS1): affine fields on primitives, evaluated independently.

Stages: (1) rigid motions, (2) uniform expansion (+2 %) and contraction (-2 %), (3) simple
analytic solids (box, cylinder, sphere, cone, torus and the primitive families of
``rsbench.synth``). A case is: build the part, write its STEP, generate the nodal file from the
exact analytic field (``rsbench.deform``), run the product through its **command line**
(``python -m reshape morph``; ``reshape.cli`` only calls ``reshape.api``), then evaluate the
result against the exact ground truth ``field.transform_shape(reference)``. This module never
imports ``reshape``.

Metrics per case (all taken from the result BREP/STEP the product wrote, never from the
product's own report, except status, verdicts and runtime):
- face-type match per face index, analytic parameters (radius, axis, apex angle, centre,
  normal offset) with the maximum relative error;
- validity (``BRepCheck``), solid count, topology counts;
- maximum vertex distance to the ground truth (matched by ``MapShapes`` index, exact);
- sampled two-sided distance between result (STEP) and ground truth: exact projections at
  interior (u, v) grid points, a **lower** bound of the maximum (upper bound None,
  basis ``estimated``).

Only dev and val parts are used; test parts are rejected (``split_of``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from . import occ_utils as ou
from .deform import RigidMotion, UniformExpansion, make_mode3_input
from .manifest import split_of
from .metrics.exact import two_sided_sample_distance
from .synth import generate_part, part_id_of

MOTIONS = ("rigid", "expansion", "contraction")
FAMILIES = ("prim_box", "prim_cyl_cone", "prim_sph_torus")
NAMED = ("box", "cylinder", "sphere", "cone", "torus")
STRICT = ("S1", "S2", "S3", "S4", "S5", "S6")


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    source: str  # "synth" (dataset part) or "named" (fixed known-answer solid, no split)
    family: str
    index: int
    part_id: str
    split: str  # dev | val | fixed
    motion: str

    @property
    def stage(self) -> str:
        return {"rigid": "1_rigid", "expansion": "2_scaling", "contraction": "2_scaling"}[
            self.motion
        ]


def build_cases(
    families=FAMILIES, motions=MOTIONS, named=NAMED, splits=("dev", "val"), max_index: int = 40
) -> list[CaseSpec]:
    """First dev and first val part of each family, plus the named solids, times the motions.

    Named solids are fixed known-answer constructions, not dataset parts (split ``fixed``)."""
    cases: list[CaseSpec] = []
    for fam in families:
        found: dict[str, int] = {}
        for i in range(max_index):
            sp = split_of(part_id_of(fam, i))
            if sp in splits and sp not in found:
                found[sp] = i
        for sp, i in sorted(found.items()):
            pid = part_id_of(fam, i)
            cases += [CaseSpec(f"{pid}__{m}", "synth", fam, i, pid, sp, m) for m in motions]
    for name in named:
        cases += [CaseSpec(f"named_{name}__{m}", "named", name, 0, f"named_{name}", "fixed", m)
                  for m in motions]  # fmt: skip
    for c in cases:
        if c.split == "test":
            raise ValueError("test parts are evaluated once, in VS5 only")
    return cases


def _named_shape(name: str) -> TopoDS_Shape:
    ax = gp_Ax2(gp_Pnt(3, -2, 1), gp_Dir(0.2, 0.3, 1.0))
    return {
        "box": lambda: BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape(),
        "cylinder": lambda: BRepPrimAPI_MakeCylinder(ax, 10.0, 35.0).Shape(),
        "sphere": lambda: BRepPrimAPI_MakeSphere(gp_Pnt(3, -2, 1), 15.0).Shape(),
        "cone": lambda: BRepPrimAPI_MakeCone(ax, 15.0, 6.0, 30.0).Shape(),
        "torus": lambda: BRepPrimAPI_MakeTorus(ax, 22.0, 6.0).Shape(),
    }[name]()


def make_shape(c: CaseSpec) -> TopoDS_Shape:
    return _named_shape(c.family) if c.source == "named" else generate_part(c.family, c.index).shape


def make_field(c: CaseSpec, shape: TopoDS_Shape):
    lo, hi = ou.bounding_box(shape)
    centre = (lo + hi) / 2
    if c.motion == "rigid":
        return RigidMotion(0.1, (0.3, 0.5, 1.0), centre, (2.0, -1.5, 1.0), direction="cold_to_hot")
    sign = 1.0 if c.motion == "expansion" else -1.0
    return UniformExpansion(sign * 0.2, 10.0, centre, direction="cold_to_hot")  # strain +-2 %


def prepare(c: CaseSpec, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    shape = make_shape(c)
    fld = make_field(c, shape)
    ou.write_step(shape, work / "reference.step")
    private = BRepBuilderAPI_Copy(shape, True, False).Shape()  # tessellation attaches in place
    inp = make_mode3_input(private, fld, work / "nodes.csv", source="surface_sample",
                           deflection_mm=0.5, n_samples=400, direction="cold_to_hot")  # fmt: skip
    return {"n_nodes": len(inp.ids), "field": fld.spec()}


def run_cli(work: Path, tier: str, timeout: float, extra: tuple[str, ...] = ()) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    cmd = [sys.executable, "-m", "reshape", "morph", "--reference", str(work / "reference.step"),
           "--nodes", str(work / "nodes.csv"), "--tier", tier, "--semantics", "forward",
           "--direction", "cold_to_hot", "--out", str(work / "job"), *extra]  # fmt: skip
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        code = p.returncode
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "timeout": True, "wall_s": time.perf_counter() - t0}
    return {"exit_code": code, "timeout": False, "wall_s": time.perf_counter() - t0}


def _frames(face) -> dict[str, np.ndarray]:
    s = BRepAdaptor_Surface(topods.Face(face))
    t = ou.surface_type(face)
    if t == "plane":
        p = s.Plane()
        n = np.array(p.Axis().Direction().Coord())
        return {"normal": n, "offset": np.array([n @ np.array(p.Location().Coord())])}
    if t == "cylinder":
        c = s.Cylinder()
        return {"radius": np.array([c.Radius()]), **_axis(c.Axis())}
    if t == "cone":
        c = s.Cone()
        return {"angle": np.array([c.SemiAngle()]), "radius": np.array([c.RefRadius()]),
                "apex": np.array(c.Apex().Coord()), **_axis(c.Axis())}  # fmt: skip
    if t == "sphere":
        c = s.Sphere()
        return {"radius": np.array([c.Radius()]), "centre": np.array(c.Location().Coord())}
    if t == "torus":
        c = s.Torus()
        return {"major": np.array([c.MajorRadius()]), "minor": np.array([c.MinorRadius()]),
                "centre": np.array(c.Location().Coord()), **_axis(c.Axis())}  # fmt: skip
    return {}


def _axis(ax) -> dict[str, np.ndarray]:
    d = np.array(ax.Direction().Coord())
    loc = np.array(ax.Location().Coord())
    return {"axis": d, "axis_point": loc - (loc @ d) * d}  # point of the axis nearest the origin


def param_error(gt_shape: TopoDS_Shape, res_shape: TopoDS_Shape, scale: float) -> dict[str, Any]:
    """Per face index: type match and the largest parameter error. Directions are compared up to
    sign; lengths relative to ``scale`` (part diagonal), radii relative to themselves."""
    fg, fr = ou.face_map(gt_shape), ou.face_map(res_shape)
    if fg.Size() != fr.Size():
        return {"types_kept": False, "max_param_rel_err": None, "n_faces": [fg.Size(), fr.Size()]}
    kept, worst = True, 0.0
    for i in range(1, fg.Size() + 1):
        tg, tr = ou.surface_type(fg.FindKey(i)), ou.surface_type(fr.FindKey(i))
        kept &= tg == tr
        if tg != tr:
            continue
        a, b = _frames(fg.FindKey(i)), _frames(fr.FindKey(i))
        for k, va in a.items():
            vb = b[k]
            if k in ("axis", "normal"):
                err = float(np.linalg.norm(np.cross(va, vb)))
                if k == "normal":
                    sign = np.sign(va @ vb) or 1.0
                    off_err = abs(a["offset"][0] - sign * b["offset"][0]) / scale
                    err = max(err, off_err)
            elif k == "offset":
                continue
            elif k in ("radius", "major", "minor", "angle"):
                err = float(np.abs(va - vb).max() / max(abs(va).max(), 1e-12))
            else:
                err = float(np.linalg.norm(va - vb) / scale)
            worst = max(worst, err)
    return {"types_kept": bool(kept), "max_param_rel_err": worst, "n_faces": [fg.Size(), fr.Size()]}


def _vertices(shape: TopoDS_Shape) -> np.ndarray:
    from OCC.Core.BRep import BRep_Tool

    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_VERTEX, m)
    return np.array([BRep_Tool.Pnt(topods.Vertex(m.FindKey(i))).Coord()
                     for i in range(1, m.Size() + 1)]).reshape(-1, 3)  # fmt: skip


def evaluate(c: CaseSpec, work: Path, fld) -> dict[str, Any]:
    """Independent evaluation of ``work/job/outputs`` against ``fld.transform_shape(reference)``."""
    ref = ou.read_step(work / "reference.step")
    gt = fld.transform_shape(ref)
    out = work / "job" / "outputs"
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepTools import breptools

    res_brep = TopoDS_Shape()
    breptools.Read(res_brep, str(out / "result.brep"), BRep_Builder())
    res_step = ou.read_step(out / "result.step")
    lo, hi = ou.bounding_box(gt)
    diag = float(np.linalg.norm(hi - lo))
    m: dict[str, Any] = param_error(gt, res_brep, diag)
    m["valid_brep"] = ou.is_valid(res_brep)
    m["valid_step"] = ou.is_valid(res_step)
    m["topology_counts_equal"] = (
        ou.face_map(ref).Size() == ou.face_map(res_brep).Size()
        and ou.edge_map(ref).Size() == ou.edge_map(res_brep).Size()
    )
    va, vb = _vertices(gt), _vertices(res_brep)
    m["max_vertex_distance_mm"] = (
        float(np.linalg.norm(va - vb, axis=1).max()) if len(va) == len(vb) else None
    )
    m["volume_rel_err_vs_gt"] = abs(ou.volume_mm3(res_brep) / ou.volume_mm3(gt) - 1.0)
    m["sampled_distance_brep"] = two_sided_sample_distance(gt, res_brep)
    m["sampled_distance_step"] = two_sided_sample_distance(gt, res_step)
    return m


def run_case(
    c: CaseSpec, root: Path, tier: str = "engineering", cli_timeout: float = 250.0
) -> dict:
    """Prepare, run the CLI, evaluate. Always returns a row (errors become ``status``)."""
    work = root / "cases" / c.case_id
    row: dict[str, Any] = {"case_id": c.case_id, **asdict(c), "stage": c.stage, "tier": tier}
    t0 = time.perf_counter()
    try:
        info = prepare(c, work)
        row["n_nodes"] = info["n_nodes"]
        cli = run_cli(work, tier, cli_timeout)
        row.update({"cli_exit_code": cli["exit_code"], "cli_wall_s": cli["wall_s"]})
        if cli["timeout"]:
            row["status"] = "timeout"
            return row
        report = json.loads((work / "job" / "report.json").read_text(encoding="utf-8"))
        row["run_status"] = report["status"]
        row["verdicts"] = report["verdicts"]
        row["strict_pass"] = report["verdicts"].get("strict_predicate") == "pass"
        row["peak_working_set_mb"] = report["peak_working_set_bytes"] / 2**20
        row["product_deviation"] = report["sections"].get("deviation", {}).get("combined_max_error")
        row["status"] = "ok"
        if (work / "job" / "outputs" / "result.step").is_file():
            fld = _rebuild_field(c)
            row["evaluation"] = evaluate(c, work, fld)
    except Exception as exc:  # noqa: BLE001 - a case failure is a row, not a crash
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["case_wall_s"] = time.perf_counter() - t0
    return row


def _rebuild_field(c: CaseSpec):
    return make_field(c, make_shape(c))


if __name__ == "__main__":  # worker entry: python -m rsbench.mode3_bench <case json> <root> <tier>
    spec = CaseSpec(**json.loads(sys.argv[1]))
    row = run_case(spec, Path(sys.argv[2]), sys.argv[3])
    print("ROW:" + json.dumps(row))
