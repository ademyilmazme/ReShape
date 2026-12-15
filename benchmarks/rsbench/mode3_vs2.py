"""Mode 3 benchmark, stages 6-7 (VS2): non-affine analytic fields, evaluated independently.

A case: build a synthetic part (dev/val only), write its STEP, generate nodes on the nominal
CAD (vertices of a 1 mm tessellation plus 1200 exact surface samples) with the exact analytic
field ``phi``, run the product through its **command line** (``mode3_bench.run_cli``), then
evaluate ``outputs/result.brep`` / ``result.step`` without importing ``reshape``:

(a) GT -> prediction: exact GT points ``phi(x)`` for ``x = S0(u, v)`` at Gauss-Legendre (u, v)
    inside the trim of every reference face; exact distance to the result B-Rep
    (``metrics.exact.BRepDistance``). Its maximum is a sampled **lower** bound of the one-sided
    maximum (basis ``estimated``, upper bound None);
(b) correspondence: rsbench's own ``NurbsConvert`` of the reference gives (u, v) and
    ``S0c(u, v)`` at the same Gauss-Legendre samples; the result face with the same index
    (``result.brep`` keeps the reference face order) is evaluated at that (u, v) and compared
    with ``phi(S0c(u, v))``. Exact at the samples; at those points it upper-bounds the
    prediction -> GT distance. No claim between samples (basis ``estimated``);
plus validity (BRepCheck of BREP and STEP), solid/shell counts and topology counts.

Fields (axis = longest bounding-box direction, as in the E8 prototype ``cases.make_field``):
bending (``BendingArc``), torsion, ovalisation, local bump, combined; amplitude 0.1 mm, bending
also 0.5 mm. Diagnostic cases (``diag``): the dev/val shaft/disk parts whose Phase 3 probe
result was flagged by the kernel self-interference check (combined field, 0.1 mm).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_ON, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopoDS import TopoDS_Shape, topods

from . import occ_utils as ou
from .deform import (
    AxialElongation,
    BendingArc,
    CompositeField,
    LocalBump,
    Ovalisation,
    RigidMotion,
    Torsion,
    UniformExpansion,
    make_mode3_input,
    write_nodal_file,
)
from .manifest import split_of
from .metrics.exact import BRepDistance
from .mode3_bench import run_cli
from .synth import generate_part, part_id_of

VS2_FAMILIES = ("bspline_solid", "aerofoil")
FIELDS = ("bending", "torsion", "ovalisation", "local_bump", "combined")
PRIM_CASES = (("prim_cyl_cone", ("bending", "torsion", "ovalisation")),
              ("prim_box", ("bending", "local_bump")),
              ("prim_sph_torus", ("torsion", "combined")))  # fmt: skip
DIAGNOSTIC = (("disk", 0, 0), ("disk", 1, 0), ("disk", 2, 0), ("shaft", 1, 7))


VS3_FAMILIES = ("shaft", "flange", "disk", "cover_plate")
VS3_FIELDS_DEV = ("rigid", "expansion", "bending", "torsion", "local_bump", "combined",
                  "axial_elongation")  # fmt: skip
VS3_FIELDS_VAL = ("bending", "combined")
VS3_REGRESSION = (
    ("aerofoil", "dev", "bending"),
    ("aerofoil", "dev", "combined"),
    ("aerofoil", "val", "bending"),
    ("aerofoil", "val", "local_bump"),
    ("bspline_solid", "dev", "bending"),
    ("bspline_solid", "val", "combined"),
)
ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")
_TYPES = {}  # GeomAbs enum value -> name, filled lazily


@dataclass(frozen=True)
class VS2Case:
    case_id: str
    family: str
    index: int
    base_seed: int
    part_id: str
    split: str  # dev | val
    field: str
    amplitude_mm: float
    group: str  # "stage6" (B-spline families), "stage7" (primitives), "diag"
    preserve: bool = False  # VS5: --preserve-parametrisation (every face a B-spline)

    @property
    def stage(self) -> str:
        return self.group


def _first(fam: str, splits=("dev", "val"), max_index: int = 40) -> dict[str, int]:
    found: dict[str, int] = {}
    for i in range(max_index):
        sp = split_of(part_id_of(fam, i))
        if sp in splits and sp not in found:
            found[sp] = i
    return found


def build_vs2_cases(diagnostic: bool = True) -> list[VS2Case]:
    cases: list[VS2Case] = []
    for fam in VS2_FAMILIES:
        for sp, i in sorted(_first(fam).items()):
            pid = part_id_of(fam, i)
            for f in FIELDS:
                cases.append(VS2Case(f"{pid}__{f}_0.1", fam, i, 0, pid, sp, f, 0.1, "stage6"))
            cases.append(VS2Case(f"{pid}__bending_0.5", fam, i, 0, pid, sp, "bending", 0.5,
                                 "stage6"))  # fmt: skip
    for fam, fields in PRIM_CASES:
        i = _first(fam, ("dev",))["dev"]
        pid = part_id_of(fam, i)
        cases += [VS2Case(f"{pid}__{f}_0.1", fam, i, 0, pid, "dev", f, 0.1, "stage7")
                  for f in fields]  # fmt: skip
    if diagnostic:
        for fam, i, seed in DIAGNOSTIC:
            pid = part_id_of(fam, i, seed)
            cases.append(VS2Case(f"{pid}__combined_0.1_diag", fam, i, seed, pid, split_of(pid),
                                 "combined", 0.1, "diag"))  # fmt: skip
    for c in cases:
        if c.split not in ("dev", "val"):
            raise ValueError(f"{c.case_id}: test parts are evaluated once, in VS5 only")
    return cases


def build_vs3_cases() -> list[VS2Case]:
    """Stages 4-5 (VS3): shaft, flange, disk, cover_plate (first dev and first val part) plus the
    regression subset of VS2 cases. Test parts are rejected."""
    cases: list[VS2Case] = []
    for fam in VS3_FAMILIES:
        for sp, i in sorted(_first(fam).items()):
            pid = part_id_of(fam, i)
            for f in VS3_FIELDS_DEV if sp == "dev" else VS3_FIELDS_VAL:
                cases.append(VS2Case(f"{pid}__{f}_0.1", fam, i, 0, pid, sp, f, 0.1, "stage4_5"))
    for fam, sp, f in VS3_REGRESSION:
        i = _first(fam)[sp]
        pid = part_id_of(fam, i)
        cases.append(VS2Case(f"{pid}__{f}_0.1", fam, i, 0, pid, sp, f, 0.1, "regression"))
    for c in cases:
        if c.split not in ("dev", "val"):
            raise ValueError(f"{c.case_id}: test parts are evaluated once, in VS5 only")
    return cases


# the two cases that lost held-out accuracy in VS3 (kept analytic faces next to B-spline faces)
VS4_AFFECTED = (("disk", 2, 0, "val", "bending", "vs4_fix"),
                ("disk", 1, 0, "dev", "combined", "vs4_fix"))  # fmt: skip
VS4_COMPLEX = (("bracket", "dev", ("bending", "torsion", "local_bump", "combined")),
               ("bracket", "val", ("bending", "torsion", "local_bump", "combined")),
               ("block_fillets", "dev", ("combined",)),
               ("block_features", "dev", ("bending",)))  # fmt: skip


def build_vs4_cases() -> list[VS2Case]:
    """VS4: the two cases that lost accuracy in VS3 (neighbour-revert rule), the 6-case VS3
    regression subset, and stage 8 (bracket dev/val, block_fillets, block_features at 0.1 mm).
    Test parts are rejected."""
    cases: list[VS2Case] = []
    for fam, i, seed, sp, f, grp in VS4_AFFECTED:
        pid = part_id_of(fam, i, seed)
        suffix = "_diag" if f == "combined" else ""
        cases.append(VS2Case(f"{pid}__{f}_0.1{suffix}", fam, i, seed, pid, sp, f, 0.1, grp))
    for fam, sp, f in VS3_REGRESSION:
        i = _first(fam)[sp]
        pid = part_id_of(fam, i)
        cases.append(VS2Case(f"{pid}__{f}_0.1", fam, i, 0, pid, sp, f, 0.1, "regression"))
    for fam, sp, fields in VS4_COMPLEX:
        i = _first(fam, (sp,))[sp]
        pid = part_id_of(fam, i)
        cases += [VS2Case(f"{pid}__{f}_0.1", fam, i, 0, pid, sp, f, 0.1, "stage8") for f in fields]
    for c in cases:
        if c.split not in ("dev", "val") or split_of(c.part_id) != c.split:
            raise ValueError(f"{c.case_id}: test parts are evaluated once, in VS5 only")
    return cases


def make_shape(c: VS2Case) -> TopoDS_Shape:
    return generate_part(c.family, c.index, c.base_seed).shape


def make_field(c: VS2Case, shape: TopoDS_Shape):
    """Field with a maximum displacement of about ``amplitude_mm`` (E8 ``cases.make_field``)."""
    lo, hi = ou.bounding_box(shape)
    ext, centre = hi - lo, 0.5 * (lo + hi)
    ax_i = int(np.argmax(ext))
    axis = np.eye(3)[ax_i]
    perp = [i for i in range(3) if i != ax_i]
    bend = np.eye(3)[perp[0]]
    half, rref = 0.5 * float(ext[ax_i]), 0.5 * float(max(ext[perp]))
    diag, a = float(np.linalg.norm(ext)), c.amplitude_mm
    if c.field == "rigid":  # 0.1 deg about the longest axis plus a 0.1 mm translation
        return RigidMotion(np.radians(0.1), axis, centre, a * bend, direction="cold_to_hot")
    if c.field == "expansion":
        return UniformExpansion(a, 0.5 * diag, centre, direction="cold_to_hot")
    if c.field == "axial_elongation":  # general affine (anisotropic): not a similarity
        return AxialElongation(a, half, 0.3, axis, centre, direction="cold_to_hot")
    if c.field == "bending":
        return BendingArc(a, half, axis, bend, centre, direction="cold_to_hot")
    if c.field == "torsion":
        return Torsion(a, rref, half, axis, centre, direction="cold_to_hot")
    if c.field == "ovalisation":
        return Ovalisation(a, axis, bend, centre, direction="cold_to_hot")
    if c.field == "local_bump":
        return LocalBump(a, diag / 6.0, centre, (0.0, 0.0, 1.0), direction="cold_to_hot")
    if c.field == "combined":
        return CompositeField([UniformExpansion(0.5 * a, 0.5 * diag, centre),
                               BendingArc(0.5 * a, half, axis, bend, centre),
                               LocalBump(0.5 * a, diag / 6.0, centre, (0.0, 0.0, 1.0))],
                              direction="cold_to_hot", name="combined")  # fmt: skip
    raise ValueError(c.field)


def prepare(c: VS2Case, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    shape = make_shape(c)
    fld = make_field(c, shape)
    ou.write_step(shape, work / "reference.step")
    a = make_mode3_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), fld, work / "t.csv",
                         source="tessellation", deflection_mm=1.0, seed=0)  # fmt: skip
    b = make_mode3_input(
        BRepBuilderAPI_Copy(shape, True, False).Shape(),
        fld,
        work / "s.csv",
        source="surface_sample",
        deflection_mm=1.0,
        n_samples=1200,
        seed=0,
    )
    X = np.vstack([a.X_exact, b.X_exact])
    U = fld.displacement(X)
    meta = {"units": "mm", "direction": "cold_to_hot", "source": "synthetic",
            "field": fld.name}  # fmt: skip
    write_nodal_file(work / "nodes.csv", np.arange(1, len(X) + 1), X, U, meta)
    return {"n_nodes": int(len(X)), "field": fld.spec()}


def _gl_samples(face, n: int):
    """Gauss-Legendre (u, v) in the face's UV box, kept inside the trim."""
    u0, u1, v0, v1 = breptools.UVBounds(face)
    x, _ = np.polynomial.legendre.leggauss(n)
    us, vs = u0 + 0.5 * (x + 1) * (u1 - u0), v0 + 0.5 * (x + 1) * (v1 - v0)
    clf = BRepTopAdaptor_FClass2d(topods.Face(face.Oriented(TopAbs_FORWARD)), 1e-9)
    return [
        (float(u), float(v))
        for u in us
        for v in vs
        if clf.Perform(gp_Pnt2d(float(u), float(v)), True) in (TopAbs_IN, TopAbs_ON)
    ]


def _wrap(surf, u: float, v: float) -> tuple[float, float]:
    bs = Geom_BSplineSurface.DownCast(surf)
    if bs is not None:
        a, b, c, d = bs.Bounds()
        if bs.IsUPeriodic():
            u = a + (u - a) % (b - a)
        if bs.IsVPeriodic():
            v = c + (v - c) % (d - c)
    return u, v


def _type_name(face) -> str:
    from OCC.Core.GeomAbs import (
        GeomAbs_BSplineSurface,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )

    if not _TYPES:
        _TYPES.update({GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder", GeomAbs_Cone: "cone",
                       GeomAbs_Sphere: "sphere", GeomAbs_Torus: "torus",
                       GeomAbs_BSplineSurface: "bspline"})  # fmt: skip
    return _TYPES.get(BRepAdaptor_Surface(face).GetType(), "other")


def evaluate(c: VS2Case, work: Path, fld, n_gl: int = 6) -> dict[str, Any]:
    ref = ou.read_step(work / "reference.step")
    out = work / "job" / "outputs"
    pre = "" if (out / "result.brep").is_file() else "partial_"  # FAILED runs keep partial_*
    res = TopoDS_Shape()
    breptools.Read(res, str(out / f"{pre}result.brep"), BRep_Builder())
    step = out / f"{pre}result.step"
    res_step = ou.read_step(step) if step.is_file() else None
    conv = BRepBuilderAPI_NurbsConvert(BRepBuilderAPI_Copy(ref, True, False).Shape(), True).Shape()
    fr, fc, fres = ou.face_map(ref), ou.face_map(conv), ou.face_map(res)
    m: dict[str, Any] = {
        "outputs": f"{pre}result.*", "valid_brep": ou.is_valid(res),
        "valid_step": None if res_step is None else ou.is_valid(res_step),
        "topology_counts_equal": (fr.Size() == fres.Size()
                                  and ou.edge_map(ref).Size() == ou.edge_map(res).Size()),
    }  # fmt: skip
    from OCC.Core.TopExp import TopExp_Explorer

    for key, kind in (("n_solids", TopAbs_SOLID), ("n_shells", TopAbs_SHELL)):
        ex, k = TopExp_Explorer(res, kind), 0
        while ex.More():
            k += 1
            ex.Next()
        m[key] = k
    gt_pts, corr, corr_an = [], [], []
    n_ref_an = n_kept = 0
    types_ref, types_res = [], []
    for i in range(1, fr.Size() + 1):
        f0 = topods.Face(fr.FindKey(i))
        s0 = BRep_Tool.Surface(f0)
        gt_pts += [np.array(s0.Value(u, v).Coord()) for u, v in _gl_samples(f0, n_gl)]
        fcv = topods.Face(fc.FindKey(i))
        sc = BRep_Tool.Surface(fcv)
        fres_i = topods.Face(fres.FindKey(i))
        sr = BRep_Tool.Surface(fres_i)
        t_ref, t_res = _type_name(f0), _type_name(fres_i)
        types_ref.append(t_ref)
        types_res.append(t_res)
        n_ref_an += t_ref in ANALYTIC
        n_kept += t_ref in ANALYTIC and t_res == t_ref
        if t_res in ANALYTIC and t_res == t_ref:
            # analytic in, analytic out: compare at the analytic (u, v) of the reference surface
            # (a rational NurbsConvert patch has another parametrisation); a refit carries the
            # normal part of the displacement, the tangential part shows up here as slip
            for u, v in _gl_samples(f0, n_gl):
                x = np.array(s0.Value(u, v).Coord())
                y = np.array(sr.Value(u, v).Coord())
                corr_an.append(np.linalg.norm(y - fld.deform(x[None])[0]))
            continue
        for u, v in _gl_samples(fcv, n_gl):
            uu, vv = _wrap(sc, u, v)
            x = np.array(sc.Value(uu, vv).Coord())
            y = np.array(sr.Value(uu, vv).Coord())
            corr.append(np.linalg.norm(y - fld.deform(x[None])[0]))
    m["analytic_faces"] = {"kept": int(n_kept), "reference_analytic": int(n_ref_an),
                           "total_faces": int(fr.Size()), "basis": "surface types of the "
                           "result BREP read independently (BRepAdaptor_Surface)",
                           "types_result": types_res}  # fmt: skip
    gt = fld.deform(np.array(gt_pts))
    d = BRepDistance(res).distance(gt).distance
    corr_a = np.array(corr if corr else [0.0])
    corr_b = np.array(corr_an if corr_an else [0.0])
    m["gt_to_pred"] = {
        "lower_mm": float(d.max()),
        "upper_mm": None,
        "rms_mm": float(np.sqrt(np.mean(d**2))),
        "basis": "estimated",
        "n_samples": len(d),
        "method": "exact distance of phi(S0(u,v)) at Gauss-Legendre (u,v) to the "
        "result B-Rep; sampled lower bound of the one-sided max",
    }
    m["correspondence"] = {"max_mm": float(corr_a.max()), "rms_mm":
                           float(np.sqrt(np.mean(corr_a**2))), "basis": "estimated",
                           "n_samples": len(corr_a), "upper_mm": None,
                           "method": "|S_res(u,v) - phi(S0c(u,v))| at the Gauss-Legendre (u,v) "
                                     "of rsbench's NurbsConvert, B-spline result faces; exact at "
                                     "the samples"}  # fmt: skip
    m["correspondence_analytic"] = {"max_mm": float(corr_b.max()), "n_samples": len(corr_an),
                                    "basis": "estimated", "upper_mm": None,
                                    "method": "same on analytic result faces at the analytic "
                                              "(u, v) of the reference face (includes tangential "
                                              "slip a refit cannot follow)"}  # fmt: skip
    return m


def run_case(c: VS2Case, root: Path, tier: str = "engineering", cli_timeout: float = 280.0):
    work = root / "cases_vs2" / c.case_id
    row: dict[str, Any] = {"case_id": c.case_id, **asdict(c), "stage": c.stage, "tier": tier}
    t0 = time.perf_counter()
    try:
        info = prepare(c, work)
        row["n_nodes"] = info["n_nodes"]
        cli = run_cli(work, tier, cli_timeout,
                      ("--preserve-parametrisation",) if c.preserve else ())  # fmt: skip
        row.update({"cli_exit_code": cli["exit_code"], "cli_wall_s": cli["wall_s"]})
        if cli["timeout"]:
            row["status"] = "timeout"
            return row
        rep = json.loads((work / "job" / "report.json").read_text(encoding="utf-8"))
        sec = rep["sections"]
        row["run_status"] = rep["status"]
        row["verdicts"] = rep["verdicts"]
        row["issue_codes"] = sorted({i["code"] for i in rep["issues"]})
        row["error_codes"] = sorted({i["code"] for i in rep["issues"]
                                     if i["severity"] in ("error", "fatal")})  # fmt: skip
        row["peak_working_set_mb"] = rep["peak_working_set_bytes"] / 2**20
        row["stage_seconds"] = {s["name"]: s["seconds"] for s in rep["stages"]}
        row["tolerance"] = {k: rep["tolerance"].get(k) for k in ("target_mm", "floor_mm")}
        strict = sec.get("strict_validation", {}).get("criteria", [])
        s4 = next((x for x in strict if x["id"] == "S4"), None)
        if s4:
            ind = s4["details"].get("independent", {})
            row["s4"] = {"verdict": s4["details"].get("verdict"), "margin_mm": ind.get("margin_mm"),
                         "seconds": ind.get("seconds"), "level": ind.get("level"),
                         "reasons": ind.get("reasons"), "witnesses": ind.get("witnesses"),
                         "kernel": s4["details"].get("kernel", {}).get("state")}  # fmt: skip
        s6 = next((x for x in strict if x["id"] == "S6"), None)
        if s6:
            row["s6"] = {k: s6["details"].get(k) for k in
                         ("excess_max_mm", "edge_max_mm", "vertex_max_mm", "face_max_mm",
                          "limit_mm", "reference_max_mm")}  # fmt: skip
        dev = sec.get("deviation", {})
        row["tier_verdicts"] = dev.get("tier_verdicts")
        row["combined_max_error_mm"] = (dev.get("combined_max_error") or {}).get("upper_mm")
        row["product_misfit_train_mm"] = (dev.get("nodal_misfit_training") or {}).get("upper_mm")
        row["product_misfit_heldout_mm"] = (dev.get("nodal_misfit_heldout") or {}).get("upper_mm")
        cons = dev.get("consistency", {})
        row["edge_curve_dev_max_mm"] = cons.get("edge_curve_to_face_distance", {}).get("max_mm")
        row["g1_jump_max_deg"] = cons.get("g1_normal_jump", {}).get("max_deg")
        row["update"] = sec.get("morph", {}).get("update")
        mo = sec.get("morph", {})
        row["analytic_plan"] = mo.get("analytic_faces")
        row["analytic_revert_rounds"] = mo.get("analytic_revert_rounds")
        row["analytic_slip_max_mm"] = max(
            (max(v.values(), default=0.0) for v in (mo.get("analytic_slip") or {}).values()),
            default=None,
        )
        row["path"] = "morph" if mo else "affine"
        row["status"] = "ok"
        o = work / "job" / "outputs"
        if (o / "result.brep").is_file() or (o / "partial_result.brep").is_file():
            row["evaluation"] = evaluate(c, work, make_field(c, make_shape(c)))
    except Exception as exc:  # noqa: BLE001 - a case failure is a row, not a crash
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["case_wall_s"] = time.perf_counter() - t0
    return row


if __name__ == "__main__":  # worker: python -m rsbench.mode3_vs2 <case json> <root> <tier>
    spec = VS2Case(**json.loads(sys.argv[1]))
    print("ROW:" + json.dumps(run_case(spec, Path(sys.argv[2]), sys.argv[3])))
