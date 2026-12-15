"""Run the exact-evaluation probe sections and aggregate the results.

    python research/prototypes/exact_eval/run_probe.py known|floor|props|synth|e8|cost|aggregate

Raw outputs go to ``data/benchmarks/experiments/exact_eval/`` (Git-ignored); ``aggregate`` writes
the small summary ``benchmarks/manifests/p3_exact_eval_results.json``.
E8 re-evaluation uses dev or val parts only (``rsbench.manifest.split_of``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "benchmarks", ROOT / "research" / "prototypes"):
    sys.path.insert(0, str(p))

RAW = ROOT / "data" / "benchmarks" / "experiments" / "exact_eval"
MANIFEST = ROOT / "benchmarks" / "manifests" / "p3_exact_eval_results.json"

#: (part-prefix, field) combinations re-evaluated from the stored *val* rows of E8
E8_CASES = [
    ("shaft_001", "bending"),
    ("shaft_001", "torsion"),
    ("shaft_001", "local_bump"),
    ("flange_000", "bending"),
    ("flange_000", "local_bump"),
    ("bspline_solid_002", "bending"),
    ("aerofoil_002", "local_bump"),
    ("disk_002", "torsion"),
    ("cover_plate_000", "torsion"),
    ("bracket_001", "bending"),
]
DENSE_REF = {("shaft_001", "bending"), ("flange_000", "local_bump"), ("aerofoil_002", "local_bump")}
AFFINE_CASES = [("shaft_001", "uniform_expansion"), ("shaft_001", "rigid")]


def _save(name: str, obj) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def _load(name: str):
    return json.loads((RAW / f"{name}.json").read_text())


# -- sections -------------------------------------------------------------------------


def sec_known():
    from exact_eval import known_answer

    out = known_answer.run_all()
    _save("known", out)
    for k, v in out.items():
        print(f"{k:40s} max_err={v['max_err']:.2e}  {v['seconds']:.2f}s")


def sec_floor():
    from exact_eval import numerics

    out = {"occ": numerics.floor_vs_offset(), "param": numerics.param_floor_vs_offset()}
    _save("floor", out)
    for r in out["occ"] + out["param"]:
        print({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()})


def sec_props():
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_NurbsConvert
    from OCC.Core.gp import gp_GTrsf, gp_Mat, gp_XYZ
    from rsbench.occ_utils import read_step

    from exact_eval import e8_case, numerics

    path = e8_case.part_path("bspline_solid_002")
    sh = read_step(path)
    nurbs = BRepBuilderAPI_NurbsConvert(sh, True).Shape()
    A = [[1.2, 0.1, 0.0], [0.0, 0.9, 0.05], [0.02, 0.0, 1.1]]
    g = gp_GTrsf()
    g.SetVectorialPart(gp_Mat(*[x for row in A for x in row]))
    g.SetTranslationPart(gp_XYZ(3.0, -2.0, 1.0))
    tr = BRepBuilderAPI_GTransform(nurbs, g, True).Shape()
    import numpy as np
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps

    def vol(s, eps):
        p = GProp_GProps()
        t = time.perf_counter()
        brepgprop.VolumeProperties(s, p, eps, False, False)
        return p.Mass(), time.perf_counter() - t

    det = float(np.linalg.det(np.array(A)))
    rows = numerics.volume_area_accuracy()
    ref0, _ = vol(nurbs, 1e-12)
    for eps in (1e-3, 1e-6, 1e-9, 1e-12):
        v0, t0 = vol(nurbs, eps)
        v1, t1 = vol(tr, eps)
        rows.append(
            {
                "shape": "bspline_solid_002 (val) GTransform det-scaling",
                "quantity": "vol",
                "eps": eps,
                "rel_err_vs_det_scaling": float(abs(v1 / v0 - det) / det),
                "rel_diff_vs_eps1e-12": float(abs(v0 - ref0) / ref0),
                "seconds": t0 + t1,
            }
        )
    _save("props", rows)
    for r in rows:
        print({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()})


def sec_synth():
    from exact_eval import bounds_synth

    rows = bounds_synth.run()
    _save("synth_bounds", rows)
    for r in rows:
        print(
            f"sigma={r['sigma_mm']} n={r['n_nodes']:3d} true={r['true_max_mm']:.3e} "
            f"node={r['lb_node']:.3e} asc={r['lb_ascent']:.3e} lip1={r['ub_lipschitz_unit']:.2e} "
            f"lipF={r['ub0_field_lipschitz']:.2e} so0={r['ub0_second_order']:.2e} "
            f"adapt=[{r['lb_adaptive']:.3e},{r['ub_adaptive']:.3e}] "
            f"ev={r['adaptive_evals']} ok={r['ub_holds']}"
        )


def _find_row(part_prefix: str, field: str):
    from exact_eval import e8_case

    rows = e8_case.stored_rows(split_ok=("val",), fields=(field,))
    for r in rows:
        if r["part"].startswith(part_prefix):
            return r
    return None


def _affine_row(part_prefix: str, field: str):
    base = _find_row(part_prefix, "bending") or _find_row(part_prefix, "torsion")
    row = dict(base)
    row["field"] = field
    row["metrics"] = None
    return row


def eval_case(task: dict) -> dict:
    """One E8 val case: morph again, exact evaluation, bounds, old-vs-new verdicts."""
    import numpy as np
    from rsbench.manifest import split_of
    from rsbench.occ_utils import bounding_box
    from rsbench.tolerances import TIERS_MM, InputCharacteristics, floor

    from exact_eval import e8_case, floor_model
    from exact_eval.evaluator import bound_report, exact_evaluate
    from exact_eval.morph_adapters import gt_faces, predicted_faces
    from exact_eval.param_surface import ParamSurfaceSet

    row = task["row"]
    out = {
        "part": row["part"],
        "field": row["field"],
        "family": row["family"],
        "split": split_of(row["part"]),
    }
    try:
        assert out["split"] in ("dev", "val")
        t0 = time.perf_counter()
        shape, fld, res, _ = e8_case.run_morph(row)
        out["seconds_morph"] = time.perf_counter() - t0
        pred, gt = predicted_faces(res), gt_faces(res, fld)
        lo, hi = bounding_box(shape)
        diag = float(np.linalg.norm(hi - lo))
        maxc = float(max(np.abs(lo).max(), np.abs(hi).max()))
        ev = exact_evaluate(res, fld, pred=pred, gt=gt)
        ev_fine = (
            exact_evaluate(res, fld, n_cells=(6, 6), order=4, pred=pred, gt=gt)
            if task.get("fine")
            else None
        )
        out["exact"] = {k: v for k, v in ev.items() if k != "per_face"}
        out["exact_per_face"] = ev["per_face"]
        if ev_fine is not None:
            out["exact_fine"] = {k: v for k, v in ev_fine.items() if k != "per_face"}
        bd = bound_report(
            res, fld, pred, gt, n_nodes=12, top_faces=2, dense_ref=task.get("dense", False)
        )
        out["bounds"] = {k: v for k, v in bd.items() if k != "faces"}
        out["bounds_faces"] = [
            {
                "face": f["face"],
                "lb": f["adaptive"]["lb"],
                "ub": f["adaptive"]["ub"],
                "ub0_second_order": f["adaptive"]["ub0_second_order"],
                "M": f["adaptive"]["M"],
                "L": f["adaptive"]["L"],
                "evals": f["adaptive"]["evals"],
                "converged": f["adaptive"]["converged"],
                "corr_ub": f["so_corr"]["ub"],
            }
            for f in bd["faces"]
        ]
        # old (tessellation) method, stored
        if row.get("metrics"):
            m = row["metrics"]
            old_meas = max(m["eval_lin_mm"], m["eval_mesh_chord_error_max_mm"])
            ch_old = InputCharacteristics(
                max_abs_coordinate_mm=maxc, diagonal_mm=diag, measurement_resolution_mm=old_meas
            )
            out["old"] = {
                "hausdorff": m["hausdorff_mm"],
                "correspondence_max": m["gt_correspondence"]["max"],
                "measurement_mm": old_meas,
                "tiers_hausdorff": m["tiers_hausdorff"],
                "tiers_correspondence": m["tiers_correspondence_max"],
                "floor_mm": float(floor(ch_old).total_mm),
            }
        # new floor and verdicts
        quad_unc = (
            abs(ev["correspondence"]["rms"] - (ev_fine or ev)["correspondence"]["rms"])
            if ev_fine
            else 0.0
        )
        ch_new = floor_model.characteristics(maxc, diag, quadrature_uncertainty_mm=0.0)
        out["new_floor_mm"] = float(floor(ch_new).total_mm)
        out["quadrature_uncertainty_rms_mm"] = quad_unc
        lb = max(bd["lb_adaptive"], bd["lb_ascent"], ev["hausdorff_lb"])
        ub = bd["ub_adaptive"]
        out["hausdorff_bracket"] = {"lb": lb, "ub": ub, "ub_rigorous": False}
        out["verdicts_hausdorff_new"] = {
            t: floor_model.verdict(lb, max(ub, lb), tol, ch_new, ub_rigorous=False)["status"]
            for t, tol in TIERS_MM.items()
        }
        # Mode 3 metric: correspondence (exact, no projection)
        c_lb = ev["correspondence"]["max"]
        c_ub = bd["ub_corr_second_order"]
        cn = bd["control_net"]
        rig = bool(cn.get("applicable"))
        if rig:
            c_ub = min(c_ub, cn["ub"])
        out["correspondence_bracket"] = {"lb": c_lb, "ub": max(c_ub, c_lb), "ub_rigorous": rig}
        out["verdicts_correspondence_new"] = {
            t: floor_model.verdict(c_lb, max(c_ub, c_lb), tol, ch_new, ub_rigorous=rig)["status"]
            for t, tol in TIERS_MM.items()
        }
        # affine cross-check: exact transformed B-Rep vs phi(S0) engine
        if getattr(fld, "is_affine", False):
            from exact_eval.occ_distance import BRepDistance

            shp = fld.transform_shape(res.conv)
            bdist = BRepDistance(shp)
            GS = ParamSurfaceSet(gt)
            rng = np.random.default_rng(3)
            pts = []
            for k in range(len(pred)):
                uv, _ = pred[k].quadrature((2, 2), 2)
                if len(uv):
                    P = pred[k].eval(uv)
                    pts.append(P + rng.normal(scale=0.02, size=P.shape))
            pts = np.vstack(pts)[:600]
            d_occ = bdist.distance(pts).distance
            d_par = GS.distance(pts)[0]
            out["affine_crosscheck"] = {
                "n": len(pts),
                "max_abs_diff_mm": float(np.abs(d_occ - d_par).max()),
                "max_dist_mm": float(d_occ.max()),
            }
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-800:]
    return out


def eval_rev(task: dict) -> dict:
    """Reverse-direction and correspondence bounds for one E8 val case (re-morphs)."""
    from exact_eval import e8_case
    from exact_eval.evaluator import reverse_and_correspondence_bounds
    from exact_eval.morph_adapters import gt_faces, predicted_faces

    row = task["row"]
    out = {"part": row["part"], "field": row["field"]}
    try:
        t0 = time.perf_counter()
        _, fld, res, _ = e8_case.run_morph(row)
        pred, gt = predicted_faces(res), gt_faces(res, fld)
        out.update(reverse_and_correspondence_bounds(res, fld, pred, gt))
        out["seconds"] = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-800:]
    return out


def sec_e8rev(workers: int):
    tasks = [{"row": _find_row(p, f)} for p, f in E8_CASES]
    tasks += [{"row": _affine_row(p, f)} for p, f in AFFINE_CASES]
    out = []
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(eval_rev, tasks):
            out.append(r)
            print(
                r["part"],
                r["field"],
                r.get("error", "ok"),
                f"{time.perf_counter() - t0:.0f}s",
                flush=True,
            )
            _save("e8rev", out)
    print("done", time.perf_counter() - t0)


def sec_e8(workers: int):
    tasks = []
    for part, fld in E8_CASES:
        row = _find_row(part, fld)
        if row is None:
            print("missing row", part, fld)
            continue
        tasks.append(
            {"row": row, "dense": (part, fld) in DENSE_REF, "fine": (part, fld) in DENSE_REF}
        )
    for part, fld in AFFINE_CASES:
        tasks.append({"row": _affine_row(part, fld), "dense": False, "fine": False})
    out = []
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(eval_case, tasks):
            out.append(r)
            print(
                r["part"],
                r["field"],
                "error" in r and r["error"] or "ok",
                f"{time.perf_counter() - t0:.0f}s",
                flush=True,
            )
            _save("e8", out)
    print("done", time.perf_counter() - t0)


def _status(lb: float, ub: float, target: float, floor_mm: float, rigorous: bool) -> str:
    """Same logic as ``floor_model.verdict`` from a stored bracket and floor."""
    if target < floor_mm:
        return "not_resolvable"
    if lb > target:
        return "fail"
    if ub <= target:
        return "pass" if rigorous else "pass_heuristic"
    return "inconclusive"


def _summarise(e8: list[dict], rev: list[dict]) -> dict:
    """Merge forward and reverse bounds; old-vs-new verdict table per case and transitions."""
    from rsbench.tolerances import TIERS_MM

    revd = {(r["part"], r["field"]): r for r in rev or [] if "error" not in r}
    cases, trans = [], {}
    for r in e8:
        if "error" in r:
            continue
        rv = revd.get((r["part"], r["field"]))
        if rv is None:
            continue
        fl = r["new_floor_mm"]
        lb = max(r["hausdorff_bracket"]["lb"], rv["reverse_lb"])
        ub = max(r["bounds"]["ub_adaptive"], rv["reverse_ub"], lb)
        cn = rv["control_net_local"]
        c_lb = max(r["exact"]["correspondence"]["max"], rv["corr_lb"])
        c_ub = max(rv["corr_ub"], c_lb)
        rig = bool(cn.get("applicable"))
        if rig:
            c_ub = max(min(c_ub, cn["ub"]), c_lb)
        rec = {
            "part": r["part"],
            "field": r["field"],
            "floor_old_mm": r.get("old", {}).get("floor_mm"),
            "floor_new_mm": fl,
            "hausdorff_old_mm": r.get("old", {}).get("hausdorff"),
            "hausdorff_new_lb_mm": lb,
            "hausdorff_new_ub_mm": ub,
            "directions_lb_mm": [r["exact"]["pred_to_gt"]["max"], r["exact"]["gt_to_pred"]["max"]],
            "rms_new_mm": r["exact"]["rms_sym"],
            "rms_quadrature_uncertainty_mm": r.get("quadrature_uncertainty_rms_mm"),
            "corr_new_lb_mm": c_lb,
            "corr_new_ub_mm": c_ub,
            "corr_ub_rigorous": rig,
            "tiers_old": r.get("old", {}).get("tiers_hausdorff"),
            "tiers_new_hausdorff": {t: _status(lb, ub, v, fl, False) for t, v in TIERS_MM.items()},
            "tiers_new_correspondence": {
                t: _status(c_lb, c_ub, v, fl, rig) for t, v in TIERS_MM.items()
            },
            "affine_crosscheck": r.get("affine_crosscheck"),
            "seconds_exact_evaluate": r["exact"]["seconds_total"],
            "evals_bounds": r["bounds"]["evals_total"],
        }
        cases.append(rec)
        if rec["tiers_old"]:
            for t in TIERS_MM:
                key = f"{t}: {rec['tiers_old'][t]} -> {rec['tiers_new_hausdorff'][t]}"
                trans[key] = trans.get(key, 0) + 1
    return {"cases": cases, "transitions_hausdorff_old_to_new": dict(sorted(trans.items()))}


def sec_aggregate():
    out = {
        "schema": "p3_exact_eval_results/1",
        "note": "see research/prototypes/exact_eval/README.md",
    }
    for name in ("known", "floor", "props", "synth_bounds", "e8", "e8rev", "cost"):
        try:
            out[name] = _load(name)
        except FileNotFoundError:
            out[name] = None
    if out["e8"] and out["e8rev"]:
        out["e8_summary"] = _summarise(out["e8"], out["e8rev"])
    for key in ("e8", "e8rev"):
        for r in out[key] or []:
            for k in ("trace", "exact_per_face", "bounds_faces", "reverse", "corr"):
                r.pop(k, None)
    if out["cost"]:
        for c in out["cost"]["cases"]:
            c.pop("faces_level0", None)
    MANIFEST.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", MANIFEST.relative_to(ROOT), MANIFEST.stat().st_size, "bytes")
    if "e8_summary" in out:
        print(json.dumps(out["e8_summary"]["transitions_hausdorff_old_to_new"], indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "section", choices=["known", "floor", "props", "synth", "e8", "e8rev", "cost", "aggregate"]
    )
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.section == "e8":
        sec_e8(min(a.workers, 4))
    elif a.section == "e8rev":
        sec_e8rev(min(a.workers, 4))
    elif a.section == "cost":
        from exact_eval import cost

        cost.main(_save)
    else:
        {
            "known": sec_known,
            "floor": sec_floor,
            "props": sec_props,
            "synth": sec_synth,
            "aggregate": sec_aggregate,
        }[a.section]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
