"""Cost of exact vs sampled evaluation and the recommended sampling density per tier."""

from __future__ import annotations

import time

import numpy as np

CASES = [("shaft_001", "bending"), ("flange_000", "local_bump"), ("aerofoil_002", "local_bump")]
TIERS = {
    "ultra_precision": 0.001,
    "high_precision": 0.005,
    "engineering": 0.010,
    "standard": 0.050,
    "coarse": 0.100,
}
SAFETY = 3.0


def _row(part, fld):
    from exact_eval import e8_case

    for r in e8_case.stored_rows(split_ok=("val",), fields=(fld,)):
        if r["part"].startswith(part):
            return r
    raise KeyError((part, fld))


def main(save) -> None:
    from morphing.evaluate import evaluate_synthetic, evaluation_meshes, predicted_mesh
    from rsbench.metrics.distance import distance_to_mesh

    from exact_eval import e8_case
    from exact_eval.bounds import adaptive_bound, signed_projection
    from exact_eval.evaluator import _local_set, exact_evaluate
    from exact_eval.morph_adapters import gt_faces, predicted_faces
    from exact_eval.occ_distance import BRepDistance
    from exact_eval.param_surface import ParamSurfaceSet

    out: dict = {"cases": [], "verdict_driven": [], "density": {}}
    corr12_all: list[float] = []
    for ci, (part, fname) in enumerate(CASES):
        row = _row(part, fname)
        shape, fld, res, Xh = e8_case.run_morph(row)
        pred, gt = predicted_faces(res), gt_faces(res, fld)
        rec: dict = {"part": row["part"], "field": fname, "n_faces": len(pred)}
        # exact: per face and per part
        t = time.perf_counter()
        ev = exact_evaluate(res, fld, pred=pred, gt=gt)
        rec["exact_part_seconds"] = time.perf_counter() - t
        rec["exact_points"] = ev["n_points"]
        rec["exact_seconds_per_point_ms"] = 1e3 * ev["seconds_projection"] / ev["n_points"]
        rec["exact_seconds_per_face_s"] = ev["seconds_projection"] / ev["n_faces"]
        # tessellation baseline (the E8 evaluation): meshes + distances, same number of points
        t = time.perf_counter()
        meshes = evaluation_meshes(res, 0.005, 3.0)
        pm, gm = predicted_mesh(res, meshes, fld)
        t_mesh = time.perf_counter() - t
        rng = np.random.default_rng(0)
        Q = gm.vertices[
            rng.choice(len(gm.vertices), min(ev["n_points"], len(gm.vertices)), replace=False)
        ]
        t = time.perf_counter()
        distance_to_mesh(Q, pm)
        t_q = time.perf_counter() - t
        rec["tessellation"] = {
            "mesh_build_s": t_mesh,
            "n_vertices": int(len(pm.vertices)),
            "query_s_per_point_ms": 1e3 * t_q / len(Q),
            "part_seconds_mesh_plus_query": t_mesh + t_q,
        }
        if ci == 0:
            t = time.perf_counter()
            evaluate_synthetic(shape, fld, res, Xh, eval_lin_mm=0.005, eval_h_mm=3.0, max_gt=4000)
            rec["old_evaluate_synthetic_seconds"] = time.perf_counter() - t
        # level-0 smoothness constants -> required density
        face_rows = []
        for k, pf in enumerate(pred):
            local = _local_set(gt, pf, 0.5)
            ab = adaptive_bound(
                pf, lambda uv, pf=pf, local=local: signed_projection(pf, local, uv), n0=12, depth=0
            )
            hu = (pf.uv_hi[0] - pf.uv_lo[0]) / 12
            hv = (pf.uv_hi[1] - pf.uv_lo[1]) / 12
            corr12 = SAFETY * ab["M"] * (hu * hu + hv * hv) / 8.0
            face_rows.append({"face": k, "M": ab["M"], "corr12_mm": corr12, "lb0": ab["lb0"]})
            corr12_all.append(corr12)
        rec["faces_level0"] = face_rows
        # verdict-driven cost on the worst face
        worst = max(face_rows, key=lambda r: r["lb0"])["face"]
        pf = pred[worst]
        local = _local_set(gt, pf, 0.5)
        for tname, tol in TIERS.items():
            t = time.perf_counter()
            ab = adaptive_bound(
                pf,
                lambda uv, pf=pf, local=local: signed_projection(pf, local, uv),
                n0=12,
                target=tol,
            )
            out["verdict_driven"].append(
                {
                    "part": row["part"],
                    "face": worst,
                    "tier": tname,
                    "target_mm": tol,
                    "lb": ab["lb"],
                    "ub": ab["ub"],
                    "evals": ab["evals"],
                    "seconds": time.perf_counter() - t,
                    "outcome": "fail"
                    if ab["lb"] > tol
                    else ("pass_heuristic" if ab["ub"] <= tol else "inconclusive"),
                }
            )
        out["cases"].append(rec)
        print(part, fname, "done", flush=True)
    c = np.array(corr12_all)
    for tname, tol in TIERS.items():
        delta = tol / 5.0
        n_req = 12.0 * np.sqrt(np.maximum(c, 1e-30) / delta)
        n_req = np.maximum(n_req, 4.0)
        out["density"][tname] = {
            "target_mm": tol,
            "allowed_second_order_correction_mm": delta,
            "nodes_per_direction_per_face_median": float(np.median(n_req)),
            "nodes_per_direction_per_face_p90": float(np.percentile(n_req, 90)),
            "nodes_per_direction_per_face_max": float(n_req.max()),
        }
    # OCC exact distance on an exact transformed B-Rep, per point
    shape, fld, res, _ = e8_case.run_morph(_row("shaft_001", "bending"))
    bd = BRepDistance(res.conv)
    pts = np.vstack([p.eval(p.quadrature((2, 2), 2)[0]) for p in predicted_faces(res)])[:400]
    t = time.perf_counter()
    bd.distance(pts)
    out["occ_brep_distance_ms_per_point"] = 1e3 * (time.perf_counter() - t) / len(pts)
    t = time.perf_counter()
    ParamSurfaceSet(gt_faces(res, fld)).distance(pts)
    out["param_engine_ms_per_point_incl_build"] = 1e3 * (time.perf_counter() - t) / len(pts)
    save("cost", out)
