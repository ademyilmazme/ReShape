"""Phase 2a experiment: arrangement-based assembly vs the 1.3 label-based assembly.

Both assemble the same input: ground-truth regions of the mesh, each with the analytic surface
ReShape fits to it (cases with a region no analytic type fits are reported, not assembled).
Rows: benchmarks/manifests/redesign/exp2a_<tag>.jsonl.

    python benchmarks/scripts/exp_2a_assembly.py --tag a1 [--filter synth] [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks" / "manifests" / "redesign"
WORK = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "benchmarks" / "redesign"
TIMEOUT_S = 600


def _metrics(shape, ref, V, T) -> dict:
    import numpy as np
    from rsbench.metrics.continuity import edge_continuity

    from reshape.kernel import BRepDistance, ShapeHandle, analyzer_report, solid_report
    from reshape.kernel.sampling import area_samples

    h = ShapeHandle.from_shape(shape, "x")
    so = solid_report(h)
    row = {"valid": analyzer_report(h).valid,
           "one_closed_solid": bool(so.n_solids == 1 and all(so.shells_closed)
                                    and so.far_point_outside),
           "faces": len(h.index.faces), "edges": len(h.index.edges),
           "vertices": len(h.index.vertices), "types": h.index.surface_type_counts()}  # fmt: skip
    rng = np.random.default_rng(0)

    def sub(P):
        return P[rng.choice(len(P), 20000, replace=False)] if len(P) > 20000 else P

    try:
        d1 = BRepDistance(h).distance(sub(area_samples(ref, 0.5)[0])).distance
        d2 = BRepDistance(ref).distance(sub(area_samples(h, 0.5)[0])).distance
    except Exception as exc:  # noqa: BLE001 - a face that cannot be tessellated
        row["metric_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["valid"] = False
        return row
    d = np.concatenate([d1, d2])
    row.update(true_error_max_mm=float(d.max()), true_error_rms_mm=float(np.sqrt(np.mean(d * d))),
               missing_max_mm=float(d1.max()))  # fmt: skip
    if row["faces"] <= 2000:
        row["continuity"] = edge_continuity(shape, g1_tol_deg=1.0).summary()
    return row


def run(case_id: str) -> dict:
    import numpy as np
    import trimesh
    from rsbench.metrics.continuity import edge_continuity
    from rsbench.redesign import arrangement as A
    from rsbench.redesign.cases import build, tolerance_context

    from reshape.kernel import ShapeHandle
    from reshape.kernel.build import analytic_solid

    c = build(case_id, WORK / "meshes")
    tc = tolerance_context(c)
    tol, cap = tc.surface_budget_mm, 2.0 * c.sagitta_mm + 1e-4
    ref = ShapeHandle.from_shape(c.shape, "gt")
    row = {"case": case_id, "triangles": int(len(c.T)), "gt_faces": len(ref.index.faces),
           "gt_edges": len(ref.index.edges), "gt_vertices": len(ref.index.vertices),
           "gt_types": ref.index.surface_type_counts(),
           "gt_continuity": edge_continuity(c.shape, g1_tol_deg=1.0).summary()}  # fmt: skip
    t0 = time.perf_counter()
    fits, unfit, table = A.fit_regions(c.V, c.T, c.gt, tol, cap)
    row.update(fit_s=time.perf_counter() - t0, unfit_regions=len(unfit))
    if unfit:
        row["skipped"] = "regions without an analytic fit"
        return row
    t0 = time.perf_counter()
    try:
        h, binfo = analytic_solid(c.V, c.T, c.gt, fits, sew_tolerance_mm=max(1e-4, 0.1 * tol),
                                  origin="mode1")  # fmt: skip
        row["v13"] = {"seconds": time.perf_counter() - t0, "build": {
            k: v for k, v in binfo.items() if isinstance(v, (int, float, str))}}  # fmt: skip
        if h is not None:
            row["v13"].update(_metrics(h.shape, ref, c.V, c.T))
    except Exception as exc:  # noqa: BLE001 - recorded
        row["v13"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    t0 = time.perf_counter()
    try:
        bl = A.blends(c.V, c.T, c.gt, fits, table)
        mesh = trimesh.Trimesh(c.V, c.T, process=False)

        def sd(P):  # inside by ray parity (the winding of the mesh may be inverted)
            P = np.asarray(P, float)
            d = trimesh.proximity.closest_point(mesh, P)[1]
            return np.where(mesh.contains(P), d, -d)

        shape, info = A.arrangement_solid(c.V, c.T, c.gt, fits, bl, tol, sd)
        t1 = time.perf_counter()
        if shape is not None:
            shape, finfo = A.add_fillets(shape, c.V, c.T, c.gt, fits, bl)
            info.update(finfo, fillet_s=time.perf_counter() - t1)
        row["arr"] = {"seconds": time.perf_counter() - t0, **info}
        if shape is not None:
            row["arr"].update(_metrics(shape, ref, c.V, c.T))
    except Exception as exc:  # noqa: BLE001 - recorded
        row["arr"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return row


def _worker(case_id: str) -> dict:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from rsbench.mode3_simjeb import run_tree

    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
    t0 = time.perf_counter()
    try:
        p = run_tree([sys.executable, __file__, "--one", case_id], TIMEOUT_S, env)
    except subprocess.TimeoutExpired:
        return {"case": case_id, "status_run": "timeout", "seconds": time.perf_counter() - t0}
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line:
        return json.loads(line[4:])
    return {"case": case_id, "status_run": "error", "error": (p.stderr or p.stdout)[-800:]}


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]
        try:
            row = {**run(sys.argv[2]), "status_run": "ok"}
        except Exception as exc:  # noqa: BLE001
            row = {"case": sys.argv[2], "status_run": "error",
                   "error": f"{type(exc).__name__}: {exc}"[:400]}  # fmt: skip
        print("ROW:" + json.dumps(row, default=str), flush=True)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--filter", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cases = json.loads((ROOT / "benchmarks" / "manifests" / "redesign_cases.json").read_text())
    pats = [p for p in a.filter.split(",") if p]
    todo = [c for c in cases["cases"] if (not pats or any(p in c for p in pats))
            and not c.startswith("fe:")]  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"exp2a_{a.tag}.jsonl"
    done = set()
    if path.is_file():
        done = {json.loads(x)["case"] for x in path.read_text().splitlines() if x.strip()}
    todo = [c for c in todo if c not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        for row in ex.map(_worker, todo):
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            brief = {k: {q: row[k].get(q) for q in ("valid", "faces", "true_error_max_mm",
                                                     "seconds", "failed", "error")}
                     for k in ("v13", "arr") if isinstance(row.get(k), dict)}  # fmt: skip
            print(row["case"], row.get("status_run"), row.get("gt_faces"),
                  row.get("skipped", ""), brief, flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
