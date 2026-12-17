"""Topology-stage experiment: boundary proposals against ground truth (no fitting).

Proposals: ``ta`` (1.3 tessellation-aware classifier), ``v13`` (+ crease confirmation: the
1.3 region cut), ``thr20/30/40`` (feature angle only), ``topo`` (recon.topology, if present).
Rows: benchmarks/manifests/redesign/topo_<tag>.jsonl.

    python benchmarks/scripts/exp_topology.py --tag t1 [--filter synth] [--workers 4]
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
TIMEOUT_S = 900


def run(case_id: str) -> dict:
    import numpy as np
    from rsbench.redesign.cases import build, tolerance_context
    from rsbench.redesign.topo_eval import _neighbours, evaluate, gt_edge_kinds

    from reshape.recon.creases import confirm_creases
    from reshape.recon.edges import INTERIOR, classify_ta
    from reshape.recon.meshgraph import build_edge_table

    c = build(case_id, WORK / "meshes")
    tc = tolerance_context(c)
    table = build_edge_table(c.V, c.T)
    kinds = gt_edge_kinds(c.shape, table, c.gt)
    nbr = _neighbours(table)
    row = {"case": case_id, "triangles": int(len(c.T)), "gt_c0_edges": int((kinds == 1).sum()),
           "gt_g1_edges": int((kinds == 2).sum())}  # fmt: skip
    t0 = time.perf_counter()
    ta = np.asarray(classify_ta(table))
    row["ta_s"] = time.perf_counter() - t0
    row["ta"] = evaluate(table, ta != INTERIOR, kinds, c.gt, nbr)
    t0 = time.perf_counter()
    lab = confirm_creases(table, ta, tc.surface_budget_mm)
    row["v13_s"] = time.perf_counter() - t0
    row["v13"] = evaluate(table, lab != INTERIOR, kinds, c.gt, nbr)
    for th in (20, 30, 40):
        row[f"thr{th}"] = evaluate(table, table.alpha > np.radians(th), kinds, c.gt, nbr)
    try:
        from reshape.recon.topology import extract
    except ImportError:
        return row
    t0 = time.perf_counter()
    topo = extract(table, tol_mm=tc.surface_budget_mm)
    row["topo_s"] = time.perf_counter() - t0
    row["topo"] = evaluate(table, topo.cut, kinds, c.gt, nbr)
    row["topo"].update(chains=len(topo.chains), junctions=int(len(topo.junctions)),
                       open_edges=int(topo.open.sum()), closed_gaps=topo.closed_gaps)  # fmt: skip
    return row


def _worker(case_id: str) -> dict:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from rsbench.mode3_simjeb import run_tree

    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
    try:
        p = run_tree([sys.executable, __file__, "--one", case_id], TIMEOUT_S, env)
    except subprocess.TimeoutExpired:
        return {"case": case_id, "status_run": "timeout"}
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
    todo = [c for c in cases["cases"] if not pats or any(p in c for p in pats)]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"topo_{a.tag}.jsonl"
    done = set()
    if path.is_file():
        done = {json.loads(x)["case"] for x in path.read_text().splitlines() if x.strip()}
    todo = [c for c in todo if c not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        for row in ex.map(_worker, todo):
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            print(row["case"], row.get("status_run"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
