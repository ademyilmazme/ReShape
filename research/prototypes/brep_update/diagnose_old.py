"""Diagnosis of the E8 face-rebuild + sewing failures (re-runs ``morphing.assemble`` on the 24
test cases of E8 and classifies shells, free edges and BRepCheck statuses).

    python research/prototypes/brep_update/diagnose_old.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "research" / "prototypes"))
OUT = ROOT / "data" / "benchmarks" / "experiments" / "brep_update" / "results" / "p3_old_diag.jsonl"
CFG = ROOT / "research" / "prototypes" / "morphing" / "tuned_config.json"


def one(task: dict) -> dict:
    from morphing.assemble import assemble
    from morphing.morph import Options, morph

    from brep_update import checks
    from brep_update.driver import prepare

    row = {k: task[k] for k in ("part", "family", "edge", "policy")}
    try:
        shape, _, X, U, tr, _, res, _ = prepare(task)
        if task["policy"] != "convert":  # the E8 morph with the analytic refit
            res = morph(shape, X[tr], U[tr], replace(Options(), **task["options"]))
        old, rep = assemble(res, 0.01)
        row["e8_status"] = rep.get("status")
        row["sewing_free_edges"] = rep.get("free_edges_after_sewing")
        row["diagnosis"] = checks.diagnose_shape(old)
        row["counts"] = checks.topology_counts(old)
        row["ref_counts"] = checks.topology_counts(shape)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    from run_probe import test_tasks

    tasks = test_tasks(json.loads(CFG.read_text()))
    with mp.get_context("spawn").Pool(min(args.workers, 4)) as pool:
        rows = pool.map(one, tasks)
    OUT.write_text("\n".join(json.dumps(r, default=float) for r in rows) + "\n")
    fail = [r for r in rows if r.get("e8_status") != "valid"]
    agg: Counter = Counter()
    for r in fail:
        d = r["diagnosis"]
        agg["failing cases"] += 1
        agg["with free edges (excl. degenerate)"] += d["free_edges"] > 0
        agg["free edges next to an analytic face"] += (
            d["free_edge_types"].get("analytic_neighbour", 0) > 0
        )
        agg["free edges on a periodic (closed) surface"] += (
            d["free_edge_types"].get("periodic_face", 0) > 0
        )
        agg["no solid"] += r["counts"]["solids"] == 0
        agg["shells != 1"] += r["counts"]["shells"] != 1
        agg["edge tolerance > 1 mm"] += d["tolerances"]["edge_max"] > 1.0
        agg["vertex count differs from reference"] += (
            r["counts"]["vertices"] != r["ref_counts"]["vertices"]
        )
    print(json.dumps(dict(agg), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
