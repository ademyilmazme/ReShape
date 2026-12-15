"""Run the Mode 3 benchmark stages 1-3 (VS1): one worker process per case, hard timeout.

    python benchmarks/scripts/run_mode3_bench.py [--workers 2] [--timeout 300] [--budget-min 30]

Rows are appended to ``data/benchmarks/experiments/phase4/mode3_vs1.jsonl`` as soon as a case
finishes; case ids already present are skipped (never recomputed). A case that exceeds its
timeout becomes a ``timeout`` row and is not retried; after the job budget the remaining
cases are listed as skipped. Only dev/val parts and fixed known-answer solids are run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from rsbench.manifest import write_manifest  # noqa: E402
from rsbench.mode3_bench import STRICT, build_cases  # noqa: E402

OUT = ROOT / "data" / "benchmarks" / "experiments" / "phase4"
ROWS = OUT / "mode3_vs1.jsonl"
ROW_KEYS = ("case_id", "split", "stage", "motion", "run_status", "strict_pass",
            "cli_wall_s", "peak_working_set_mb", "status")  # fmt: skip
MANIFEST = ROOT / "benchmarks" / "manifests" / "p4_vs1_results.json"


def _worker(spec, timeout: float, tier: str) -> dict:
    cmd = [sys.executable, "-m", "rsbench.mode3_bench", json.dumps(asdict(spec)), str(OUT), tier]
    env = {"PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
    import os

    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, **env})  # fmt: skip
        line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
        if line:
            return json.loads(line[4:])
        return {**asdict(spec), "case_id": spec.case_id, "status": "error",
                "error": (p.stderr or p.stdout)[-400:]}  # fmt: skip
    except subprocess.TimeoutExpired:
        return {**asdict(spec), "case_id": spec.case_id, "status": "timeout",
                "case_wall_s": time.perf_counter() - t0}  # fmt: skip


def summarise(rows: list[dict], skipped: list[str]) -> dict:
    ev = [r for r in rows if r.get("evaluation")]
    return {
        "stages": "1 rigid, 2 uniform expansion/contraction (+-2 %), 3 simple analytic solids",
        "splits_used": sorted({r["split"] for r in rows}),
        "test_split_used": False,
        "n_cases": len(rows), "n_skipped_by_budget": len(skipped), "skipped": skipped,
        "n_timeout": sum(r.get("status") == "timeout" for r in rows),
        "n_run_success": sum(r.get("run_status") == "success" for r in rows),
        "n_strict_pass": sum(bool(r.get("strict_pass")) for r in rows),
        "n_types_kept": sum(bool(r["evaluation"]["types_kept"]) for r in ev),
        "max_param_rel_err": max(
            (r["evaluation"]["max_param_rel_err"] or 0 for r in ev), default=None
        ),
        "max_vertex_distance_mm": max(
            (r["evaluation"]["max_vertex_distance_mm"] or 0 for r in ev), default=None
        ),
        "max_sampled_distance_lower_bound_mm": max(
            (r["evaluation"]["sampled_distance_step"]["lower_mm"] for r in ev), default=None),
        "distance_basis": "estimated: lower bound (exact projections at samples), no upper bound",
        "strict_criteria": list(STRICT),
        "rows_file": str(ROWS.relative_to(ROOT)).replace("\\", "/"),
        "rows": [{k: r.get(k) for k in ROW_KEYS}
                 for r in rows],
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--budget-min", type=float, default=30.0)
    ap.add_argument("--tier", default="engineering")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = (
        {json.loads(x)["case_id"] for x in ROWS.read_text().splitlines() if x}
        if ROWS.exists()
        else set()
    )
    todo = [c for c in build_cases() if c.case_id not in done]
    t_end = time.perf_counter() + 60 * a.budget_min
    skipped: list[str] = []

    def job(c):
        if time.perf_counter() > t_end:
            skipped.append(c.case_id)
            return None
        row = _worker(c, a.timeout, a.tier)
        with ROWS.open("a", encoding="utf-8") as fh:  # appended as soon as the case is done
            fh.write(json.dumps(row) + "\n")
        print(c.case_id, row.get("status"), row.get("run_status"), flush=True)
        return row

    with ThreadPoolExecutor(max(1, min(a.workers, 2))) as ex:
        list(ex.map(job, todo))
    rows = [json.loads(x) for x in ROWS.read_text().splitlines() if x]
    write_manifest(MANIFEST, summarise(rows, skipped))
    print(f"{len(rows)} rows, skipped by budget: {len(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
