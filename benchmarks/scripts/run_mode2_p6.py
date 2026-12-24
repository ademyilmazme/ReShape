"""Phase 6: Mode 2 (reference CAD + deformed STL) on the synthetic families.

    python benchmarks/scripts/run_mode2_p6.py --split devval --tier standard
    python benchmarks/scripts/run_mode2_p6.py --split test --tier standard   # once, at the end

Cases: the Phase 4 synthetic dev/val cases (``build_vs3_cases`` + ``build_vs4_cases``) or the
test cases of VS5 (``build_test_cases``, stages 3-8). For each case the deformed STL is the exact
field applied to a 0.01 mm tessellation of the part (float32; correspondence withheld). Each case
runs in its own process (timeout 600 s, tree kill). Besides the product's own shape verdict
(two-sided distance to the STL), the true shape error is measured: exact deformed-surface points
(reference area samples moved by the exact field) to the result B-Rep. Rows go to
``data/benchmarks/experiments/phase6/mode2_<split>_<tier>.jsonl``; the summary to
``benchmarks/manifests/p6_mode2_<split>_<tier>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "data" / "benchmarks" / "experiments" / "phase6"
TIMEOUT_S = 600.0


#: the ReShape sources under test (a frozen copy while the working tree is being changed)
SRC = Path(os.environ.get("RESHAPE_BENCH_SRC", str(ROOT / "src")))


def _cases(split: str):
    from rsbench.mode3_vs2 import build_vs3_cases, build_vs4_cases
    from rsbench.mode3_vs5 import build_test_cases

    if split == "test":
        return build_test_cases()[1]
    seen, out = set(), []
    for c in build_vs3_cases() + build_vs4_cases():
        if c.case_id not in seen:
            seen.add(c.case_id)
            out.append(c)
    return out


MESHES = {"fine": (0.01, 0.1), "coarse": (0.1, 0.35)}  # tessellation: deflection mm, angle rad


def run_one(spec: dict, root: str, tier: str, mesh: str = "fine") -> dict:
    """In the case process: inputs, Mode 2 run, true shape error."""
    import numpy as np
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
    from rsbench import occ_utils as ou
    from rsbench.deform import make_mode2_input
    from rsbench.metrics.dstats import distance_summary
    from rsbench.mode3_vs2 import VS2Case, make_field, make_shape

    from reshape.api import morph_to_mesh
    from reshape.core.tolerance import TIERS_MM
    from reshape.kernel import BRepDistance, read_step
    from reshape.kernel.sampling import area_samples

    c = VS2Case(**spec)
    work = Path(root) / c.case_id
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    shape = make_shape(c)
    fld = make_field(c, shape)
    ou.write_step(shape, work / "reference.step")
    defl, ang = MESHES[mesh]
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), fld, work / "mesh.stl",
                     deflection_mm=defl, angular_rad=ang)  # fmt: skip
    prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    r = morph_to_mesh(work / "reference.step", work / "mesh.stl", tolerance=tier,
                      output_dir=work / "job")  # fmt: skip
    wall = time.perf_counter() - t1
    row = {**spec, "tier": tier, "status": r.status.value, "wall_s": wall, "prepare_s": prep,
           "issue_codes": sorted({i.code for i in r.issues}),
           "verdicts": dict(r.report.verdicts),
           "deviation": r.report.sections.get("deviation"),
           "correspondence": r.report.sections.get("correspondence"),
           "path": "morph" if "morph" in r.report.sections else "affine",
           "peak_mib": r.report.peak_working_set_bytes / 2**20,
           "runtime": r.report.sections.get("runtime"),
           "stage_seconds": {st["name"]: st["seconds"] for st in r.report.stages}}  # fmt: skip
    res = r.outputs.get("step") or r.outputs.get("partial_step")
    if res is not None:
        ref = read_step(work / "reference.step").handle
        X = area_samples(ref, 1.0)[0]
        if len(X) > 20000:
            X = X[np.random.default_rng(0).choice(len(X), 20000, replace=False)]
        Y = X + fld.displacement(X)
        d = BRepDistance(read_step(res).handle).distance(Y).distance
        row["true_shape_error_max_mm"] = float(d.max())
        row["true_shape_error_p99_mm"] = float(np.percentile(d, 99))
        row["true_shape_error"] = distance_summary(d, TIERS_MM[tier])
    return row


def _worker(c, root: Path, tier: str, mesh: str = "fine") -> dict:
    from rsbench.mode3_simjeb import run_tree

    cmd = [sys.executable, __file__, "--one", json.dumps(asdict(c)), str(root), tier, mesh]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{SRC}"}
    t0 = time.perf_counter()
    try:
        p = run_tree(cmd, TIMEOUT_S, env)
    except subprocess.TimeoutExpired:
        return {**asdict(c), "tier": tier, "status": "timeout", "wall_s": time.perf_counter() - t0}
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line:
        return json.loads(line[4:])
    return {**asdict(c), "tier": tier, "status": "error", "error": (p.stderr or p.stdout)[-600:]}


def summarise(rows: list[dict], split: str, tier: str) -> dict:
    from run_mode3_vs5 import git_head, sha_tree

    walls = sorted(r["wall_s"] for r in rows if r.get("wall_s"))
    ok = [r for r in rows if r["status"] == "success"]
    by: dict[str, int] = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    true_ok = [
        r
        for r in ok
        if (r.get("true_shape_error_max_mm") or 1e9)
        <= {"standard": 0.05, "coarse": 0.1, "engineering": 0.01}.get(tier, 1e9)
    ]
    return {"increment": "P6 Mode 2", "split": split, "tier": tier,
            "code": {"git_head": git_head(), "src_tree_sha256": sha_tree(SRC / "reshape")},
            "n_cases": len(rows), "status_counts": by, "success": len(ok),
            "success_rate": len(ok) / len(rows) if rows else None,
            "success_with_true_error_within_target": len(true_ok),
            "true_shape_error_max_mm_over_successes": max(
                (r.get("true_shape_error_max_mm") or 0 for r in ok), default=None),
            "wall_s_median": walls[len(walls) // 2] if walls else None,
            "wall_s_max": walls[-1] if walls else None,
            "rows_file": f"data/benchmarks/experiments/phase6/mode2_{split}_{tier}.jsonl",
            "cases": [{k: r.get(k) for k in ("case_id", "split", "field", "status", "path",
                                             "wall_s", "true_shape_error_max_mm", "issue_codes")}
                      for r in rows]}  # fmt: skip


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        mesh = sys.argv[5] if len(sys.argv) > 5 else "fine"
        row = {**run_one(json.loads(sys.argv[2]), sys.argv[3], sys.argv[4], mesh), "mesh": mesh}
        print("ROW:" + json.dumps(row, default=str))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["devval", "test"], required=True)
    ap.add_argument("--tier", default="standard")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument(
        "--mesh",
        choices=sorted(MESHES),
        default="fine",
        help="STL tessellation of the deformed part (coarse: 0.1 mm, 0.35 rad)",
    )
    ap.add_argument("--tag", default="", help="suffix of the row file, job folder and manifest")
    ap.add_argument("--only", help="comma-separated case ids to keep")
    a = ap.parse_args()
    from rsbench.manifest import write_manifest
    from run_mode3_bench import _jsonl

    name = (
        f"mode2_{a.split}_{a.tier}"
        + (f"_{a.mesh}" if a.mesh != "fine" else "")
        + (f"_{a.tag}" if a.tag else "")
    )
    path = OUT / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in _jsonl(path)} if path.exists() else set()
    only = set(a.only.split(",")) if a.only else None
    todo = [c for c in _cases(a.split) if c.case_id not in done
            and (only is None or c.case_id in only)]  # fmt: skip
    root = OUT / name
    t_end = time.perf_counter() + 60 * a.budget_min

    def job(c):
        if time.perf_counter() > t_end:
            return
        row = _worker(c, root, a.tier, a.mesh)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(c.case_id, row.get("status"), f"{row.get('wall_s') or 0:.0f}s",
              row.get("true_shape_error_max_mm"), flush=True)  # fmt: skip

    with ThreadPoolExecutor(max(1, min(a.workers, 2))) as ex:
        list(ex.map(job, todo))
    rows = _jsonl(path)
    out = write_manifest(ROOT / "benchmarks" / "manifests" / f"p6_{name}.json",
                         summarise(rows, a.split, a.tier))  # fmt: skip
    print("manifest:", out, f"{len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
