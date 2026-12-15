"""Phase 3 probe runner: topology-preserving B-Rep update on the E8 synthetic cases.

Stages (rows are appended to JSONL under data/benchmarks/experiments/brep_update/results/):

  dev       development parts (two per family), the three E8 assembly configurations
  val       one validation part per family, same configurations (checked after freezing)
  analytic  analytic preservation: primitives, shaft, flange, disk (dev parts only)
  test      the 24 test cases that E8 assembled (run once with the frozen method)

    python research/prototypes/brep_update/run_probe.py --stage dev --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "research" / "prototypes"))

OUT = ROOT / "data" / "benchmarks" / "experiments" / "brep_update" / "results"
CFG = ROOT / "research" / "prototypes" / "morphing" / "tuned_config.json"
PART_ROOTS = [
    ROOT / "data" / "benchmarks" / "synthetic",
    ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "synthetic",
]
FAMILIES = ("bspline_solid", "aerofoil", "shaft", "flange", "disk", "bracket", "cover_plate")
PRIMS = ("prim_box", "prim_cyl_cone", "prim_sph_torus")
# E8 configurations: (edge coupling in the morph, analytic policy)
CONFIGS = (("J", "convert"), ("none", "convert"), ("J", "refit"))


def list_parts() -> list[dict]:
    from rsbench.manifest import split_of

    out = []
    for root in PART_ROOTS:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if (d / "part.step").exists() and d.name.startswith(FAMILIES + PRIMS):
                fam = next(f for f in FAMILIES + PRIMS if d.name.startswith(f))
                out.append(
                    {
                        "id": d.name,
                        "family": fam,
                        "split": split_of(d.name),
                        "path": str(d / "part.step"),
                    }
                )
    return out


def _task(p, group, field, amp, edge, policy, cfg, **extra) -> dict:
    return {
        "group": group,
        "part": p["id"],
        "family": p["family"],
        "split": p["split"],
        "path": p["path"],
        "field": field,
        "amplitude": amp,
        "density": "medium",
        "edge": edge,
        "policy": policy,
        "options": {**cfg, "edge": edge, "analytic": policy},
        **extra,
    }


def dev_tasks(parts, cfg, split="dev") -> list[dict]:
    tasks = []
    for fam in FAMILIES:
        sel = [p for p in parts if p["family"] == fam and p["split"] == split]
        for p in sel[: 2 if split == "dev" else 1]:
            for edge, pol in CONFIGS:
                tasks.append(_task(p, split, "combined", 0.1, edge, pol, cfg, old_assemble=True))
    if split == "dev":  # other fields on four dev parts (stress for seams and periodic faces)
        for fam in ("shaft", "disk", "bracket", "flange"):
            p = [q for q in parts if q["family"] == fam and q["split"] == "dev"][0]
            for fld in ("bending", "torsion", "local_bump"):
                tasks.append(_task(p, "dev_fields", fld, 0.5, "J", "refit", cfg))
    return tasks


def analytic_tasks(parts, cfg) -> list[dict]:
    dev = [p for p in parts if p["split"] == "dev"]
    chosen = []
    for fam in PRIMS:
        chosen += [p for p in dev if p["family"] == fam]
    for fam in ("shaft", "flange", "disk"):
        chosen += [p for p in dev if p["family"] == fam][:2]
    tasks = []
    for p in chosen:
        for fld in ("rigid", "uniform_expansion", "bending", "torsion"):
            tasks.append(_task(p, "analytic", fld, 0.5, "J", "refit", cfg, similarity_path=True))
    return tasks


def test_tasks(cfg) -> list[dict]:
    """The 24 E8 assembly cases, taken verbatim from ``run_e8_synth.test_tasks``."""
    from morphing import run_e8_synth

    parts = run_e8_synth.list_parts()
    tasks = [
        t
        for t in run_e8_synth.test_tasks(parts, cfg, 8)
        if t["group"] == "assembly" and t["split"] == "test"
    ]
    out = []
    for t in tasks:
        t = dict(t)
        t["edge"] = t["options"]["edge"]
        t["policy"] = t["options"]["analytic"]
        t["old_assemble"] = True  # re-run of the E8 method on the same input, for the diagnosis
        out.append(t)
    return out


def run_task(task: dict) -> dict:
    from brep_update.driver import run_update_case
    from brep_update.update import UpdateOptions

    t0 = time.perf_counter()
    row = run_update_case(
        task,
        UpdateOptions(tau=task.get("tau", 0.01), keep_analytic=task["policy"] == "refit"),
        old_assemble=bool(task.get("old_assemble")),
        similarity_path=bool(task.get("similarity_path")),
    )
    row["time_case_s"] = time.perf_counter() - t0
    return row


def _key(r: dict) -> str:
    return json.dumps(
        {k: r.get(k) for k in ("group", "part", "field", "amplitude", "edge", "policy")},
        sort_keys=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "val", "analytic", "test"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    workers = min(args.workers, 4)
    cfg = json.loads(CFG.read_text())
    parts = list_parts()
    if args.stage == "dev":
        tasks = dev_tasks(parts, cfg, "dev")
    elif args.stage == "val":
        tasks = dev_tasks(parts, cfg, "val")
    elif args.stage == "analytic":
        tasks = analytic_tasks(parts, cfg)
    else:
        tasks = test_tasks(cfg)
    if args.limit:
        tasks = tasks[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"p3_{args.stage}{args.tag}.jsonl"
    done = set()
    if out.exists():
        done = {_key(json.loads(ln)) for ln in out.read_text().splitlines()}
    todo = [t for t in tasks if _key(t) not in done]
    print(f"{len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool, out.open("a") as fh:
        for i, row in enumerate(pool.imap_unordered(run_task, todo), 1):
            fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            if i % 5 == 0:
                print(f"{i}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)
    print("done", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
