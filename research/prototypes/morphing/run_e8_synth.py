"""E8 synthetic: Mode 3 morph against exact analytic fields on generated parts.

Stages (see README):
  dev   - tuning grids on dev parts only
  test  - main sweep and variant comparison on test parts with the chosen configuration
Rows are appended to JSONL files under data/benchmarks/experiments/morphing/results/ so that a
long run can be resumed and summarised by ``summarize_e8.py``.

    python research/prototypes/morphing/run_e8_synth.py --stage dev --workers 4
    python research/prototypes/morphing/run_e8_synth.py --stage test --workers 4 --config tuned.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "research" / "prototypes"))

FAMILIES = ("bspline_solid", "aerofoil", "shaft", "flange", "disk", "bracket", "cover_plate")
DENSITY = {"sparse": (300, 2.0), "medium": (1500, 1.0), "dense": (5000, 0.5)}
OUT = ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results"
PART_ROOTS = [
    ROOT / "data" / "benchmarks" / "synthetic",
    ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "synthetic",
]
_CACHE: dict = {}


def list_parts() -> list[dict]:
    from rsbench.manifest import split_of

    parts = []
    for root in PART_ROOTS:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if (d / "part.step").exists() and d.name.startswith(FAMILIES):
                fam = next(f for f in FAMILIES if d.name.startswith(f))
                parts.append(
                    {
                        "id": d.name,
                        "family": fam,
                        "split": split_of(d.name),
                        "path": str(d / "part.step"),
                    }
                )
    return parts


def _shape(path: str):
    from rsbench.occ_utils import read_step

    if path not in _CACHE:
        _CACHE.clear()
        _CACHE[path] = read_step(path)
    return _CACHE[path]


def run_case(task: dict) -> dict:
    """One morph + evaluation. Never raises: failures become rows with ``error``."""
    from rsbench.metrics.perf import measure

    from morphing.cases import make_field, make_nodes, split_nodes
    from morphing.evaluate import evaluate_synthetic
    from morphing.morph import Options, morph

    row = {k: v for k, v in task.items() if k != "options"}
    row["options"] = task["options"]
    try:
        shape = _shape(task["path"])
        fld = make_field(task["field"], shape, task["amplitude"])
        n_s, defl = DENSITY[task["density"]]
        tmp = OUT.parent / "tmp" / f"nodes_{os.getpid()}.csv"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        X, U = make_nodes(shape, fld, n_s, defl, task.get("seed", 1), tmp)
        tr, ho = split_nodes(len(X), 0.2, task.get("seed", 1))
        opts = replace(Options(), **task["options"])
        res, perf = measure(morph, shape, X[tr], U[tr], opts, trace_python=False)
        ev = evaluate_synthetic(
            shape,
            fld,
            res,
            X[ho],
            eval_lin_mm=task.get("eval_lin", 0.005),
            eval_h_mm=task.get("eval_h", 2.0),
            max_gt=task.get("max_gt", 6000),
        )
        ev["edges"].pop("per_edge_worst", None)
        row.update(
            n_nodes=int(len(X)),
            n_train=int(len(tr)),
            n_holdout=int(len(ho)),
            stats=res.stats,
            timings=res.timings,
            perf=perf.to_dict(),
            metrics=ev,
            face_kinds={k: res.face_kinds().count(k) for k in ("analytic", "nurbs", "none")},
        )
        if task.get("assemble"):
            from morphing.assemble import assemble

            _, rep = assemble(res, task["assemble"])
            rep.pop("validity", None)
            row["assembly"] = rep
    except Exception as exc:  # noqa: BLE001 - report, do not stop the sweep
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["trace"] = traceback.format_exc()[-600:]
    return row


def dev_tasks(parts: list[dict]) -> list[dict]:
    dev = [p for p in parts if p["split"] == "dev"]
    pick = {}
    for p in dev:
        pick.setdefault(p["family"], p)  # first dev part of each family
    chosen = [pick[f] for f in ("aerofoil", "bspline_solid", "flange", "bracket") if f in pick]
    base = {"analytic": "convert", "edge": "none"}
    grids: list[tuple[str, dict]] = []
    for rc, sm in (
        (1e-8, 0.0),
        (1e-4, 0.0),
        (1e-2, 0.0),
        (1e-8, 1e-3),
        (1e-8, 1e-2),
        (1e-8, 1e-1),
        (1e-4, 1e-2),
        (1e-2, 1e-2),
    ):
        grids.append(("tsvd_smooth", {**base, "rcond": rc, "smooth": sm}))
    for ref, rho in (("none", 3.0), ("density", 2.0), ("density", 4.0), ("density", 8.0)):
        grids.append(("refine", {**base, "smooth": 1e-2, "refine": ref, "rho": rho}))
    grids.append(("refine", {**base, "smooth": 1e-2, "refine": "fixed", "fixed_spans": 12}))
    grids.append(("edge", {**base, "smooth": 1e-2, "edge": "none"}))
    grids.append(("edge", {**base, "smooth": 1e-2, "edge": "S"}))
    for l0, l1 in ((10.0, 1.0), (100.0, 10.0), (1000.0, 100.0)):
        grids.append(("edge", {**base, "smooth": 1e-2, "edge": "J", "lam0": l0, "lam1": l1}))
    # final candidate (after the grids above; S re-run after the partial-edge fix)
    final = {**base, "smooth": 1e-1, "rho": 4.0, "edge": "J", "lam0": 10.0, "lam1": 1.0}
    grids.append(("final", final))
    grids.append(("final", {**final, "edge": "S"}))
    grids.append(("final", {**final, "edge": "none"}))
    for tau in (0.001, 0.02, 0.1):
        grids.append(
            ("tau_rec", {"analytic": "refit", "edge": "J", "smooth": 1e-2, "tau_rec": tau})
        )
    tasks = []
    for gname, o in grids:
        for p in chosen:
            for fld in ("bending", "combined"):
                tasks.append(
                    {
                        "stage": "dev",
                        "group": gname,
                        "part": p["id"],
                        "family": p["family"],
                        "split": p["split"],
                        "path": p["path"],
                        "field": fld,
                        "amplitude": 0.5,
                        "density": "medium",
                        "options": o,
                        "eval_lin": 0.01,
                        "eval_h": 3.0,
                        "max_gt": 3000,
                    }
                )
    return tasks


def test_tasks(parts: list[dict], cfg: dict, max_parts: int) -> list[dict]:
    """Test parts (primary) and one val part per family (secondary, never used for tuning)."""
    test = [p for p in parts if p["split"] == "test"][:max_parts]
    val = []
    for fam in FAMILIES:
        v = [p for p in parts if p["split"] == "val" and p["family"] == fam]
        if v:
            val.append(v[0])
    fields = (
        "rigid",
        "uniform_expansion",
        "axial_elongation",
        "bending",
        "torsion",
        "radial_nonuniform",
        "local_bump",
        "combined",
    )
    ev = {"eval_lin": 0.005, "eval_h": 3.0, "max_gt": 4000}
    tasks = []

    def add(p, group, fld, amp, options, density="medium", **extra):
        tasks.append(
            {
                "stage": "test",
                "part": p["id"],
                "family": p["family"],
                "split": p["split"],
                "path": p["path"],
                **ev,
                "group": group,
                "field": fld,
                "amplitude": amp,
                "density": density,
                "options": options,
                **extra,
            }
        )

    for i, p in enumerate(test):  # main sweep with the tuned configuration
        for fld in fields:
            for amp in (0.01, 0.5, 2.0) if i < 4 else (0.5,):
                add(p, "main", fld, amp, cfg)
    for p in val:
        for fld in ("bending", "torsion", "local_bump", "combined"):
            add(p, "main", fld, 0.5, cfg)
    for i, p in enumerate(test[:6]):  # edge variants x analytic policy
        for fld in ("bending", "torsion") if i < 4 else ("combined",):
            for edge in ("none", "S", "J"):
                for pol in ("refit", "convert"):
                    add(p, "variants", fld, 0.5, {**cfg, "edge": edge, "analytic": pol})
    for p in val:
        for edge, pol in (("none", "convert"), ("J", "convert"), ("J", "refit")):
            add(p, "variants", "combined", 0.5, {**cfg, "edge": edge, "analytic": pol})
    for p in test[:4]:  # node density
        for dens in ("sparse", "medium", "dense"):
            add(p, "density", "bending", 0.5, cfg, dens)
    for p in test:  # B-Rep assembly attempt (face rebuild + sewing)
        for pol, edge in (("convert", "J"), ("convert", "none"), ("refit", "J")):
            add(
                p,
                "assembly",
                "combined",
                0.1,
                {**cfg, "edge": edge, "analytic": pol},
                assemble=0.01,
            )
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "test"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config", type=Path, default=None, help="JSON of Options for the test stage")
    ap.add_argument("--max-parts", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N tasks")
    args = ap.parse_args()
    parts = list_parts()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        tasks = dev_tasks(parts)
    else:
        cfg = json.loads(args.config.read_text()) if args.config else {}
        tasks = test_tasks(parts, cfg, args.max_parts)
    if args.limit:
        tasks = tasks[: args.limit]
    out = OUT / f"e8_synth_{args.stage}.jsonl"
    done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            r = json.loads(ln)
            done.add(
                json.dumps(
                    {
                        k: r[k]
                        for k in ("group", "part", "field", "amplitude", "density", "options")
                    },
                    sort_keys=True,
                )
            )
    todo = [
        t
        for t in tasks
        if json.dumps(
            {k: t[k] for k in ("group", "part", "field", "amplitude", "density", "options")},
            sort_keys=True,
        )
        not in done
    ]
    print(f"{len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as fh:
        for i, row in enumerate(pool.imap_unordered(run_case, todo), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 10 == 0:
                print(f"{i}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)
    print("done", time.perf_counter() - t0)
    return 0


_ = asdict

if __name__ == "__main__":
    raise SystemExit(main())
