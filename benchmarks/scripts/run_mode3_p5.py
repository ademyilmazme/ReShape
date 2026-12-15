"""Phase 5 runs on the SimJEB dev subset (P5.0 baseline and later parts).

    python benchmarks/scripts/run_mode3_p5.py --part baseline --tier standard

Same harness as the Phase 4 runs: one worker process per case (``rsbench.mode3_simjeb``, product
timeout 600 s plus a backstop), at most 2 workers, job budget, rows appended to
``data/benchmarks/experiments/phase5/p5_<part>.jsonl`` as they finish, finished case ids are
skipped, a timeout row is never retried. Each row is enriched from the job's ``report.json``
(S4 details, S6 worst entity, floor terms, deciding criterion). ``--part baseline`` also writes
``benchmarks/manifests/p5_baseline.json``. New parts: add a builder to ``PARTS``.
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
from rsbench.manifest import write_manifest  # noqa: E402
from rsbench.mode3_p5 import (  # noqa: E402
    DEV_REFERENCE,
    P5_DEV_SUBSET,
    build_p5_dev_cases,
    subset_description,
)
from rsbench.mode3_simjeb import run_tree  # noqa: E402
from run_mode3_bench import _jsonl  # noqa: E402
from run_mode3_vs5 import git_head, sha_tree  # noqa: E402

OUT = ROOT / "data" / "benchmarks" / "experiments" / "phase5"
MANIFESTS = ROOT / "benchmarks" / "manifests"
SIMJEB_TIMEOUT_S = 600.0
#: last resort around a whole case process (case files, check-nodes up to 300 s, the product run
#: whose own backstop is budget + measured preparation + 60 s): it must not fire before them
OUTER_MARGIN_S = 900.0
TIERS = ("ultra", "high", "engineering", "standard", "coarse")
CRITERIA = ("S1", "S2", "S3", "S4", "S5", "S6")


def _worker(spec, timeout: float, tier: str, module: str, root: Path) -> dict:
    """One case in its own process (as ``run_mode3_bench._worker``); on timeout the whole process
    tree is killed (the product worker is a grandchild)."""
    cmd = [sys.executable, "-m", module, json.dumps(asdict(spec)), str(root), tier]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
    t0 = time.perf_counter()
    try:
        p = run_tree(cmd, timeout, env)
    except subprocess.TimeoutExpired:
        return {**asdict(spec), "case_id": spec.case_id, "status": "timeout",
                "case_wall_s": time.perf_counter() - t0}  # fmt: skip
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line:
        return json.loads(line[4:])
    return {**asdict(spec), "case_id": spec.case_id, "status": "error",
            "error": (p.stderr or p.stdout)[-400:]}  # fmt: skip


def _baseline_tasks(tier: str) -> list[tuple]:
    """(spec, module, timeout_s, tier, root)"""
    cases, _ = build_p5_dev_cases()
    return [(c, "rsbench.mode3_simjeb", SIMJEB_TIMEOUT_S + OUTER_MARGIN_S, tier,
             OUT / f"p5_baseline_{tier}") for c in cases]  # fmt: skip


#: part name -> task builder(tier); later increments register their parts here
PARTS = {"baseline": _baseline_tasks}


def rows_path(part: str) -> Path:
    return OUT / f"p5_{part}.jsonl"


def deciding(row: dict, tier: str) -> tuple[str, list[str]]:
    """The criterion that decides the run (first in the order timeout/crash, floor, S1-S6,
    accuracy) and the list of all failing ones."""
    if row.get("status") == "timeout":
        return "timeout", ["timeout"]
    codes = row.get("all_issue_codes") or []
    if "RESOURCE.TIME_BUDGET" in codes:
        return "timeout", ["timeout"]
    if "RESOURCE.MEMORY_BUDGET" in codes:
        return "memory", ["memory"]
    if row.get("status") == "error" or any(
        c.startswith(("KERNEL.CRASH", "INTERNAL.")) for c in codes
    ):
        return "crash", ["crash"]
    v = row.get("verdicts") or {}
    failing = []
    tol = row.get("tolerance_full") or {}
    if (tol.get("resolvable_tiers") or {}).get(tier) is False:
        failing.append("floor")
    failing += [c for c in CRITERIA if v.get(c) not in (None, "pass")]
    acc = v.get(f"accuracy_{tier}")
    if acc not in (None, "pass"):
        failing.append("accuracy")
    if row.get("run_status") == "success" and not failing:
        return "none", []
    if not failing:
        failing = ["other"]
    return failing[0], failing


def enrich(row: dict, root: Path, tier: str) -> dict:
    """Add the report details the Phase 4 row does not carry."""
    rep_path = root / "cases_simjeb" / row["case_id"] / "job" / "report.json"
    if rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        crit = {c["id"]: c for c in rep["sections"].get("strict_validation", {}).get(
            "criteria", [])}  # fmt: skip
        s6 = (crit.get("S6") or {}).get("details") or {}
        row["s6_worst"] = {"excess_worst_entity": s6.get("excess_worst_entity"),
                           "worst_entities": s6.get("worst_entities"),
                           "result_tolerance_of_worst_mm": s6.get("result_tolerance_of_worst_mm"),
                           "reference_tolerance_of_worst_mm":
                               s6.get("reference_tolerance_of_worst_mm")}  # fmt: skip
        s4 = (crit.get("S4") or {}).get("details") or {}
        ind = s4.get("independent") or {}
        row["s4"] = {"verdict": s4.get("verdict"), "seconds": ind.get("seconds"),
                     "level": ind.get("level"), "reasons": ind.get("reasons"),
                     "margin_mm": ind.get("margin_mm"),
                     "kernel_state": (s4.get("kernel") or {}).get("state")}  # fmt: skip
        tol = rep["tolerance"]
        row["tolerance_full"] = {
            k: tol.get(k)
            for k in ("target_mm", "floor_mm", "floor_terms_mm", "resolvable", "resolvable_tiers")
        }
        row["n_faces_reference"] = rep["sections"].get("reference", {}).get("counts", {}).get(
            "faces")  # fmt: skip
        row["fatal_or_error_issues"] = [
            {"code": i["code"], "message": i["message"][:200]} for i in rep["issues"]
            if i["severity"] in ("error", "fatal")]  # fmt: skip
    row["deciding_criterion"], row["failing_criteria"] = deciding(row, tier)
    return row


def run_part(part: str, tier: str, workers: int, budget_min: float) -> list[dict]:
    path = rows_path(part)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in _jsonl(path)} if path.exists() else set()
    todo = [t for t in PARTS[part](tier) if t[0].case_id not in done]
    t_end = time.perf_counter() + 60 * budget_min
    skipped: list[str] = []
    print(f"{part}/{tier}: {len(todo)} to run, {len(done)} done", flush=True)

    def job(t):
        spec, module, timeout, tier_, root = t
        if time.perf_counter() > t_end:
            skipped.append(spec.case_id)
            return None
        row = _worker(spec, timeout, tier_, module, root)
        row.setdefault("tier", tier_)
        row["part"] = part
        try:
            enrich(row, root, tier_)
        except Exception as exc:  # noqa: BLE001 - enrichment is optional
            row["enrich_error"] = f"{type(exc).__name__}: {exc}"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            spec.case_id,
            tier_,
            row.get("status"),
            row.get("run_status"),
            row.get("deciding_criterion"),
            f"{row.get('cli_wall_s') or row.get('case_wall_s') or 0:.0f}s",
            flush=True,
        )
        return row

    with ThreadPoolExecutor(max(1, min(workers, 2))) as ex:
        list(ex.map(job, todo))
    if skipped:
        print("skipped by budget:", skipped)
    return _jsonl(path)


def _med(vals):
    import numpy as np

    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def case_line(r: dict, tier: str) -> dict:
    v = r.get("verdicts") or {}
    s6 = r.get("s6") or {}
    ho_rel = r.get("heldout_rel_to_umax")
    tr_rel = r.get("train_rel_to_umax")
    plan = r.get("analytic_plan") or {}
    return {
        "case_id": r["case_id"], "model": r.get("model"), "load_case": r.get("load_case"),
        "faces": DEV_REFERENCE[r["model"]][0],
        "reference_max_tolerance_mm": DEV_REFERENCE[r["model"]][1],
        "status": r.get("status"), "run_status": r.get("run_status"),
        "deciding_criterion": deciding(r, tier)[0],
        "failing_criteria": deciding(r, tier)[1],
        "verdicts": {c: v.get(c) for c in CRITERIA},
        "s6_excess_max_mm": s6.get("excess_max_mm"),
        "s6_worst_entity": (r.get("s6_worst") or {}).get("excess_worst_entity"),
        "s4": r.get("s4"),
        "accuracy": {t: v.get(f"accuracy_{t}") for t in TIERS},
        "heldout_misfit_mm": r.get("heldout_misfit_mm"),
        "heldout_pct_of_umax": None if ho_rel is None else 100 * ho_rel,
        "train_misfit_mm": r.get("train_misfit_mm"),
        "train_pct_of_umax": None if tr_rel is None else 100 * tr_rel,
        "u_max_mm": r.get("u_max_mm"),
        "floor_mm": (r.get("tolerance_full") or {}).get("floor_mm"),
        "floor_terms_mm": (r.get("tolerance_full") or {}).get("floor_terms_mm"),
        "floor_resolvable_tiers": (r.get("tolerance_full") or {}).get("resolvable_tiers"),
        "analytic_faces_kept": plan.get("kept"),
        "analytic_faces_total": plan.get("total_analytic_in_reference"),
        "stage_seconds": r.get("stage_seconds"),
        "wall_s": r.get("cli_wall_s") or r.get("case_wall_s"),
        "peak_mib": r.get("peak_working_set_mb"),
        "issue_codes": r.get("all_issue_codes"),
    }  # fmt: skip


def summarise_baseline(rows: list[dict], tier: str, excluded: list[dict]) -> dict:
    lines = [case_line(r, tier) for r in rows]
    causes: dict[str, int] = {}
    for ln in lines:
        k = ln["deciding_criterion"]
        causes[k] = causes.get(k, 0) + 1
    walls = [ln["wall_s"] for ln in lines]
    mems = [ln["peak_mib"] for ln in lines]
    head = git_head()
    return {
        "increment": "P5.0 baseline", "tier": tier, "split": "dev",
        "code": {"git_head": head, "src_tree_sha256": sha_tree(ROOT / "src" / "reshape")},
        "timeout_s": SIMJEB_TIMEOUT_S, "max_workers": 2, "job_budget_min": 45,
        "subset": subset_description(), "excluded_dev_models": excluded,
        "deciding_criterion_rule": "first of: timeout, crash, floor (tier not resolvable), "
                                   "S1..S6 not pass, accuracy at the tier not pass; none = success",
        "failure_causes": dict(sorted(causes.items())),
        "n_cases": len(lines), "n_run_success": sum(r.get("run_status") == "success" for r in rows),
        "wall_s_median": _med(walls), "wall_s_max": max((w or 0 for w in walls), default=None),
        "peak_mib_median": _med(mems), "peak_mib_max": max((m or 0 for m in mems), default=None),
        "rows_file": str(rows_path("baseline").relative_to(ROOT)).replace("\\", "/"),
        "cases": lines,
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=sorted(PARTS), required=True)
    ap.add_argument("--tier", default="standard")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget-min", type=float, default=45.0)
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    if a.summarise_only:
        p = rows_path(a.part)
        rows = _jsonl(p) if p.exists() else []
    else:
        rows = run_part(a.part, a.tier, a.workers, a.budget_min)
    if a.part == "baseline":
        _, excluded = build_p5_dev_cases()
        order = {m: i for i, (m, _) in enumerate(P5_DEV_SUBSET)}
        rows = sorted(rows, key=lambda r: order.get(r.get("model"), 99))
        out = write_manifest(
            MANIFESTS / "p5_baseline.json", summarise_baseline(rows, a.tier, excluded)
        )
        print("manifest:", out)
    print(f"{len(rows)} rows in {rows_path(a.part).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
