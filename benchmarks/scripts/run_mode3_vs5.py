"""VS5 runs: SimJEB diagnostic, the Phase 2/3 held-out inputs and the one-time test split.

    python benchmarks/scripts/run_mode3_vs5.py --part diag      # val 280/290 x {default, preserve}
    python benchmarks/scripts/run_mode3_vs5.py --part verify    # val 121 and 183 after the fixes
    python benchmarks/scripts/run_mode3_vs5.py --part heldout   # 8 inputs x {default, preserve}
    python benchmarks/scripts/run_mode3_vs5.py --part test      # stages 1-8 + SimJEB test split

Same harness as VS1-VS4 (one worker process per case, hard timeout, rows appended to JSONL as
they finish, finished case ids are skipped, at most 2 workers, job budget). ``--part test`` also
writes ``benchmarks/manifests/p4_vs5_test_results.json``. Run each part once; the test split is
never re-run with changed code (the frozen source tree is recorded in the manifest).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsbench.manifest import write_manifest  # noqa: E402
from rsbench.mode3_simjeb import SJCase, build_simjeb_test_cases  # noqa: E402
from rsbench.mode3_vs5 import (  # noqa: E402
    STAGE_NAMES,
    build_heldout24_cases,
    build_test_cases,
    simjeb_diag_cases,
)
from run_mode3_bench import OUT, _jsonl, _worker  # noqa: E402

MANIFEST_TEST = ROOT / "benchmarks" / "manifests" / "p4_vs5_test_results.json"
FREEZE = ROOT / "benchmarks" / "manifests" / "p4_vs5_freeze.json"
ROWS = {
    "diag": OUT / "mode3_vs5_diag.jsonl",
    "verify": OUT / "mode3_vs5_verify.jsonl",
    "heldout": OUT / "mode3_vs5_heldout.jsonl",
    "test": OUT / "mode3_vs5_test.jsonl",
}
SYNTH_TIMEOUT_S, SIMJEB_TIMEOUT_S = 300.0, 600.0


def _tasks(part: str) -> list[tuple]:
    """(spec, module, timeout_s, tier, root)"""
    if part == "diag":
        return [(c, "rsbench.mode3_simjeb", SIMJEB_TIMEOUT_S + 120, "engineering",
                 OUT / "vs5_diag") for c in simjeb_diag_cases()]  # fmt: skip
    if part == "verify":
        return [(SJCase(f"simjeb_{m}__{lc}", m, lc, "val"), "rsbench.mode3_simjeb",
                 SIMJEB_TIMEOUT_S + 120, "engineering", OUT / "vs5_verify")
                for m, lc in (("183", "ver"), ("121", "ver"))]  # fmt: skip
    if part == "heldout":
        return [(c, "rsbench.mode3_vs2", SYNTH_TIMEOUT_S, "engineering", OUT / "vs5_heldout")
                for c in build_heldout24_cases()]  # fmt: skip
    aff, non = build_test_cases()
    root = OUT / "vs5_test"
    tasks = [(c, "rsbench.mode3_bench", SYNTH_TIMEOUT_S, "engineering", root) for c in aff]
    tasks += [(c, "rsbench.mode3_vs2", SYNTH_TIMEOUT_S, "engineering", root) for c in non]
    sj, _ = build_simjeb_test_cases()
    for tier, suffix in (("engineering", ""), ("coarse", "@coarse")):
        tasks += [(replace(c, case_id=c.case_id + suffix), "rsbench.mode3_simjeb",
                   SIMJEB_TIMEOUT_S + 120, tier, root) for c in sj]  # fmt: skip
    return tasks


def run_part(part: str, workers: int, budget_min: float) -> list[dict]:
    rows_path = ROWS[part]
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in _jsonl(rows_path)} if rows_path.exists() else set()
    todo = [t for t in _tasks(part) if t[0].case_id not in done]
    t_end = time.perf_counter() + 60 * budget_min
    skipped: list[str] = []
    print(f"{part}: {len(todo)} to run, {len(done)} done", flush=True)

    def job(t):
        spec, module, timeout, tier, root = t
        if time.perf_counter() > t_end:
            skipped.append(spec.case_id)
            return None
        row = _worker(spec, timeout, tier, module, root)
        row.setdefault("tier", tier)
        row["part"] = part
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            spec.case_id,
            tier,
            row.get("status"),
            row.get("run_status"),
            f"{row.get('cli_wall_s') or row.get('case_wall_s') or 0:.0f}s",
            flush=True,
        )
        return row

    with ThreadPoolExecutor(max(1, min(workers, 2))) as ex:
        list(ex.map(job, todo))
    if skipped:
        print("skipped by budget:", skipped)
    return _jsonl(rows_path)


def _pct(vals, q):
    import numpy as np

    vals = [v for v in vals if v is not None]
    return float(np.percentile(vals, q)) if vals else None


def summarise_test(rows: list[dict], excluded: list[dict], skipped: list[str]) -> dict:
    """Per stage: counts, run status, criteria, analytic faces, runtime, memory."""
    out: dict = {
        "split": "test",
        "evaluated_once": True,
        "timeouts_s": {"synthetic": SYNTH_TIMEOUT_S, "simjeb": SIMJEB_TIMEOUT_S},
        "job_budget_min": 60, "max_workers": 2,
        "stages": STAGE_NAMES | {"s9_simjeb": "9 SimJEB test split (valid STEP only), 1 load case"},
        "simjeb_excluded": excluded,
        "n_skipped_by_budget": len(skipped), "skipped": skipped,
        "rows_file": str(ROWS["test"].relative_to(ROOT)).replace("\\", "/"),
    }  # fmt: skip
    by_stage: dict[str, list[dict]] = {}
    for r in rows:
        key = (
            "s9_simjeb"
            if r.get("group") == "simjeb"
            else (
                "s1_rigid"
                if r.get("motion") == "rigid"
                else "s2_scaling"
                if r.get("motion") in ("expansion", "contraction")
                else r.get("group")
            )
        )
        r["_stage"] = key
        by_stage.setdefault(key, []).append(r)
    per_stage = {}
    for key, rs in sorted(by_stage.items()):
        crit = {}
        for cid in ("S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip", "accuracy_target"):
            vals = [r.get("verdicts", {}).get(cid) for r in rs if r.get("verdicts")]
            crit[cid] = {v: vals.count(v) for v in sorted(set(map(str, vals)))}
        tiers = {}
        for t in ("ultra", "high", "engineering", "standard", "coarse"):
            vals = [(r.get("verdicts") or {}).get(f"accuracy_{t}") for r in rs if r.get("verdicts")]
            tiers[t] = {v: vals.count(v) for v in sorted(set(map(str, vals)))}
        kept = [(r.get("analytic_plan") or {}) for r in rs if r.get("analytic_plan")]
        per_stage[key] = {
            "n_cases": len(rs),
            "n_timeout": sum(r.get("status") == "timeout" for r in rs),
            "n_error": sum(r.get("status") == "error" for r in rs),
            "run_status": {s: sum(r.get("run_status") == s for r in rs)
                           for s in sorted({str(r.get("run_status")) for r in rs})},
            "criteria": crit, "accuracy_by_tier": tiers,
            "analytic_faces_kept": sum(k.get("kept", 0) for k in kept),
            "analytic_faces_reference": sum(k.get("total_analytic_in_reference", 0) for k in kept),
            "runtime_s_median": _pct([r.get("cli_wall_s") for r in rs], 50),
            "runtime_s_max": max((r.get("cli_wall_s") or 0 for r in rs), default=None),
            "peak_working_set_mb_max": max((r.get("peak_working_set_mb") or 0 for r in rs),
                                           default=None),
        }  # fmt: skip
    out["per_stage"] = per_stage
    out["rows"] = [{k: r.get(k) for k in (
        "case_id", "_stage", "split", "family", "field", "motion", "model", "load_case", "tier",
        "run_status", "status", "verdicts", "issue_codes", "error_codes", "tolerance", "s6",
        "cli_wall_s", "peak_working_set_mb", "product_misfit_train_mm", "product_misfit_heldout_mm",
        "heldout_misfit_mm", "heldout_rel_to_umax", "train_misfit_mm", "u_max_mm",
        "analytic_plan", "edge_curve_dev_max_mm", "tier_verdicts", "combined_max_error_mm",
        "independent_distance", "n_nodes")} | {
        "evaluation": {k: v for k, v in (r.get("evaluation") or {}).items()
                       if k not in ("gt_to_pred", "correspondence", "correspondence_analytic")},
        "gt_to_pred_lower_mm": ((r.get("evaluation") or {}).get("gt_to_pred") or {})
        .get("lower_mm"),
        "correspondence_max_mm": ((r.get("evaluation") or {}).get("correspondence") or {})
        .get("max_mm"),
    } for r in rows]  # fmt: skip
    return out


def sha_tree(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).replace("\\", "/").encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def git_head() -> dict:
    """HEAD commit read from ``.git`` or a worktree's link file (no git process is run). An error
    is recorded by its type only, so no local path reaches a committed manifest."""
    git = ROOT / ".git"
    try:
        if git.is_file():  # a worktree: "gitdir: <repository>/.git/worktrees/<name>"
            git = Path(git.read_text(encoding="utf-8").split(":", 1)[1].strip())
        common = git
        if (git / "commondir").is_file():
            common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(None, 1)[1]
            f = common / ref
            if f.is_file():
                return {"ref": ref, "commit": f.read_text(encoding="utf-8").strip()}
            packed = common / "packed-refs"
            for line in packed.read_text(encoding="utf-8").splitlines() if packed.is_file() else []:
                if line.endswith(" " + ref):
                    return {"ref": ref, "commit": line.split()[0]}
            return {"ref": ref, "commit": None}
        return {"ref": "detached", "commit": head}
    except (OSError, IndexError) as exc:
        return {"ref": None, "commit": None, "error": type(exc).__name__}


def freeze_record() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from reshape.core.config import Mode3Options

    opts = Mode3Options()
    return {
        "frozen_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": git_head(),
        "git_note": "HEAD is the last commit (VS4); the VS5 changes are not committed, so the "
                    "source-tree hash below is the authoritative identification of the code",
        "default_options_sha256": opts.fingerprint(),
        "default_options": opts.to_dict(),
        "src_tree_sha256": sha_tree(ROOT / "src" / "reshape"),
        "src_files": len(list((ROOT / "src" / "reshape").rglob("*.py"))),
        "rule": "no change in src/ after this record; bugs found by the test runs are reported, "
                "not fixed and re-run",
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=sorted(ROWS), required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="write the freeze record and exit")
    a = ap.parse_args()
    if a.freeze:
        if FREEZE.exists():
            print("freeze record exists:", FREEZE)
            return 1
        write_manifest(FREEZE, freeze_record())
        print("written", FREEZE)
        return 0
    if a.part != "diag" and a.part != "verify":
        if not FREEZE.exists():
            print("test and held-out runs need the freeze record (--freeze) first")
            return 1
    if a.summarise_only:
        rows = _jsonl(ROWS[a.part]) if ROWS[a.part].exists() else []
    else:
        rows = run_part(a.part, a.workers, a.budget_min)
    if a.part == "test":
        _, excluded = build_simjeb_test_cases()
        aff, non = build_test_cases()
        planned = {t[0].case_id for t in _tasks("test")}
        skipped = sorted(planned - {r["case_id"] for r in rows})
        summary = summarise_test(rows, excluded, skipped)
        frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
        now = sha_tree(ROOT / "src" / "reshape")
        summary["freeze"] = frozen | {
            "src_tree_sha256_after_runs": now,
            "src_unchanged_during_runs": now == frozen["src_tree_sha256"],
        }
        write_manifest(MANIFEST_TEST, summary)
        print("manifest:", MANIFEST_TEST)
        del aff, non
    print(f"{len(rows)} rows in {ROWS[a.part].name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
