"""Phase 5 runs on the SimJEB dev subset (P5.0 baseline and later parts).

    python benchmarks/scripts/run_mode3_p5.py --part baseline --tier standard

Same harness as the Phase 4 runs: one worker process per case (``rsbench.mode3_simjeb``, product
timeout 600 s plus a backstop), at most 2 workers, job budget, rows appended to
``data/benchmarks/experiments/phase5/p5_<part>.jsonl`` as they finish, finished case ids are
skipped, a timeout row is never retried. Each row is enriched from the job's ``report.json``
(S4 details, S6 worst entity, floor terms, deciding criterion). ``--part baseline`` also writes
``benchmarks/manifests/p5_baseline.json``. New parts: add a builder to ``PARTS``.

``--tag NAME`` runs a part's cases under another name (rows ``NAME.jsonl``, job directories
``NAME_<tier>``, manifest ``NAME.json`` for the ``p5_1`` parts) and ``--only A,B`` keeps the cases
whose case id or model id is listed, so an increment can re-run cases without editing this file:

    python benchmarks/scripts/run_mode3_p5.py --part p5_1 --tag p5_2_dev --only 459,417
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
    build_p5_final_cases,
    subset_description,
)
from rsbench.mode3_simjeb import run_tree  # noqa: E402
from run_mode3_bench import _jsonl  # noqa: E402
from run_mode3_vs5 import git_head, sha_tree  # noqa: E402

OUT = (
    Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data")))
    / "benchmarks"
    / "experiments"
    / "phase5"
)
MANIFESTS = ROOT / "benchmarks" / "manifests"
SIMJEB_TIMEOUT_S = 600.0
#: last resort around a whole case process (case files, check-nodes up to 300 s, the product run
#: whose own backstop is budget + measured preparation + 60 s): it must not fire before them
OUTER_MARGIN_S = 900.0
TIERS = ("ultra", "high", "engineering", "standard", "coarse")
ALL_CASES = False  # R7 (``--all-cases``): a non-standard tier runs every case, not only failures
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


def _p5_1_tasks(tier: str) -> list[tuple]:
    """P5.1: the same 12 dev cases with S4 relative to the reference (decision D2)."""
    cases, _ = build_p5_dev_cases()
    return [(c, "rsbench.mode3_simjeb", SIMJEB_TIMEOUT_S + OUTER_MARGIN_S, tier,
             OUT / f"p5_1_{tier}") for c in cases]  # fmt: skip


def _p5_1_rtfix_tasks(tier: str) -> list[tuple]:
    """P5.1 follow-up, run again after two fixes: the ``p5_1`` cases whose round-trip S4 fell
    back to the absolute check (entity-order guard by face boxes, now the topology signature)
    or that hit the memory budget or exceeded 2 GiB in ``strict_validation`` (sample pairs now
    counted before they are materialised)."""
    rows = _jsonl(rows_path("p5_1")) if rows_path("p5_1").exists() else []
    ids = {r["case_id"] for r in rows
           if (r.get("s4_roundtrip") or {}).get("semantics") == "absolute"
           or r.get("deciding_criterion") == "memory"
           or ((r.get("stage_peaks_mib") or {}).get("strict_validation") or 0) > 2048}  # fmt: skip
    cases, _ = build_p5_dev_cases()
    return [(c, "rsbench.mode3_simjeb", SIMJEB_TIMEOUT_S + OUTER_MARGIN_S, tier,
             OUT / f"p5_1_rtfix_{tier}") for c in cases if c.case_id in ids]  # fmt: skip


#: P5.1 synthetic regression: Phase 4 dev/val cases whose (absolute) S4 was ``clear``
P5_1_SYNTH = (
    "disk_002_s178727751__bending_0.1", "disk_001_s2080721508__combined_0.1_diag",
    "aerofoil_000_s811637165__bending_0.1", "aerofoil_000_s811637165__combined_0.1",
    "aerofoil_002_s1958856511__bending_0.1", "aerofoil_002_s1958856511__local_bump_0.1",
    "bspline_solid_000_s683876943__bending_0.1", "bspline_solid_002_s638029417__combined_0.1",
    "bracket_000_s1665945485__bending_0.1", "bracket_000_s1665945485__torsion_0.1",
    "bracket_000_s1665945485__local_bump_0.1", "bracket_000_s1665945485__combined_0.1",
    "bracket_001_s882844033__bending_0.1", "block_fillets_000_s735243550__combined_0.1",
    "block_features_000_s1673683666__bending_0.1", "flange_000_s721875753__torsion_0.1",
    "cover_plate_000_s1210806410__torsion_0.1", "shaft_001_s1526791694__bending_0.1",
)  # fmt: skip


def _p5_1_synth_tasks(tier: str) -> list[tuple]:
    from rsbench.mode3_vs2 import build_vs3_cases, build_vs4_cases

    by_id = {c.case_id: c for c in build_vs3_cases() + build_vs4_cases()}
    return [(by_id[i], "rsbench.mode3_vs2", 400.0, tier, OUT / f"p5_1_synth_{tier}")
            for i in P5_1_SYNTH]  # fmt: skip


def _final_tasks(split: str):
    """P5.5: all cases of a split at ``standard``; at another tier only the cases that did not
    succeed at ``standard`` (a standard success meets the coarser tiers as well)."""

    def tasks(tier: str) -> list[tuple]:
        cases = build_p5_final_cases(split)
        if tier != "standard" and not ALL_CASES:
            std = rows_path(f"final_{split}")
            ok = {r["case_id"] for r in (_jsonl(std) if std.exists() else [])
                  if r.get("run_status") == "success"}  # fmt: skip
            cases = [c for c in cases if c.case_id not in ok]
        return [(c, "rsbench.mode3_simjeb", SIMJEB_TIMEOUT_S + OUTER_MARGIN_S, tier,
                 OUT / f"p5_final_{split}_{tier}") for c in cases]  # fmt: skip

    return tasks


def summarise_final() -> dict:
    """P5.5 acceptance numbers over the final rows (dev, val, test; standard and coarse)."""
    out: dict = {"increment": "P5.5 final runs", "code": {"git_head": git_head(),
                 "src_tree_sha256": sha_tree(ROOT / "src" / "reshape")}, "splits": {}}  # fmt: skip
    for split in ("dev", "val", "test"):
        std = {r["case_id"]: r for r in _jsonl(rows_path(f"final_{split}"))} \
            if rows_path(f"final_{split}").exists() else {}  # fmt: skip
        crs_p = rows_path(f"p5_final_{split}_coarse")
        crs = {r["case_id"]: r for r in _jsonl(crs_p)} if crs_p.exists() else {}
        if not std:
            continue
        lines = []
        for cid, r in sorted(std.items()):
            c = crs.get(cid)
            dec_s = deciding(r, "standard")[0]
            dec_c = deciding(c, "coarse")[0] if c else ("none" if dec_s == "none" else None)
            lines.append({
                "case_id": cid, "model": r.get("model"), "status_standard": r.get("run_status"),
                "deciding_standard": dec_s,
                "status_coarse": "success" if dec_s == "none" else (c or {}).get("run_status"),
                "deciding_coarse": dec_c,
                "wall_s": [x for x in (r.get("cli_wall_s"), (c or {}).get("cli_wall_s")) if x],
                "peak_mib": max(x.get("peak_working_set_mb") or 0 for x in (r, c or {})),
                "node_floor": ((r.get("tolerance_full") or {}).get("node_floor") or {}).get(
                    "n_nodes_unresolvable"),
            })  # fmt: skip
        walls = sorted(w for ln in lines for w in ln["wall_s"])

        def rate(key: str, lines=lines) -> dict:
            judged = [ln for ln in lines if ln[f"deciding_{key}"] != "floor"]
            ok = sum(ln[f"deciding_{key}"] == "none" for ln in lines)
            return {"success": ok, "n": len(lines), "n_excluding_floor": len(judged),
                    "rate_excluding_floor": ok / len(judged) if judged else None}  # fmt: skip

        causes: dict = {}
        for ln in lines:
            k = ln["deciding_coarse"] or "not run"
            causes[k] = causes.get(k, 0) + 1
        out["splits"][split] = {
            "standard_0.05": rate("standard"), "coarse_0.10": rate("coarse"),
            "deciding_at_coarse": dict(sorted(causes.items())),
            "wall_s_median": walls[len(walls) // 2] if walls else None,
            "wall_s_max": walls[-1] if walls else None,
            "peak_mib_max": max((ln["peak_mib"] for ln in lines), default=None),
            "cases": lines,
        }  # fmt: skip
    return out


#: part name -> task builder(tier); later increments register their parts here
PARTS = {"baseline": _baseline_tasks, "p5_1": _p5_1_tasks, "p5_1_synth": _p5_1_synth_tasks,
         "p5_1_rtfix": _p5_1_rtfix_tasks, "final_dev": _final_tasks("dev"),
         "final_val": _final_tasks("val"), "final_test": _final_tasks("test")}  # fmt: skip


def rows_path(part: str) -> Path:
    return OUT / (f"{part}.jsonl" if part.startswith("p5_") else f"p5_{part}.jsonl")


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
    if "RESOURCE.VALIDATION_BUDGET" in codes:  # report 29: geometry kept, checks unfinished
        return "validation_budget", ["validation_budget"]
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


def s4_summary(s4: dict) -> dict:
    """S4 details of a report criterion (absolute independent check or P5.1 relative)."""
    rel = s4.get("relative")
    if rel is None:
        ind = s4.get("independent") or {}
        return {"verdict": s4.get("verdict"), "semantics": "absolute",
                "seconds": ind.get("seconds"), "level": ind.get("level"),
                "reasons": ind.get("reasons"), "margin_mm": ind.get("margin_mm"),
                "kernel_state": (s4.get("kernel") or {}).get("state")}  # fmt: skip
    fb = rel.get("fallback") or {}
    ref = rel.get("reference") or {}
    return {"verdict": s4.get("verdict"), "semantics": "relative",
            "seconds": rel.get("seconds"), "seconds_split": rel.get("seconds_split"),
            "basis_counts": rel.get("basis_counts"),
            "non_adjacent_pairs": rel.get("non_adjacent_pairs"),
            "adjacent_pairs": {k: (rel.get("adjacent_pairs") or {}).get(k)
                               for k in ("total", "clear", "undecided", "reasons",
                                         "contact_band_max_mm")},
            "faces": rel.get("faces"),
            "reference_contacts": ref.get("contacts"),
            "n_reference_contacts": ref.get("n_contacts"),
            "reference_sample_points": ref.get("n_sample_points"),
            "delta_max_mm": (rel.get("motion") or {}).get("delta_max_mm"),
            "lipschitz_max": (rel.get("motion") or {}).get("lipschitz_max"),
            "motion_exact_estimated": [(rel.get("motion") or {}).get("n_exact"),
                                       (rel.get("motion") or {}).get("n_estimated")],
            "fallback": {k: fb.get(k) for k in ("verdict", "level", "seconds", "n_faces_checked",
                                                "n_pairs_checked", "n_points", "reasons")},
            "witnesses": rel.get("witnesses"), "reasons": rel.get("reasons"),
            "similarity": rel.get("how")}  # fmt: skip


def enrich(row: dict, root: Path, tier: str) -> dict:
    """Add the report details the Phase 4 row does not carry."""
    rep_path = root / "cases_simjeb" / row["case_id"] / "job" / "report.json"
    if not rep_path.is_file():
        rep_path = root / "cases_vs2" / row["case_id"] / "job" / "report.json"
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
        row["s4"] = s4_summary((crit.get("S4") or {}).get("details") or {})
        rt = rep["sections"].get("roundtrip") or {}
        rt_s4 = next((c for c in (rt.get("strict_S1_S5") or {}).get("criteria", [])
                      if c["id"] == "S4"), None)  # fmt: skip
        row["s4_roundtrip"] = s4_summary(rt_s4["details"]) if rt_s4 else None
        row["stage_peaks_mib"] = {st["name"]: st.get("peak_working_set_bytes", 0) / 2**20
                                  for st in rep.get("stages", [])}  # fmt: skip
        row["stage_seconds_full"] = {st["name"]: st["seconds"] for st in rep.get("stages", [])}
        row["peak_working_set_mb"] = row.get("peak_working_set_mb") or (
            rep.get("peak_working_set_bytes", 0) / 2**20
        )
        row["run_status"] = row.get("run_status") or rep.get("status")
        row["verdicts"] = row.get("verdicts") or rep.get("verdicts")
        row["all_issue_codes"] = row.get("all_issue_codes") or sorted(
            {i["code"] for i in rep["issues"]}
        )
        tol = rep["tolerance"]
        row["tolerance_full"] = {
            k: tol.get(k)
            for k in ("target_mm", "floor_mm", "floor_terms_mm", "resolvable", "resolvable_tiers")
        }
        row["n_faces_reference"] = (rep["sections"].get("reference", {}).get("counts") or {}).get(
            "faces")  # fmt: skip
        row["fatal_or_error_issues"] = [
            {"code": i["code"], "message": i["message"][:200]} for i in rep["issues"]
            if i["severity"] in ("error", "fatal")]  # fmt: skip
    row["deciding_criterion"], row["failing_criteria"] = deciding(row, tier)
    return row


def _selected(spec, only: set[str] | None) -> bool:
    return only is None or spec.case_id in only or str(getattr(spec, "model", "")) in only


def run_part(
    part: str,
    tier: str,
    workers: int,
    budget_min: float,
    *,
    tag: str | None = None,
    only: set[str] | None = None,
) -> list[dict]:
    name = tag or part
    path = rows_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in _jsonl(path)} if path.exists() else set()
    todo = [t for t in PARTS[part](tier) if t[0].case_id not in done and _selected(t[0], only)]
    if tag:  # own job directories
        todo = [(*t[:4], OUT / f"{tag}_{t[3]}") for t in todo]
    t_end = time.perf_counter() + 60 * budget_min
    skipped: list[str] = []
    print(f"{name}/{tier}: {len(todo)} to run, {len(done)} done", flush=True)

    def job(t):
        spec, module, timeout, tier_, root = t
        if time.perf_counter() > t_end:
            skipped.append(spec.case_id)
            return None
        row = _worker(spec, timeout, tier_, module, root)
        row.setdefault("tier", tier_)
        row["part"] = name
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


def p5_1_line(r: dict, tier: str) -> dict:
    s4 = r.get("s4") or {}
    rt = r.get("s4_roundtrip") or {}
    peaks = r.get("stage_peaks_mib") or {}
    secs = r.get("stage_seconds_full") or {}
    return {
        "case_id": r["case_id"], "model": r.get("model"),
        "faces": DEV_REFERENCE[r["model"]][0] if r.get("model") in DEV_REFERENCE else None,
        "status": r.get("status"), "run_status": r.get("run_status"),
        "deciding_criterion": deciding(r, tier)[0], "failing_criteria": deciding(r, tier)[1],
        "verdicts": {c: (r.get("verdicts") or {}).get(c) for c in CRITERIA},
        "accuracy_tier": (r.get("verdicts") or {}).get(f"accuracy_{tier}"),
        "s4_verdict": s4.get("verdict"), "s4_semantics": s4.get("semantics"),
        "s4_basis_counts": s4.get("basis_counts"), "s4_seconds": s4.get("seconds"),
        "s4_seconds_split": s4.get("seconds_split"),
        "s4_n_reference_contacts": s4.get("n_reference_contacts"),
        "s4_reference_contacts": (s4.get("reference_contacts") or [])[:10],
        "s4_fallback": s4.get("fallback"), "s4_reasons": s4.get("reasons"),
        "s4_witnesses": s4.get("witnesses"),
        "s4_adjacent": s4.get("adjacent_pairs"), "s4_faces": s4.get("faces"),
        "s4_non_adjacent": s4.get("non_adjacent_pairs"),
        "s4_delta_max_mm": s4.get("delta_max_mm"), "s4_lipschitz_max": s4.get("lipschitz_max"),
        "s4_roundtrip_verdict": rt.get("verdict"), "s4_roundtrip_seconds": rt.get("seconds"),
        "s4_roundtrip_basis_counts": rt.get("basis_counts"),
        "strict_validation_s": secs.get("strict_validation"),
        "strict_validation_peak_mib": peaks.get("strict_validation"),
        "export_s": secs.get("export"), "wall_s": r.get("cli_wall_s") or r.get("case_wall_s"),
        "peak_mib": r.get("peak_working_set_mb"),
        "s6_excess_max_mm": (r.get("s6") or {}).get("excess_max_mm"),
    }  # fmt: skip


def summarise_p5_1(
    rows: list[dict], tier: str, part: str, name: str | None = None, only=None
) -> dict:
    name = name or part
    lines = [p5_1_line(r, tier) for r in rows]
    causes: dict[str, int] = {}
    s4v: dict[str, int] = {}
    for ln in lines:
        causes[ln["deciding_criterion"]] = causes.get(ln["deciding_criterion"], 0) + 1
        s4v[str(ln["s4_verdict"])] = s4v.get(str(ln["s4_verdict"]), 0) + 1
    return {
        "increment": "P5.1 relative S4 (decision D2)" if name == part else name,
        "part": part, "tag": None if name == part else name, "only": sorted(only) if only else None,
        "tier": tier,
        "code": {"git_head": git_head(), "src_tree_sha256": sha_tree(ROOT / "src" / "reshape")},
        "timeout_s": SIMJEB_TIMEOUT_S if part != "p5_1_synth" else 400.0, "max_workers": 2,
        "deciding_criterion_rule": "first of: timeout, crash, floor (tier not resolvable), "
                                   "S1..S6 not pass, accuracy at the tier not pass; none = success",
        "failure_causes": dict(sorted(causes.items())), "s4_verdicts": dict(sorted(s4v.items())),
        "n_cases": len(lines), "n_run_success": sum(r.get("run_status") == "success" for r in rows),
        "s4_seconds_max": max((ln["s4_seconds"] or 0 for ln in lines), default=None),
        "strict_validation_peak_mib_max": max((ln["strict_validation_peak_mib"] or 0
                                               for ln in lines), default=None),
        "rows_file": str(rows_path(name).relative_to(ROOT)).replace("\\", "/"),
        "selection": (None if part != "p5_1_synth" else
                      "Phase 4 dev/val cases (mode3_vs3/vs4 builders) whose absolute S4 was "
                      "clear in data/benchmarks/experiments/phase4/mode3_vs*.jsonl; tier "
                      "engineering as in Phase 4"),
        "cases": lines,
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=sorted(PARTS))
    ap.add_argument("--summarise-final", action="store_true", help="write p5_final.json")
    ap.add_argument("--tier", default="standard")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget-min", type=float, default=45.0)
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--tag", help="run the part's cases under this name (rows, jobs, manifest)")
    ap.add_argument("--only", help="comma-separated case ids or model ids to keep")
    ap.add_argument("--all-cases", action="store_true", help="R7: every case at any tier")
    a = ap.parse_args()
    global ALL_CASES
    ALL_CASES = a.all_cases
    if a.summarise_final:
        print("manifest:", write_manifest(MANIFESTS / "p5_final.json", summarise_final()))
        return 0
    if not a.part:
        ap.error("--part is required")
    only = {x.strip() for x in a.only.split(",") if x.strip()} if a.only else None
    name = a.tag or a.part
    if a.tag and not a.tag.startswith("p5_"):
        ap.error("--tag must start with 'p5_'")
    if a.summarise_only:
        p = rows_path(name)
        rows = _jsonl(p) if p.exists() else []
    else:
        rows = run_part(a.part, a.tier, a.workers, a.budget_min, tag=a.tag, only=only)
    if a.part == "baseline":
        _, excluded = build_p5_dev_cases()
        order = {m: i for i, (m, _) in enumerate(P5_DEV_SUBSET)}
        rows = sorted(rows, key=lambda r: order.get(r.get("model"), 99))
        out = write_manifest(
            MANIFESTS / "p5_baseline.json", summarise_baseline(rows, a.tier, excluded)
        )
        print("manifest:", out)
    if a.part in ("p5_1", "p5_1_synth", "p5_1_rtfix"):
        if a.part != "p5_1_synth":
            order = {m: i for i, (m, _) in enumerate(P5_DEV_SUBSET)}
            rows = sorted(rows, key=lambda r: order.get(r.get("model"), 99))
        out = write_manifest(
            MANIFESTS / f"{name}.json", summarise_p5_1(rows, a.tier, a.part, name, only)
        )
        print("manifest:", out)
    print(f"{len(rows)} rows in {rows_path(name).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
