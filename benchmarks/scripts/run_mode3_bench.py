"""Run the Mode 3 benchmark: one worker process per case, hard timeout.

    python benchmarks/scripts/run_mode3_bench.py [--workers 2] [--timeout 300] [--budget-min 30]
    python benchmarks/scripts/run_mode3_bench.py --stage vs2 [--budget-min 40]

``--stage vs1`` (default): stages 1-3, rows in ``mode3_vs1.jsonl``, manifest
``p4_vs1_results.json``. ``--stage vs2``: stages 6-7 and the shaft/disk S4 diagnostic
(``rsbench.mode3_vs2``), rows in ``mode3_vs2.jsonl``, manifest ``p4_vs2_results.json``.

Rows are appended to ``data/benchmarks/experiments/phase4/mode3_vs1.jsonl`` as soon as a case
finishes; case ids already present are skipped (never recomputed). A case that exceeds its
timeout becomes a ``timeout`` row and is not retried; after the job budget the remaining
cases are listed as skipped. Only dev/val parts and fixed known-answer solids are run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from rsbench.manifest import write_manifest  # noqa: E402
from rsbench.mode3_bench import STRICT, build_cases  # noqa: E402

OUT = (
    Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data")))
    / "benchmarks"
    / "experiments"
    / "phase4"
)
ROWS = OUT / "mode3_vs1.jsonl"
ROW_KEYS = ("case_id", "split", "stage", "motion", "run_status", "strict_pass",
            "cli_wall_s", "peak_working_set_mb", "status")  # fmt: skip
MANIFEST = ROOT / "benchmarks" / "manifests" / "p4_vs1_results.json"
ROWS_VS2 = OUT / "mode3_vs2.jsonl"
MANIFEST_VS2 = ROOT / "benchmarks" / "manifests" / "p4_vs2_results.json"
ROWS_VS3 = OUT / "mode3_vs3.jsonl"
MANIFEST_VS3 = ROOT / "benchmarks" / "manifests" / "p4_vs3_results.json"
ROWS_VS4 = OUT / "mode3_vs4.jsonl"
MANIFEST_VS4 = ROOT / "benchmarks" / "manifests" / "p4_vs4_results.json"


def _worker(
    spec, timeout: float, tier: str, module: str = "rsbench.mode3_bench", root: Path = OUT
) -> dict:
    cmd = [sys.executable, "-m", module, json.dumps(asdict(spec)), str(root), tier]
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


def _pct(vals, q):
    vals = [v for v in vals if v is not None]
    return float(__import__("numpy").percentile(vals, q)) if vals else None


def summarise_vs2(rows: list[dict], skipped: list[str]) -> dict:
    out: dict = {
        "stages": "6 B-spline families (bspline_solid, aerofoil), 7 primitives; "
        "diag = shaft/disk cases flagged by the kernel SI check in Phase 3",
        "fields": "bending, torsion, ovalisation, local bump, combined at 0.1 mm; "
        "bending also 0.5 mm",
        "test_split_used": False,
        "n_skipped_by_budget": len(skipped),
        "skipped": skipped,
        "rows_file": str(ROWS_VS2.relative_to(ROOT)).replace("\\", "/"),
        "measures": {
            "gt_to_pred": "sampled lower bound of the one-sided max GT->result "
            "(basis estimated, no upper bound)",
            "correspondence": "|S_res(u,v) - phi(S0(u,v))| at Gauss-Legendre "
            "samples (exact at the samples, estimated)",
        },
    }
    for split in ("dev", "val"):
        for grp in ("stage6", "stage7", "diag"):
            rs = [r for r in rows if r.get("split") == split and r.get("group") == grp]
            if not rs:
                continue
            ev = [r["evaluation"] for r in rs if r.get("evaluation")]
            crit = {}
            for cid in ("S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip", "accuracy_target"):
                vals = [r.get("verdicts", {}).get(cid) for r in rs if r.get("verdicts")]
                crit[cid] = {v: vals.count(v) for v in sorted(set(map(str, vals)))}
            out[f"{split}/{grp}"] = {
                "n_cases": len(rs),
                "n_timeout": sum(r.get("status") == "timeout" for r in rs),
                "n_error": sum(r.get("status") == "error" for r in rs),
                "run_status": {
                    s: sum(r.get("run_status") == s for r in rs)
                    for s in sorted({str(r.get("run_status")) for r in rs})
                },
                "valid_closed_solid": sum(
                    bool(
                        e["valid_brep"]
                        and e["valid_step"] is not False
                        and e["n_solids"] == 1
                        and e["n_shells"] == 1
                        and e["topology_counts_equal"]
                    )
                    for e in ev
                ),
                "criteria": crit,
                "misfit_train_max_mm": max(
                    (r.get("product_misfit_train_mm") or 0 for r in rs), default=None
                ),
                "misfit_heldout_max_mm": max(
                    (r.get("product_misfit_heldout_mm") or 0 for r in rs), default=None
                ),
                "gt_to_pred_lower_max_mm": max(
                    (e["gt_to_pred"]["lower_mm"] for e in ev), default=None
                ),
                "correspondence_max_mm": max(
                    (e["correspondence"]["max_mm"] for e in ev), default=None
                ),
                "edge_tolerance_max_mm": max(
                    (r.get("edge_curve_dev_max_mm") or 0 for r in rs), default=None
                ),
                "runtime_s_median": _pct([r.get("cli_wall_s") for r in rs], 50),
                "runtime_s_max": max((r.get("cli_wall_s") or 0 for r in rs), default=None),
                "peak_working_set_mb_max": max(
                    (r.get("peak_working_set_mb") or 0 for r in rs), default=None
                ),
            }
    out["rows"] = [
        {
            k: r.get(k)
            for k in (
                "case_id",
                "split",
                "group",
                "field",
                "amplitude_mm",
                "run_status",
                "status",
                "cli_wall_s",
                "peak_working_set_mb",
                "product_misfit_train_mm",
                "product_misfit_heldout_mm",
                "edge_curve_dev_max_mm",
                "g1_jump_max_deg",
                "s4",
            )
        }
        | {
            "evaluation": {
                k: v
                for k, v in (r.get("evaluation") or {}).items()
                if k not in ("gt_to_pred", "correspondence")
            },
            "gt_to_pred_lower_mm": (r.get("evaluation") or {})
            .get("gt_to_pred", {})
            .get("lower_mm"),
            "correspondence_max_mm": (r.get("evaluation") or {})
            .get("correspondence", {})
            .get("max_mm"),
        }
        for r in rows
    ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--budget-min", type=float, default=30.0)
    ap.add_argument("--tier", default="engineering")
    ap.add_argument("--stage", choices=("vs1", "vs2", "vs3", "vs4"), default="vs1")
    ap.add_argument("--only", choices=("synthetic", "simjeb"), help="vs4: run one part only")
    ap.add_argument("--no-diag", action="store_true", help="vs2: skip the S4 diagnostic cases")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "vs2":
        return _main_vs2(a)
    if a.stage == "vs3":
        return _main_vs3(a)
    if a.stage == "vs4":
        return _main_vs4(a)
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


def _main_vs2(a) -> int:
    from rsbench.mode3_vs2 import build_vs2_cases

    done = ({json.loads(x)["case_id"] for x in ROWS_VS2.read_text().splitlines() if x}
            if ROWS_VS2.exists() else set())  # fmt: skip
    todo = [c for c in build_vs2_cases(not a.no_diag) if c.case_id not in done]
    t_end = time.perf_counter() + 60 * a.budget_min
    skipped: list[str] = []

    def job(c):
        if time.perf_counter() > t_end:
            skipped.append(c.case_id)
            return None
        row = _worker(c, a.timeout, a.tier, "rsbench.mode3_vs2")
        with ROWS_VS2.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(c.case_id, row.get("status"), row.get("run_status"), flush=True)
        return row

    with ThreadPoolExecutor(max(1, min(a.workers, 2))) as ex:
        list(ex.map(job, todo))
    rows = [json.loads(x) for x in ROWS_VS2.read_text().splitlines() if x]
    write_manifest(MANIFEST_VS2, summarise_vs2(rows, skipped))
    print(f"{len(rows)} rows, skipped by budget: {len(skipped)}")
    return 0


def summarise_vs3(rows: list[dict], skipped: list[str]) -> dict:
    """Per split and family: strict pass / inconclusive / fail per criterion, analytic faces kept
    over total, nodal misfit, independent measures with their basis, edge tolerance, runtime."""
    import numpy as np

    out: dict = {
        "stages": "4 affine and mixed analytic/B-spline parts (shaft, flange, disk, cover_plate), "
        "5 non-affine fields on them; regression = 6 VS2 cases (aerofoil, bspline_solid)",
        "fields": "rigid, uniform expansion (exact affine path), bending, torsion, local bump, "
        "combined at 0.1 mm, axial elongation (general affine, morph path); val: bending, combined",
        "test_split_used": False,
        "n_skipped_by_budget": len(skipped),
        "skipped": skipped,
        "rows_file": str(ROWS_VS3.relative_to(ROOT)).replace("\\", "/"),
        "measures": {
            "gt_to_pred": "sampled lower bound of the one-sided max GT->result (basis estimated, "
            "no upper bound)",
            "correspondence": "|S_res(u,v) - phi(S0(u,v))| at Gauss-Legendre samples, B-spline "
            "result faces (exact at the samples, estimated); analytic result faces separately "
            "(includes the tangential slip a refit cannot follow)",
            "analytic_faces": "kept = reference analytic and result same type, read from the "
            "result BREP",
        },
    }
    groups = sorted({(r.get("split"), r.get("group"), r.get("family")) for r in rows},
                    key=str)  # fmt: skip
    for split, grp, fam in groups:
        rs = [r for r in rows if (r.get("split"), r.get("group"), r.get("family"))
              == (split, grp, fam)]  # fmt: skip
        ev = [r["evaluation"] for r in rs if r.get("evaluation")]
        crit = {}
        for cid in ("S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip", "accuracy_target"):
            vals = [r.get("verdicts", {}).get(cid) for r in rs if r.get("verdicts")]
            crit[cid] = {v: vals.count(v) for v in sorted(set(map(str, vals)))}
        kept = sum(e["analytic_faces"]["kept"] for e in ev)
        tot = sum(e["analytic_faces"]["reference_analytic"] for e in ev)
        out[f"{split}/{grp}/{fam}"] = {
            "n_cases": len(rs),
            "n_timeout": sum(r.get("status") == "timeout" for r in rs),
            "n_error": sum(r.get("status") == "error" for r in rs),
            "run_status": {
                s: sum(r.get("run_status") == s for r in rs)
                for s in sorted({str(r.get("run_status")) for r in rs})
            },
            "valid_closed_solid": sum(
                bool(
                    e["valid_brep"]
                    and e["valid_step"] is not False
                    and e["n_solids"] == 1
                    and e["n_shells"] == 1
                    and e["topology_counts_equal"]
                )
                for e in ev
            ),
            "criteria": crit,
            "analytic_faces_kept": kept,
            "analytic_faces_reference": tot,
            "misfit_train_max_mm": max(
                (r.get("product_misfit_train_mm") or 0 for r in rs), default=None
            ),
            "misfit_heldout_max_mm": max(
                (r.get("product_misfit_heldout_mm") or 0 for r in rs), default=None
            ),
            "gt_to_pred_lower_max_mm": max((e["gt_to_pred"]["lower_mm"] for e in ev), default=None),
            "correspondence_bspline_max_mm": max(
                (e["correspondence"]["max_mm"] for e in ev), default=None
            ),
            "correspondence_analytic_max_mm": max(
                (e["correspondence_analytic"]["max_mm"] for e in ev), default=None
            ),
            "edge_tolerance_max_mm": max(
                (r.get("edge_curve_dev_max_mm") or 0 for r in rs), default=None
            ),
            "runtime_s_median": _pct([r.get("cli_wall_s") for r in rs], 50),
            "runtime_s_max": max((r.get("cli_wall_s") or 0 for r in rs), default=None),
            "peak_working_set_mb_max": max(
                (r.get("peak_working_set_mb") or 0 for r in rs), default=None
            ),
        }
    del np
    out["rows"] = [
        {
            k: r.get(k)
            for k in (
                "case_id",
                "split",
                "group",
                "family",
                "field",
                "amplitude_mm",
                "path",
                "run_status",
                "status",
                "cli_wall_s",
                "peak_working_set_mb",
                "product_misfit_train_mm",
                "product_misfit_heldout_mm",
                "edge_curve_dev_max_mm",
                "g1_jump_max_deg",
                "analytic_plan",
                "analytic_slip_max_mm",
                "verdicts",
                "s4",
            )
        }
        | {
            "analytic_revert_rounds": [
                {k: v for k, v in x.items() if k != "reasons"}
                for x in (r.get("analytic_revert_rounds") or [])
            ]
        }
        | {
            "evaluation": {
                k: v
                for k, v in (r.get("evaluation") or {}).items()
                if k not in ("gt_to_pred", "correspondence", "correspondence_analytic")
            },
            "gt_to_pred_lower_mm": (r.get("evaluation") or {})
            .get("gt_to_pred", {})
            .get("lower_mm"),
            "correspondence_bspline_max_mm": (r.get("evaluation") or {})
            .get("correspondence", {})
            .get("max_mm"),
            "correspondence_analytic_max_mm": (r.get("evaluation") or {})
            .get("correspondence_analytic", {})
            .get("max_mm"),
        }
        for r in rows
    ]
    return out


def _main_vs3(a) -> int:
    from rsbench.mode3_vs2 import build_vs3_cases

    done = ({json.loads(x)["case_id"] for x in ROWS_VS3.read_text().splitlines() if x}
            if ROWS_VS3.exists() else set())  # fmt: skip
    todo = [c for c in build_vs3_cases() if c.case_id not in done]
    t_end = time.perf_counter() + 60 * a.budget_min
    skipped: list[str] = []

    def job(c):
        if time.perf_counter() > t_end:
            skipped.append(c.case_id)
            return None
        row = _worker(c, a.timeout, a.tier, "rsbench.mode3_vs2")
        with ROWS_VS3.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(c.case_id, row.get("status"), row.get("run_status"), flush=True)
        return row

    with ThreadPoolExecutor(max(1, min(a.workers, 2))) as ex:
        list(ex.map(job, todo))
    rows = [json.loads(x) for x in ROWS_VS3.read_text().splitlines() if x]
    write_manifest(MANIFEST_VS3, summarise_vs3(rows, skipped))
    print(f"{len(rows)} rows, skipped by budget: {len(skipped)}")
    return 0


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def summarise_vs4(rows: list[dict], skipped: list[str]) -> dict:
    """Synthetic rows (VS3 summary per split/group/family, plus before/after of the neighbour
    rule against the VS3 rows) and the SimJEB val rows."""
    synth = [r for r in rows if r.get("group") != "simjeb"]
    sj = [r for r in rows if r.get("group") == "simjeb"]
    out = {"stages": "8 complex synthetic parts (bracket dev/val, block_fillets, block_features), "
                     "9 SimJEB real FE fields (val split, valid STEP only); vs4_fix = the two VS3 "
                     "cases that lost held-out accuracy; regression = 6 VS2/VS3 cases",
           "test_split_used": False, "n_skipped_by_budget": len(skipped), "skipped": skipped,
           "rows_file": str(ROWS_VS4.relative_to(ROOT)).replace("\\", "/"),
           "timeouts_s": {"synthetic": 300, "simjeb": 600}}  # fmt: skip
    if synth:
        s3 = summarise_vs3(synth, skipped)
        out["synthetic"] = {k: v for k, v in s3.items() if k not in ("rows", "stages", "fields")}
        out["synthetic_rows"] = s3["rows"]
    before = {r["case_id"]: r for f in (ROWS_VS3, OUT / "mode3_vs2.jsonl") if f.exists()
              for r in _jsonl(f)}  # fmt: skip
    out["neighbour_rule_vs_vs3"] = [
        {
            "case_id": r["case_id"],
            "group": r["group"],
            "vs3": {
                k: before[r["case_id"]].get(k)
                for k in ("run_status", "product_misfit_train_mm", "product_misfit_heldout_mm")
            }
            | {"kept": (before[r["case_id"]].get("analytic_plan") or {}).get("kept")},
            "vs4": {
                k: r.get(k)
                for k in ("run_status", "product_misfit_train_mm", "product_misfit_heldout_mm")
            }
            | {
                "kept": (r.get("analytic_plan") or {}).get("kept"),
                "neighbour_rounds": [
                    x
                    for x in (r.get("analytic_revert_rounds") or [])
                    if x.get("source") == "neighbour training misfit"
                ],
            },
        }
        for r in synth
        if r.get("group") in ("vs4_fix", "regression") and r["case_id"] in before
    ]
    keys = ("case_id", "model", "load_case", "n_nodes", "u_max_mm", "run_status", "status",
            "verdicts", "tier_verdicts", "heldout_misfit_mm", "heldout_n", "heldout_rel_to_umax",
            "train_misfit_mm", "combined_max_error_mm", "analytic_plan", "neighbour_rule",
            "analytic_revert_rounds", "issue_codes", "resource_exceeded", "cli_wall_s",
            "peak_working_set_mb", "edge_curve_dev_max_mm", "independent_distance", "units",
            "stage_seconds")  # fmt: skip
    out["simjeb"] = {
        "units": "mm (coordinates and displacements); verified by the production validator, "
                 "no factor applied",
        "n_cases": len(sj), "n_timeout": sum(r.get("status") == "timeout" for r in sj),
        "n_error": sum(r.get("status") == "error" for r in sj),
        "rows": [{k: r.get(k) for k in keys} | {"check_nodes_passed":
                 (r.get("check_nodes") or {}).get("passed")} for r in sj]}  # fmt: skip
    return out


def _main_vs4(a) -> int:
    from rsbench.mode3_simjeb import build_simjeb_cases
    from rsbench.mode3_vs2 import build_vs4_cases

    done = {r["case_id"] for r in _jsonl(ROWS_VS4)} if ROWS_VS4.exists() else set()
    root = OUT / "vs4"
    suffix = "" if a.tier == "engineering" else f"@{a.tier}"  # a second tier is a second row
    tasks = []
    if a.only != "synthetic":
        tasks += [(replace(c, case_id=c.case_id + suffix), "rsbench.mode3_simjeb", 1200.0)
                  for c in build_simjeb_cases()]  # fmt: skip
    if a.only != "simjeb":
        tasks += [(c, "rsbench.mode3_vs2", a.timeout) for c in build_vs4_cases()]
    todo = [t for t in tasks if t[0].case_id not in done]
    t_end = time.perf_counter() + 60 * a.budget_min
    skipped: list[str] = []

    def job(t):
        c, module, timeout = t
        if time.perf_counter() > t_end:
            skipped.append(c.case_id)
            return None
        row = _worker(c, timeout, a.tier, module, root)
        with ROWS_VS4.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(c.case_id, row.get("status"), row.get("run_status"), flush=True)
        return row

    with ThreadPoolExecutor(max(1, min(a.workers, 2))) as ex:
        list(ex.map(job, todo))
    rows = _jsonl(ROWS_VS4)
    write_manifest(MANIFEST_VS4, summarise_vs4(rows, skipped))
    print(f"{len(rows)} rows, skipped by budget: {len(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
