"""Build ``benchmarks/manifests/p4_summary.json`` from the JSONL rows of VS1-VS5 (no re-runs).

    python benchmarks/scripts/build_p4_summary.py

Per split (dev, val, test, and ``fixed`` for the known-answer named solids of VS1) and per
stage: cases, strict pass / inconclusive / fail per criterion, success count, accuracy verdicts
per tier, analytic faces kept over total, runtime (median, max) and peak memory (max).

A case that was run more than once with the same tier (regression cases repeated in VS2-VS4,
the SimJEB val models re-run in VS5 after the fixes) is counted once: the latest row wins, and
the superseded rows are listed. Earlier rows keep the verdicts they were run with: the VS1-VS4
SimJEB rows used the absolute S6 (the VS5 re-runs use S6 against the reference).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from rsbench.manifest import write_manifest  # noqa: E402

OUT = ROOT / "data" / "benchmarks" / "experiments" / "phase4"
SOURCES = ("mode3_vs1.jsonl", "mode3_vs2.jsonl", "mode3_vs3.jsonl", "mode3_vs4.jsonl",
           "mode3_vs5_verify.jsonl", "mode3_vs5_diag.jsonl", "mode3_vs5_heldout.jsonl",
           "mode3_vs5_test.jsonl")  # fmt: skip
CRITERIA = ("S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip", "accuracy_target")
TIERS = ("ultra", "high", "engineering", "standard", "coarse")
VS5_STAGE = {  # VS5 test-group names -> the stage names of the VS1-VS4 rows
    "s3_primitives": "stage7_primitives_nonaffine",
    "s4_shafts_flanges": "stage4_5_analytic_parts",
    "s5_disks_cover_plates": "stage4_5_analytic_parts",
    "s6_bending_torsion_ovalisation": "stage4_5_analytic_parts",
    "s7_bspline_families": "stage6_bspline_families",
    "s8_brackets_blocks": "stage8_complex",
}
GROUP_STAGE = {
    "stage6": "stage6_bspline_families", "stage7": "stage7_primitives_nonaffine",
    "stage4_5": "stage4_5_analytic_parts", "stage8": "stage8_complex",
    "regression": "regression_bspline_families", "vs4_fix": "stage4_5_analytic_parts",
    "diag": "s4_diagnostic_shaft_disk", "simjeb": "stage9_simjeb",
    "heldout24": "heldout24_phase2_3_inputs",
}  # fmt: skip


def stage_of(r: dict) -> str:
    if r.get("motion"):  # VS1 (CaseSpec)
        return "stage1_rigid" if r["motion"] == "rigid" else "stage2_scaling"
    g = r.get("group")
    if g in VS5_STAGE:
        return VS5_STAGE[g]
    return GROUP_STAGE.get(g, str(g))


def split_of_row(r: dict) -> str:
    return str(r.get("split"))


def load() -> tuple[list[dict], list[dict]]:
    latest: dict[tuple, dict] = {}
    superseded: list[dict] = []
    for name in SOURCES:
        f = OUT / name
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            r = json.loads(line)
            r["_source"] = name
            key = (r["case_id"], r.get("tier", "engineering"), r.get("preserve", False))
            if key in latest:
                old = latest[key]
                superseded.append({"case_id": r["case_id"], "tier": key[1], "kept": name,
                                   "superseded": old["_source"]})  # fmt: skip
            latest[key] = r
    return list(latest.values()), superseded


def _counts(vals) -> dict[str, int]:
    vals = [str(v) for v in vals]
    return {v: vals.count(v) for v in sorted(set(vals))}


def _kept_total(r: dict) -> tuple[int, int] | None:
    plan = r.get("analytic_plan")
    if plan:
        return int(plan.get("kept", 0)), int(plan.get("total_analytic_in_reference", 0))
    ev = r.get("evaluation") or {}
    a = ev.get("analytic_faces")
    if a:
        return int(a["kept"]), int(a["reference_analytic"])
    return None


def _pct(vals, q):
    vals = [v for v in vals if v is not None]
    return float(np.percentile(vals, q)) if vals else None


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for split in sorted({split_of_row(r) for r in rows}):
        by_stage: dict[str, list[dict]] = {}
        for r in rows:
            if split_of_row(r) == split:
                by_stage.setdefault(stage_of(r), []).append(r)
        out[split] = {}
        for stage, rs in sorted(by_stage.items()):
            vr = [r for r in rs if r.get("verdicts")]
            kt = [x for x in map(_kept_total, rs) if x]
            affine_kept = [
                bool((r.get("evaluation") or {}).get("types_kept"))
                for r in rs
                if (r.get("evaluation") or {}).get("types_kept") is not None
            ]
            out[split][stage] = {
                "n_cases": len(rs),
                "n_with_verdicts": len(vr),
                "n_timeout": sum(r.get("status") == "timeout" for r in rs),
                "n_error": sum(r.get("status") == "error" for r in rs),
                "run_status": _counts(r.get("run_status") for r in rs),
                "n_success": sum(r.get("run_status") == "success" for r in rs),
                "strict_by_criterion": {c: _counts(r["verdicts"].get(c) for r in vr)
                                        for c in CRITERIA},
                "accuracy_by_tier": {t: _counts(r["verdicts"].get(f"accuracy_{t}") for r in vr)
                                     for t in TIERS},
                "analytic_faces_kept": sum(k for k, _ in kt),
                "analytic_faces_total_in_reference": sum(t for _, t in kt),
                "n_cases_with_face_counts": len(kt),
                "affine_path_types_kept": {"cases": len(affine_kept), "all_kept": sum(affine_kept)}
                if affine_kept else None,
                "runtime_s_median": _pct([r.get("cli_wall_s") for r in rs], 50),
                "runtime_s_max": max((r.get("cli_wall_s") or 0 for r in rs), default=None),
                "peak_working_set_mb_max": max((r.get("peak_working_set_mb") or 0 for r in rs),
                                               default=None),
            }  # fmt: skip
    return out


def main() -> int:
    rows, superseded = load()
    payload = {
        "purpose": "Phase 4 summary per split and stage, from the VS1-VS5 JSONL rows (no re-runs)",
        "sources": [s for s in SOURCES if (OUT / s).exists()],
        "n_rows_counted": len(rows),
        "dedup": "one row per (case, tier, preserve flag); the latest source wins",
        "superseded_rows": superseded,
        "caveats": [
            "VS1-VS4 rows were produced before the VS5 fixes; their S6 is the absolute maximum "
            "entity tolerance (the VS5 S6 judges the increase over the reference). Synthetic "
            "references carry 1e-7 mm entity tolerances, so both definitions agree there. "
            "SimJEB val rows of models 121, 183, 280, 290 (engineering) are the VS5 re-runs.",
            "split 'fixed' = the named known-answer solids of VS1 (no dataset split).",
            "stage names are those of the VS1-VS4 harness; the VS5 test groups map onto them "
            "(s3 -> stage7 primitives non-affine; s4, s5, s6 -> stage4_5; s7 -> stage6 B-spline "
            "families; s8 -> stage8).",
            "SimJEB rows exist for two tiers (engineering, coarse) per model; the tier is part of "
            "the row key, so models appear twice.",
        ],
        "summary": summarise(rows),
    }
    path = ROOT / "benchmarks" / "manifests" / "p4_summary.json"
    write_manifest(path, payload)
    for split, stages in payload["summary"].items():
        print(split, {k: (v["n_cases"], v["n_success"]) for k, v in stages.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
