"""Compare the 16 VS5 production runs with the 24 Phase 2/3 held-out rows (``p3_test.jsonl``).

    python benchmarks/scripts/compare_heldout24.py

Phase 2/3 rows: 8 (part, field) inputs x 3 algorithm variants (J/convert, J/refit,
none/convert): E8 assembly validity (``old_assembly``) and the Phase 3 probe's strict result
(``strict.strict_success``). Production has one algorithm (joint coupling) with one switch, so
each input is run twice (default plan, ``preserve_parametrisation``): 16 runs. The uncoupled
"none" variant does not exist in production (the edge coupling is part of the solve).

Writes ``benchmarks/manifests/p4_vs5_heldout24.json``: one entry per input with the three
earlier variants next to the two production runs (status, S1-S6, accuracy, analytic faces).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from rsbench.manifest import write_manifest  # noqa: E402

P3 = ROOT / "data" / "benchmarks" / "experiments" / "brep_update" / "results" / "p3_test.jsonl"
VS5 = ROOT / "data" / "benchmarks" / "experiments" / "phase4" / "mode3_vs5_heldout.jsonl"
OUT = ROOT / "benchmarks" / "manifests" / "p4_vs5_heldout24.json"
VARIANT = {("J", "convert"): "J/convert", ("J", "refit"): "J/refit",
           ("none", "convert"): "none/convert"}  # fmt: skip


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]


def _prod(r: dict) -> dict:
    v = r.get("verdicts") or {}
    plan = r.get("analytic_plan") or {}
    return {
        "case_id": r["case_id"], "preserve_parametrisation": bool(r.get("preserve")),
        "status": r.get("status"), "run_status": r.get("run_status"),
        "strict": {c: v.get(c) for c in ("S1", "S2", "S3", "S4", "S5", "S6")},
        "strict_predicate": v.get("strict_predicate"),
        "step_roundtrip": v.get("step_roundtrip"),
        "accuracy_target_engineering": v.get("accuracy_target"),
        "accuracy_by_tier": {k[len("accuracy_"):]: x for k, x in v.items()
                             if k.startswith("accuracy_") and k != "accuracy_target"},
        "analytic_faces_kept": plan.get("kept"),
        "analytic_faces_total": plan.get("total_analytic_in_reference"),
        "misfit_train_mm": r.get("product_misfit_train_mm"),
        "misfit_heldout_mm": r.get("product_misfit_heldout_mm"),
        "error_codes": r.get("error_codes"), "issue_codes": r.get("issue_codes"),
        "s6": r.get("s6"), "tolerance": r.get("tolerance"),
        "runtime_s": r.get("cli_wall_s"), "peak_working_set_mb": r.get("peak_working_set_mb"),
        "valid_closed_solid_independent": (
            None if not r.get("evaluation") else bool(
                r["evaluation"]["valid_brep"] and r["evaluation"]["n_solids"] == 1
                and r["evaluation"]["n_shells"] == 1
                and r["evaluation"]["topology_counts_equal"])),
    }  # fmt: skip


def main() -> int:
    p3 = _jsonl(P3)
    vs5 = _jsonl(VS5) if VS5.exists() else []
    parts: dict[str, dict] = {}
    for r in p3:
        e = parts.setdefault(r["part"], {"part": r["part"], "family": r["family"],
                                         "earlier_variants": {}, "production": []})  # fmt: skip
        e["earlier_variants"][VARIANT[(r["edge"], r["policy"])]] = {
            "e8_assembly": r["old_assembly"]["status"],
            "e8_assembly_valid": bool(r["old_assembly"].get("e8_valid")),
            "phase3_probe_strict_success": bool(r["strict"].get("strict_success")),
            "phase3_probe_brepcheck_valid": bool(r["strict"].get("brepcheck_valid")),
            "analytic_kept": r.get("analytic_type_kept"),
            "analytic_ref": r.get("analytic_ref"),
            "edge_tol_max_mm": r["strict"].get("tol_max"),
        }
    for r in vs5:
        e = parts.setdefault(r["part_id"], {"part": r["part_id"], "earlier_variants": {},
                                            "production": []})  # fmt: skip
        e["production"].append(_prod(r))
    n_p3 = {
        v: sum(1 for e in parts.values() if v in e["earlier_variants"]) for v in VARIANT.values()
    }
    summary: dict = {"earlier_rows": len(p3), "earlier_inputs_per_variant": n_p3,
                     "production_runs": len(vs5)}  # fmt: skip
    for v in VARIANT.values():
        rows = [e["earlier_variants"][v] for e in parts.values() if v in e["earlier_variants"]]
        summary[v] = {"e8_assembly_valid": sum(x["e8_assembly_valid"] for x in rows),
                      "phase3_probe_strict_success": sum(x["phase3_probe_strict_success"]
                                                         for x in rows),
                      "n": len(rows)}  # fmt: skip
    for label, sel in (("production/default", False),
                       ("production/preserve_parametrisation", True)):  # fmt: skip
        rows = [
            p
            for e in parts.values()
            for p in e["production"]
            if p["preserve_parametrisation"] == sel
        ]
        summary[label] = {
            "n": len(rows),
            "run_status": {s: sum(p["run_status"] == s for p in rows)
                           for s in sorted({str(p["run_status"]) for p in rows})},
            "strict_pass": {c: sum(p["strict"][c] == "pass" for p in rows)
                            for c in ("S1", "S2", "S3", "S4", "S5", "S6")},
            "strict_predicate_pass": sum(p["strict_predicate"] == "pass" for p in rows),
            "roundtrip_pass": sum(p["step_roundtrip"] == "pass" for p in rows),
            "accuracy_pass_at_engineering": sum(p["accuracy_target_engineering"] == "pass"
                                                for p in rows),
        }  # fmt: skip
    payload = {
        "inputs": "8 (part, field) inputs of the Phase 2/3 held-out evaluation: combined field, "
                  "0.1 mm, test-split parts",
        "note_none_variant": "the uncoupled 'none' (no joint edge coupling) variant does not exist "
                             "in production: coupling is part of the joint solve",
        "note_inputs": "the nodal files are regenerated by the Phase 4 harness (tessellation + "
                       "1200 "
                       "surface samples), not the E8 'medium' density files; the field and "
                       "amplitude are those of E8 make_field",
        "summary": summary, "inputs_detail": list(parts.values()),
    }  # fmt: skip
    write_manifest(OUT, payload)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
