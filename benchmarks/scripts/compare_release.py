"""Release campaign at 0.10 mm: aggregates per mode and every case against its previous result.

    python benchmarks/scripts/compare_release.py --tag r35 \
        --mode1 benchmarks/manifests/redesign/r35_mode1.jsonl \
        --mode2 data/benchmarks/experiments/phase6/mode2_devval_coarse_r35.jsonl \
        --mode3 data/benchmarks/experiments/phase5/p5_r35_dev_coarse.jsonl \
                data/benchmarks/experiments/phase5/p5_r35_val_coarse.jsonl

Previous results: Mode 1 ``benchmarks/manifests/redesign/m10_mode1.jsonl`` (0.10 mm, 2026-12-18);
Modes 2 and 3 the 0.10 mm rows of ``benchmarks/manifests/p5_p6_release_1_4.json`` (2026-12-19).
``--mode1-prev`` and ``--release`` name others; ``--release`` takes a ``release_<tag>.json`` too.
Writes ``benchmarks/manifests/release_<tag>.json``. Statuses: success, success_with_warnings
(warning), inconclusive, not_resolvable, failed; a harness timeout counts as failed and is
listed as such. Deviation statistics are over the samples each row records (see the runners).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TARGET_MM = 0.10
CHECKS = ("S1", "S2", "S3", "S4", "S5", "S6")
STATUSES = ("success", "success_with_warnings", "inconclusive", "not_resolvable", "failed")


def _rows(paths: list[str]) -> list[dict]:
    out: list[dict] = []
    for p in paths:
        q = Path(p) if Path(p).is_absolute() else ROOT / p
        if q.is_file():
            out += [json.loads(x) for x in q.read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


def _stats(vals: list[Any]) -> dict[str, Any] | None:
    v = np.array([x for x in vals if isinstance(x, (int, float)) and np.isfinite(x)], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()),
            "p95": float(np.percentile(v, 95)), "max": float(v.max())}  # fmt: skip


def _counts(items: list[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def _status(r: dict, key: str = "status") -> str:
    if r.get("status_run") == "timeout" or r.get(key) == "timeout":
        return "failed"  # the case limit: no result
    s = r.get(key)
    return s if s in STATUSES else "failed"


def _check_counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    out = {}
    for c in (*CHECKS, "step_roundtrip"):
        vals = [(r.get("verdicts") or {}).get(c) for r in rows]
        if any(v is not None for v in vals):
            out[c] = _counts(["not run" if v is None else v for v in vals])
    return out


def _dist_agg(dists: list[dict | None]) -> dict[str, Any]:
    d = [x for x in dists if isinstance(x, dict)]
    if not d:
        return {"n_cases": 0}
    return {"n_cases": len(d),
            "max_over_cases_mm": max(x["max_mm"] for x in d),
            "per_case_max_mm": _stats([x["max_mm"] for x in d]),
            "per_case_rms_mm": _stats([x["rms_mm"] for x in d]),
            "per_case_p95_mm": _stats([x["p95_mm"] for x in d]),
            "per_case_p99_mm": _stats([x["p99_mm"] for x in d]),
            "per_case_share_above_target": _stats([x["share_above_target"] for x in d]),
            "cases_with_points_above_target": sum(x["share_above_target"] > 0 for x in d),
            "cases_max_within_target": sum(x["max_mm"] <= TARGET_MM for x in d)}  # fmt: skip


# -- Mode 1 ---------------------------------------------------------------------------------


def m1_deciding(r: dict) -> str:
    """Why a Mode 1 run is not a success (first of: no result, S1-S5, round trip, accuracy,
    inconclusive check, local deviation, floor)."""
    if r.get("status_run") == "timeout":
        return "timeout"
    if r.get("status_run") == "error":
        return "harness_error"
    if r.get("status") == "success":
        return "none"
    v = r.get("verdicts") or {}
    if not v or "S1" not in v:
        return "no_solid:" + ",".join(r.get("issue_codes") or ["unknown"])
    fails = [c for c in CHECKS if v.get(c) == "fail"]
    if fails:
        return fails[0]
    if v.get("step_roundtrip") == "fail":
        return "step_roundtrip"
    if v.get("accuracy_target") == "fail":
        return "accuracy"
    inc = [c for c in CHECKS if v.get(c) == "inconclusive"]
    if inc:
        return f"{inc[0]}_inconclusive"
    if r.get("status") == "success_with_warnings":
        return v.get("result_class") or "local_deviation"
    if v.get("accuracy_target") == "not_resolvable" or r.get("status") == "not_resolvable":
        return "floor"
    return "other"


def m1_class(r: dict) -> str:
    cls = (r.get("verdicts") or {}).get("cad_reconstruction")
    return {"complete": "genuine_cad", "partial": "mixed", "none": "faceted"}.get(cls, "no_result")


def mode1(rows: list[dict], prev: list[dict]) -> dict[str, Any]:
    pv = {r["case"]: r for r in prev}
    classes = {k: [r for r in rows if m1_class(r) == k]
               for k in ("genuine_cad", "mixed", "faceted", "no_result")}  # fmt: skip
    by_class = {}
    for k, rs in classes.items():
        by_class[k] = {"n": len(rs), "status": _counts([_status(r) for r in rs]),
                       "true_error": _dist_agg([r.get("true_error") for r in rs]),
                       "true_max_within_target": sum((r.get("true_error_max_mm") or 9e9)
                                                     <= TARGET_MM for r in rs)}  # fmt: skip
    cases = []
    for r in rows:
        p = pv.get(r["case"], {})
        te = r.get("true_error") or {}
        cases.append({
            "case": r["case"], "group": r.get("group"),
            "status": _status(r), "status_prev": _status(p) if p else None,
            "class": m1_class(r), "class_prev": m1_class(p) if p else None,
            "deciding": m1_deciding(r), "deciding_prev": m1_deciding(p) if p else None,
            "true_max_mm": r.get("true_error_max_mm"),
            "true_max_prev_mm": p.get("true_error_max_mm"),
            "true_rms_mm": r.get("true_error_rms_mm"), "true_p99_mm": te.get("p99_mm"),
            "true_share_above": te.get("share_above_target"),
            "mesh_combined_mm": (r.get("mesh_deviation_product") or {}).get("combined_max_error"),
            "wall_s": r.get("wall_s"), "wall_prev_s": p.get("wall_s"),
            "fallback_reason": r.get("fallback_reason"), "mixed_rejected": r.get("mixed_rejected"),
            "peak_mb": r.get("peak_working_set_mb"),
        })  # fmt: skip
    rt = [r.get("runtime") or {} for r in rows]
    st = [_status(r) for r in rows]
    return {
        "n_cases": len(rows), "status": _counts(st),
        "success_rate": st.count("success") / len(rows) if rows else None,
        "success_or_warning_rate": (st.count("success") + st.count("success_with_warnings"))
        / len(rows) if rows else None,
        "timeouts": sum(r.get("status_run") == "timeout" for r in rows),
        "classes": by_class,
        "true_error": _dist_agg([r.get("true_error") for r in rows]),
        "mesh_vertex_distance": _dist_agg([r.get("mesh_vertex_distance") for r in rows]),
        "checks": _check_counts(rows),
        "result_valid_after_step": _counts([r.get("result_valid") for r in rows]),
        "runtime_s": {"reconstruction": _stats([x.get("reconstruction_s") for x in rt]),
                      "validation": _stats([x.get("validation_s") for x in rt]),
                      "wall": _stats([r.get("wall_s") for r in rows])},
        "peak_mb": {"case_process": _stats([r.get("peak_working_set_mb") for r in rows]),
                    "product": _stats([r.get("product_peak_mb") for r in rows])},
        "deciding": _counts([m1_deciding(r) for r in rows]),
        "fallback_reasons": _counts([(r.get("fallback_reason") or "")[:90] for r in rows
                                     if m1_class(r) == "faceted"]),
        "transitions": _counts([f"{c['status_prev']} -> {c['status']}" for c in cases]),
        "class_transitions": _counts([f"{c['class_prev']} -> {c['class']}" for c in cases]),
        "previous": {"n_cases": len(prev), "status": _counts([_status(r) for r in prev]),
                     "classes": _counts([m1_class(r) for r in prev]),
                     "wall": _stats([r.get("wall_s") for r in prev])},
        "cases": cases,
    }  # fmt: skip


# -- Mode 2 ---------------------------------------------------------------------------------


def m2_deciding(r: dict) -> str:
    if r.get("status") in ("timeout", "error"):
        return r["status"]
    codes = r.get("issue_codes") or []
    if "RESOURCE.VALIDATION_BUDGET" in codes:
        return "validation_budget"
    if r.get("status") == "success":
        return "none"
    v = r.get("verdicts") or {}
    fails = [c for c in CHECKS if v.get(c) == "fail"]
    if fails:
        return fails[0]
    if v.get("step_roundtrip") == "fail":
        return "step_roundtrip"
    if v.get("accuracy_target") == "fail":
        return "accuracy"
    inc = [c for c in CHECKS if v.get(c) == "inconclusive"]
    if inc:
        return f"{inc[0]}_inconclusive"
    if r.get("status") == "success_with_warnings":
        return v.get("result_class") or "local_deviation"
    return "other"


def mode2(rows: list[dict], release: dict) -> dict[str, Any]:
    pv = {c["case_id"]: c for c in release["mode2"]["coarse"]["cases"]}
    cases = []
    for r in rows:
        p = pv.get(r["case_id"], {})
        te = r.get("true_shape_error") or {}
        cases.append({
            "case": r["case_id"], "field": r.get("field"),
            "status": _status(r), "status_prev": p.get("status"),
            "deciding": m2_deciding(r),
            "true_max_mm": r.get("true_shape_error_max_mm"),
            "true_max_prev_mm": p.get("true_shape_error_max_mm"),
            "true_rms_mm": te.get("rms_mm"), "true_p95_mm": te.get("p95_mm"),
            "true_p99_mm": te.get("p99_mm"), "true_share_above": te.get("share_above_target"),
            "wall_s": r.get("wall_s"), "wall_prev_s": p.get("wall_s"), "peak_mb": r.get("peak_mib"),
        })  # fmt: skip
    ok = [r for r in rows if r.get("status") == "success"]
    rt = [r.get("runtime") or {} for r in rows]
    st = [_status(r) for r in rows]
    return {
        "n_cases": len(rows), "status": _counts(st),
        "success_rate": st.count("success") / len(rows) if rows else None,
        "true_shape_error": _dist_agg([r.get("true_shape_error") for r in rows]),
        "true_shape_error_successes": _dist_agg([r.get("true_shape_error") for r in ok]),
        "product_combined_mm": _stats([((r.get("deviation") or {}).get("combined_max_error")
                                        or {}).get("upper_mm") for r in rows]),
        "checks": _check_counts(rows),
        "runtime_s": {"reconstruction": _stats([x.get("reconstruction_s") for x in rt]),
                      "validation": _stats([x.get("validation_s") for x in rt]),
                      "wall": _stats([r.get("wall_s") for r in rows])},
        "peak_mb": _stats([r.get("peak_mib") for r in rows]),
        "deciding": _counts([m2_deciding(r) for r in rows]),
        "transitions": _counts([f"{c['status_prev']} -> {c['status']}" for c in cases]),
        "previous": {"status": release["mode2"]["coarse"]["status_counts"],
                     "wall_median_s": release["mode2"]["coarse"].get("wall_s_median")},
        "cases": cases,
    }  # fmt: skip


# -- Mode 3 ---------------------------------------------------------------------------------


def mode3(rows: list[dict], release: dict) -> dict[str, Any]:
    pv = {c["case_id"]: c for c in release["mode3"]["coarse"]["cases"]}
    cases = []
    for r in rows:
        p = pv.get(r["case_id"], {})
        ind = r.get("independent_distance") or {}
        rt = r.get("runtime") or {}
        cases.append({
            "case": r["case_id"], "split": r.get("split"),
            "status": _status(r, "run_status") if r.get("status") != "timeout" else "failed",
            "status_prev": p.get("status"),
            "deciding": r.get("deciding_criterion"), "deciding_prev": p.get("deciding_criterion"),
            "result_class": (r.get("verdicts") or {}).get("result_class"),
            "result_class_prev": p.get("result_class"),
            "eq21_max_mm": r.get("combined_max_error_mm"), "eq21_max_prev_mm": p.get("eq21_max_mm"),
            "eq21_share_above": r.get("eq21_share_above_target"),
            "ind_max_mm": ind.get("max_mm"), "ind_rms_mm": ind.get("rms_mm"),
            "ind_p95_mm": ind.get("p95_mm"), "ind_p99_mm": ind.get("p99_mm"),
            "ind_share_above": ind.get("share_above_target"),
            "S1": (r.get("verdicts") or {}).get("S1"), "S4": (r.get("verdicts") or {}).get("S4"),
            "S4_prev": p.get("S4"),
            "step_roundtrip": (r.get("verdicts") or {}).get("step_roundtrip"),
            "step_roundtrip_prev": p.get("step_roundtrip"),
            "reconstruction_s": rt.get("reconstruction_s"),
            "reconstruction_prev_s": p.get("reconstruction_s"),
            "validation_s": rt.get("validation_s"), "validation_prev_s": p.get("validation_s"),
            "wall_s": r.get("cli_wall_s") or r.get("case_wall_s"), "wall_prev_s": p.get("wall_s"),
            "peak_mb": r.get("peak_working_set_mb"),
        })  # fmt: skip
    eq = [c["eq21_max_mm"] for c in cases if c["eq21_max_mm"] is not None]
    eqp = [c["eq21_max_prev_mm"] for c in cases if c["eq21_max_prev_mm"] is not None]
    st = [c["status"] for c in cases]
    both = [c for c in cases if c["eq21_max_mm"] is not None and c["eq21_max_prev_mm"] is not None]
    return {
        "n_cases": len(rows), "status": _counts(st),
        "success_rate": st.count("success") / len(rows) if rows else None,
        "success_or_warning_rate": (st.count("success") + st.count("success_with_warnings"))
        / len(rows) if rows else None,
        "eq21_max": {"n": len(eq), "within_target": sum(x <= TARGET_MM for x in eq),
                     "stats_mm": _stats(eq),
                     "p99_over_cases_mm": float(np.percentile(eq, 99)) if eq else None},
        "eq21_max_prev": {"n": len(eqp), "within_target": sum(x <= TARGET_MM for x in eqp),
                          "stats_mm": _stats(eqp)},
        "eq21_paired": {"n": len(both),
                        "improved_over_1um": sum(c["eq21_max_mm"] < c["eq21_max_prev_mm"] - 1e-3
                                                 for c in both),
                        "worse_over_1um": sum(c["eq21_max_mm"] > c["eq21_max_prev_mm"] + 1e-3
                                              for c in both),
                        "crossed_into_target": sum(c["eq21_max_mm"] <= TARGET_MM
                                                   < c["eq21_max_prev_mm"] for c in both),
                        "crossed_out_of_target": sum(c["eq21_max_prev_mm"] <= TARGET_MM
                                                     < c["eq21_max_mm"] for c in both)},
        "eq21_share_above": _stats([c["eq21_share_above"] for c in cases]),
        "independent_distance": {
            "per_case_max_mm": _stats([c["ind_max_mm"] for c in cases]),
            "per_case_rms_mm": _stats([c["ind_rms_mm"] for c in cases]),
            "per_case_p95_mm": _stats([c["ind_p95_mm"] for c in cases]),
            "per_case_p99_mm": _stats([c["ind_p99_mm"] for c in cases]),
            "per_case_share_above": _stats([c["ind_share_above"] for c in cases])},
        "checks": _check_counts(rows),
        "runtime_s": {"reconstruction": _stats([c["reconstruction_s"] for c in cases]),
                      "validation": _stats([c["validation_s"] for c in cases]),
                      "wall": _stats([c["wall_s"] for c in cases])},
        "peak_mb": _stats([c["peak_mb"] for c in cases]),
        "deciding": _counts([c["deciding"] for c in cases]),
        "result_class": _counts([c["result_class"] for c in cases]),
        "transitions": _counts([f"{c['status_prev']} -> {c['status']}" for c in cases]),
        "previous": {"status": release["mode3"]["coarse"]["status_counts"],
                     "median_reconstruction_s":
                         release["mode3"]["coarse"].get("median_reconstruction_s"),
                     "median_validation_s": release["mode3"]["coarse"].get("median_validation_s"),
                     "median_wall_s": release["mode3"]["coarse"].get("median_wall_s")},
        "cases": cases,
    }  # fmt: skip


def previous_release(d: dict) -> dict:
    """The Mode 2 and 3 rows to compare with: ``p5_p6_release_1_4.json`` as it is, or the
    ``release_<tag>.json`` of an earlier campaign brought into its form."""
    if "coarse" in d["mode2"]:
        return d
    m2, m3 = d["mode2"], d["mode3"]

    def median(part: dict, key: str) -> float | None:
        return ((part.get("runtime_s") or {}).get(key) or {}).get("median")

    return {
        "mode2": {"coarse": {
            "status_counts": m2["status"], "wall_s_median": median(m2, "wall"),
            "cases": [{**c, "case_id": c["case"], "true_shape_error_max_mm": c.get("true_max_mm")}
                      for c in m2["cases"]]}},
        "mode3": {"coarse": {
            "status_counts": m3["status"],
            "median_reconstruction_s": median(m3, "reconstruction"),
            "median_validation_s": median(m3, "validation"),
            "median_wall_s": median(m3, "wall"),
            "cases": [{**c, "case_id": c["case"], "deciding_criterion": c.get("deciding")}
                      for c in m3["cases"]]}},
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode1", nargs="*", default=[])
    ap.add_argument("--mode2", nargs="*", default=[])
    ap.add_argument("--mode3", nargs="*", default=[])
    ap.add_argument("--mode1-prev", default="benchmarks/manifests/redesign/m10_mode1.jsonl")
    ap.add_argument("--release", default="benchmarks/manifests/p5_p6_release_1_4.json")
    ap.add_argument("--code", default="", help="commit of the run (recorded)")
    a = ap.parse_args()
    release = previous_release(json.loads((ROOT / a.release).read_text(encoding="utf-8")))
    out = {"campaign": a.tag, "target_mm": TARGET_MM, "code": a.code,
           "previous": {"mode1": a.mode1_prev, "mode2_mode3": a.release},
           "mode1": mode1(_rows(a.mode1), _rows([a.mode1_prev])),
           "mode2": mode2(_rows(a.mode2), release),
           "mode3": mode3(_rows(a.mode3), release)}  # fmt: skip
    path = ROOT / "benchmarks" / "manifests" / f"release_{a.tag}.json"
    path.write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    for m in ("mode1", "mode2", "mode3"):
        print(m, out[m]["n_cases"], out[m]["status"], out[m].get("deciding"))
    print("written", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
