"""Aggregate the probe rows into tables and the committed manifest.

python research/prototypes/brep_update/summarize.py [--write-manifest]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "research" / "prototypes"))
RES = ROOT / "data" / "benchmarks" / "experiments" / "brep_update" / "results"
MAN = ROOT / "benchmarks" / "manifests" / "p3_brep_update_results.json"
OLD_E8 = (
    ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results" / "e8_synth_test.jsonl"
)


def load(stage: str) -> list[dict]:
    p = RES / f"p3_{stage}.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def _q(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def cell(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    s = [r["strict"] for r in ok]
    out = {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "brepcheck_valid": sum(x["brepcheck_valid"] for x in s),
        "topology_success": sum(x["topology_success"] for x in s),
        "strict_success": sum(x["strict_success"] for x in s),
        "counts_equal": sum(x["counts_equal"] for x in s),
        "self_intersection_free": sum(bool(x["self_intersection_free"]) for x in s),
    }
    st = [r["si_settle"] for r in ok if "si_settle" in r]
    out["si_flagged_cases_default_face_tol"] = sum(x["flagged_initial"] > 0 for x in st)
    out["si_flagged_cases_after_face_tol_step"] = sum(x["flagged_final"] > 0 for x in st)
    out["face_tol_max"] = max((x["face_tol_max"] for x in st), default=None)
    et = [x["tolerances"]["edge_max"] for x in s]
    vt = [x["tolerances"]["vertex_max"] for x in s]
    out["edge_tol_max"] = {"median": _q(et, 50), "max": max(et) if et else None}
    out["vertex_tol_max"] = {"median": _q(vt, 50), "max": max(vt) if vt else None}
    h = [r["geom"]["hausdorff_mm"] for r in ok if "geom" in r]
    out["hausdorff_mm"] = {"median": _q(h, 50), "max": max(h) if h else None, "n": len(h)}
    out["analytic_faces_ref"] = sum(r.get("analytic_ref", 0) for r in ok)
    out["analytic_type_kept"] = sum(r.get("analytic_type_kept", 0) for r in ok)
    old = [r["old_assembly"] for r in ok if "old_assembly" in r]
    if old:
        out["old_e8_valid"] = sum(o["e8_valid"] for o in old)
        out["old_n"] = len(old)
        out["old_strict_success"] = sum(
            bool(o.get("strict", {}).get("strict_success")) for o in old
        )
    heal = [r["heal"] for r in ok if "heal" in r]
    if heal:
        out["heal_n"] = len(heal)
        out["heal_topology_changed"] = sum(h["topology_changed"] for h in heal)
        out["heal_valid_after"] = sum(h["brepcheck_valid_after_heal"] for h in heal)
    return out


def by_config(rows: list[dict]) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[f"{r.get('edge')}/{r.get('policy')}"].append(r)
    d = {k: cell(v) for k, v in sorted(g.items())}
    d["all"] = cell(rows)
    return d


def failures(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if "error" in r:
            out.append(
                {
                    "part": r["part"],
                    "edge": r.get("edge"),
                    "policy": r.get("policy"),
                    "error": r["error"],
                }
            )
            continue
        s = r["strict"]
        if s["strict_success"]:
            continue
        why = []
        if not s["brepcheck_valid"]:
            why.append({"brepcheck": s.get("brepcheck_statuses")})
        if s["free_edges"]:
            why.append(f"free_edges={s['free_edges']}")
        if s["self_intersection_free"] is False:
            why.append("self_intersection")
        if not s["counts_equal"]:
            why.append("counts_changed")
        if not s["tol_within_tau"]:
            why.append(f"tol_max={s['tol_max']:.3g}")
        out.append(
            {
                "part": r["part"],
                "family": r["family"],
                "edge": r.get("edge"),
                "policy": r.get("policy"),
                "field": r["field"],
                "why": why,
            }
        )
    return out


def old_e8_failures() -> dict:
    """Diagnosis of the E8 failures (``diagnose_old.py``) plus the valid/invalid split."""
    f = RES / "p3_old_diag.jsonl"
    if not f.exists():
        return {}
    rows = [json.loads(ln) for ln in f.read_text().splitlines()]
    fail = [r for r in rows if r.get("e8_status") != "valid"]
    ok = [r for r in rows if r.get("e8_status") == "valid"]
    agg: Counter = Counter()
    for r in fail:
        d = r["diagnosis"]
        agg["with free edges (excl. degenerate)"] += d["free_edges"] > 0
        agg["free edges next to an analytic face"] += (
            d["free_edge_types"].get("analytic_neighbour", 0) > 0
        )
        agg["free edges on a periodic (closed) surface"] += (
            d["free_edge_types"].get("periodic_face", 0) > 0
        )
        agg["no solid"] += r["counts"]["solids"] == 0
        agg["shells != 1"] += r["counts"]["shells"] != 1
        agg["edge tolerance > 1 mm"] += d["tolerances"]["edge_max"] > 1.0
        agg["vertex count differs from reference"] += (
            r["counts"]["vertices"] != r["ref_counts"]["vertices"]
        )
        for k in d["statuses"]:
            agg[f"BRepCheck {k}"] += 1
    by_policy = Counter(f"{r['edge']}/{r['policy']}" for r in fail)
    tol_valid = [r["diagnosis"]["tolerances"]["edge_max"] for r in ok]
    return {
        "n": len(rows),
        "e8_valid": len(ok),
        "e8_failing": len(fail),
        "failing_by_config": dict(by_policy),
        "failing_diagnosis": dict(agg),
        "edge_tol_max_mm_failing": [
            min(r["diagnosis"]["tolerances"]["edge_max"] for r in fail),
            max(r["diagnosis"]["tolerances"]["edge_max"] for r in fail),
        ]
        if fail
        else None,
        "edge_tol_max_mm_of_the_valid_ones": [min(tol_valid), max(tol_valid)] if ok else None,
        "valid_ones_with_two_shells": sum(r["counts"]["shells"] != 1 for r in ok),
        "valid_ones_vertex_count_differs": sum(
            r["counts"]["vertices"] != r["ref_counts"]["vertices"] for r in ok
        ),
    }


def analytic_table(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    out = {}
    for fld in ("rigid", "uniform_expansion", "bending", "torsion"):
        rr = [r for r in ok if r["field"] == fld]
        d = cell(rr)
        sims = [r["similarity"] for r in rr if "similarity" in r]
        if sims:
            d["similarity_path"] = {
                "n": len(sims),
                "types_equal_reference": sum(s["types_equal_reference"] for s in sims),
                "strict_success": sum(s["strict"]["strict_success"] for s in sims),
                "edge_tol_max": max(s["strict"]["tolerances"]["edge_max"] for s in sims),
                "vertex_tol_max": max(s["strict"]["tolerances"]["vertex_max"] for s in sims),
                "residual_max": max(s["residual"] for s in sims),
            }
        kinds = Counter()
        for r in rr:
            for k, v in r["face_types_after"].items():
                kinds[k] += v
        d["face_types_after_total"] = dict(kinds)
        out[fld] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()
    summ = {}
    for stage in ("dev", "val", "test"):
        rows = load(stage)
        if rows:
            summ[stage] = {
                "by_config": by_config([r for r in rows if r.get("group") != "dev_fields"]),
                "failures": failures(rows),
            }
            extra = [r for r in rows if r.get("group") == "dev_fields"]
            if extra:
                summ[stage]["other_fields"] = cell(extra)
    rows = load("analytic")
    if rows:
        summ["analytic"] = {"by_field": analytic_table(rows), "failures": failures(rows)}
    summ["old_e8_assembly_test_diagnosis"] = old_e8_failures()
    print(json.dumps(summ, indent=1, default=float))
    if args.write_manifest:
        from rsbench.manifest import write_manifest

        write_manifest(MAN, {"probe": "p3_brep_update", "tau_mm": 0.01, **summ})
        print("wrote", MAN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
