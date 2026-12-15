"""Aggregate the JSONL results of the E8 / E10 / Mode 2 runs into tables (printed) and the
committed JSON manifests.

    python research/prototypes/morphing/summarize.py dev          # tuning tables
    python research/prototypes/morphing/summarize.py manifests    # writes benchmarks/manifests
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
import numpy as np  # noqa: E402

RES = ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results"


def load(name: str) -> list[dict]:
    p = RES / name
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def mx(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.max(xs)) if xs else None


def synth_row(r: dict) -> dict | None:
    """Flat record of the metrics used in the tables."""
    m = r.get("metrics")
    if not m:
        return None
    e = m["edges"]
    return {
        "hausdorff": m["hausdorff_mm"],
        "recon_max": m["reconstruction_gt_to_pred"]["max"],
        "recon_rms": m["reconstruction_gt_to_pred"]["rms"],
        "overhang_max": m["reconstruction_pred_to_gt"]["max"],
        "corr_rms": m["gt_correspondence"]["rms"],
        "corr_max": m["gt_correspondence"]["max"],
        "ho_corr_rms": m["holdout_correspondence"]["rms"],
        "ho_corr_max": m["holdout_correspondence"]["max"],
        "lost_p99": m["lost_face_local"]["p99"],
        "lost_max": m["lost_face_local"]["max"],
        "P": m["lost_face_local"]["P"],
        "u_max": m["max_abs_u"],
        "gap_max": e.get("gap_max_mm"),
        "g1_abs_max": e.get("g1_edges_angle_max_deg"),
        "g1_err_max": e.get("angle_error_max_deg"),
        "edge_pt_err": e.get("edge_point_error_max_mm"),
        "runtime": r["perf"]["runtime_s"],
        "ws_mb": r["perf"]["peak_working_set_bytes"] / 2**20,
        "n_unknowns": r["stats"]["n_unknowns"],
        "n_nodes": r["n_nodes"],
        "tiers": m["tiers_hausdorff"],
        "chord": m.get("eval_mesh_chord_error_max_mm"),
    }


def cfg_key(o: dict) -> str:
    return json.dumps(o, sort_keys=True)


def dev_tables() -> dict:
    rows = [r for r in load("e8_synth_dev.jsonl")]
    out: dict = {}
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], cfg_key(r["options"]))].append(r)
    for (grp, key), rs in sorted(by.items()):
        flat = [synth_row(r) for r in rs if synth_row(r)]
        out.setdefault(grp, []).append(
            {
                "options": json.loads(key),
                "n_runs": len(rs),
                "n_failed": len(rs) - len(flat),
                "median_recon_max": med([f["recon_max"] for f in flat]),
                "median_hausdorff": med([f["hausdorff"] for f in flat]),
                "median_corr_rms": med([f["corr_rms"] for f in flat]),
                "median_gap_max": med([f["gap_max"] for f in flat]),
                "median_g1_err_max": med([f["g1_err_max"] for f in flat]),
                "max_recon_max": mx([f["recon_max"] for f in flat]),
            }
        )
    return out


def print_dev() -> None:
    for grp, items in dev_tables().items():
        print(f"\n== {grp}")
        for it in items:
            f = lambda v: "-" if v is None else f"{v:.4g}"  # noqa: E731
            print(
                f"{json.dumps(it['options']):<110} n={it['n_runs']:>2} fail={it['n_failed']} "
                f"recon_med={f(it['median_recon_max'])} haus_med={f(it['median_hausdorff'])} "
                f"corr_rms_med={f(it['median_corr_rms'])} gap_med={f(it['median_gap_max'])} "
                f"g1err_med={f(it['median_g1_err_max'])} recon_maxmax={f(it['max_recon_max'])}"
            )


def print_simjeb_dev() -> None:
    rows = load("e8_simjeb_dev.jsonl")
    for r in rows:
        if "error" in r:
            print(r["model"], r["options"], "ERROR", r["error"])
            continue
        print(
            r["model"],
            json.dumps(r["options"]),
            f"corr_rms={r['corr_rms']:.4g} "
            f"corr_max={r['corr_max']:.4g} recon_rms={r['recon_rms']:.4g} "
            f"recon_max={r['recon_max']:.4g} gap_max={r['gap_max']:.4g} "
            f"g1chg={r['g1_edges_angle_change_max_deg']:.3g} t={r['perf']['runtime_s']:.0f}s",
        )


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if what == "dev":
        print_dev()
    elif what == "simjeb_dev":
        print_simjeb_dev()
