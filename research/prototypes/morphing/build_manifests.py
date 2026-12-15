"""Aggregate the experiment JSONL files into the committed manifests.

    python research/prototypes/morphing/build_manifests.py

Writes ``benchmarks/manifests/e8_morphing_results.json`` and ``e10_hot_cold_results.json``
(aggregates and compact rows only; raw rows stay under data/benchmarks/experiments/morphing/).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from rsbench.manifest import MANIFEST_ROOT, environment_record, write_manifest  # noqa: E402
from summarize import load, med, mx, synth_row  # noqa: E402

TIERS = ("ultra_precision", "high_precision", "engineering", "standard", "coarse")


def q(xs, p):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.percentile(xs, p)) if xs else None


def agg(
    flat: list[dict],
    keys=(
        "hausdorff",
        "recon_max",
        "corr_rms",
        "corr_max",
        "ho_corr_max",
        "lost_p99",
        "P",
        "gap_max",
        "g1_err_max",
        "g1_abs_max",
    ),
) -> dict:
    out = {"n": len(flat)}
    for k in keys:
        v = [f[k] for f in flat]
        out[k] = {"median": med(v), "p90": q(v, 90), "max": mx(v)}
    tc = {t: Counter(f["tiers"][t] for f in flat) for t in TIERS}
    out["tier_verdicts_hausdorff"] = {t: dict(c) for t, c in tc.items()}
    return out


def synthetic_summary(rows: list[dict]) -> dict:
    ok = [(r, synth_row(r)) for r in rows if "error" not in r]
    fail = [r for r in rows if "error" in r]
    out: dict = {
        "n_rows": len(rows),
        "n_failed": len(fail),
        "failures": Counter(r["error"][:90] for r in fail).most_common(5),
    }
    main = [(r, f) for r, f in ok if r["group"] == "main"]
    for split in ("test", "val"):
        sub = [(r, f) for r, f in main if r["split"] == split]
        if not sub:
            continue
        d: dict = {"all": agg([f for _, f in sub])}
        for fld in sorted({r["field"] for r, _ in sub}):
            for amp in sorted({r["amplitude"] for r, _ in sub if r["field"] == fld}):
                x = [f for r, f in sub if r["field"] == fld and r["amplitude"] == amp]
                d[f"{fld}@{amp}"] = agg(x)
        for fam in sorted({r["family"] for r, _ in sub}):
            d[f"family:{fam}"] = agg([f for r, f in sub if r["family"] == fam])
        out[f"main_{split}"] = d
    var = [(r, f) for r, f in ok if r["group"] == "variants"]
    vd: dict = {}
    for split in ("test", "val"):
        for edge in ("none", "S", "J"):
            for pol in ("refit", "convert"):
                x = [
                    f
                    for r, f in var
                    if r["split"] == split
                    and r["options"].get("edge") == edge
                    and r["options"].get("analytic") == pol
                ]
                if x:
                    vd[f"{split}:{edge}/{pol}"] = agg(x)
    out["variants"] = vd
    # paired comparisons (same part, field, amplitude)
    pair: dict = defaultdict(dict)
    for r, f in var:
        pair[(r["part"], r["field"], r["amplitude"], r["options"].get("analytic"))][
            r["options"].get("edge")
        ] = f
    wins = {
        "J_gap_lt_none_gap": [0, 0],
        "J_g1err_lt_none": [0, 0],
        "S_gap_lt_none_gap": [0, 0],
        "J_hausdorff_lt_none": [0, 0],
        "S_hausdorff_lt_none": [0, 0],
    }
    for _, e in pair.items():
        if "none" in e and "J" in e:
            for name, k in (
                ("J_gap_lt_none_gap", "gap_max"),
                ("J_g1err_lt_none", "g1_err_max"),
                ("J_hausdorff_lt_none", "hausdorff"),
            ):
                if e["J"][k] is not None and e["none"][k] is not None:
                    wins[name][1] += 1
                    wins[name][0] += int(e["J"][k] < e["none"][k])
        if "none" in e and "S" in e:
            for name, k in (("S_gap_lt_none_gap", "gap_max"), ("S_hausdorff_lt_none", "hausdorff")):
                if e["S"][k] is not None and e["none"][k] is not None:
                    wins[name][1] += 1
                    wins[name][0] += int(e["S"][k] < e["none"][k])
    out["paired_wins_[wins,total]"] = wins
    # analytic policy by field
    pol_tab: dict = {}
    for fld in sorted({r["field"] for r, _ in var}):
        for pol in ("refit", "convert"):
            x = [
                f
                for r, f in var
                if r["field"] == fld
                and r["options"].get("analytic") == pol
                and r["options"].get("edge") == "J"
            ]
            if x:
                pol_tab[f"{fld}/{pol}"] = agg(x)
    out["analytic_policy_J"] = pol_tab
    dens = [(r, f) for r, f in ok if r["group"] == "density"]
    out["density"] = {
        d: {
            **agg([f for r, f in dens if r["density"] == d]),
            "median_nodes": med([r["n_nodes"] for r, _ in dens if r["density"] == d]),
        }
        for d in ("sparse", "medium", "dense")
        if any(r["density"] == d for r, _ in dens)
    }
    asm = [r for r in rows if r["group"] == "assembly"]
    at: dict = defaultdict(lambda: Counter())
    for r in asm:
        key = f"{r['options'].get('edge')}/{r['options'].get('analytic')}"
        if "error" in r:
            at[key]["morph_failed"] += 1
        else:
            at[key][r["assembly"]["status"]] += 1
    out["assembly_status_by_config"] = {k: dict(v) for k, v in at.items()}
    out["assembly_by_family"] = {
        fam: dict(
            Counter(r["assembly"]["status"] for r in asm if "assembly" in r and r["family"] == fam)
        )
        for fam in sorted({r["family"] for r in asm})
    }
    flat = [f for _, f in ok]
    out["runtime_s"] = {
        "median": med([f["runtime"] for f in flat]),
        "max": mx([f["runtime"] for f in flat]),
    }
    out["peak_working_set_mb"] = {
        "median": med([f["ws_mb"] for f in flat]),
        "max": mx([f["ws_mb"] for f in flat]),
    }
    out["eval_mesh_chord_error_mm"] = {
        "median": med([f["chord"] for f in flat]),
        "max": mx([f["chord"] for f in flat]),
    }
    return out


def simjeb_summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    out: dict = {
        "n_rows": len(rows),
        "n_failed": len(rows) - len(ok),
        "failures": Counter(r["error"][:90] for r in rows if "error" in r).most_common(4),
    }
    keep = (
        "model",
        "load_case",
        "scale",
        "options",
        "n_nodes",
        "n_holdout",
        "u_max",
        "u_rms_holdout",
        "corr_max",
        "corr_rms",
        "corr_p99",
        "recon_max",
        "recon_rms",
        "recon_p99",
        "gap_max",
        "gap_p99",
        "g1_edges_angle_change_max_deg",
        "eval_mesh_chord_error_max",
        "tiers_recon_max",
    )
    compact = []
    for r in ok:
        c = {k: r.get(k) for k in keep}
        c["lost_face_local_p99"] = r["lost_face_local"]["p99"]
        c["lost_face_local_P"] = r["lost_face_local"]["P"]
        c["runtime_s"] = r["perf"]["runtime_s"]
        c["peak_ws_mb"] = r["perf"]["peak_working_set_bytes"] / 2**20
        c["n_faces"] = r["stats"]["n_faces"]
        c["n_unknowns"] = r["stats"]["n_unknowns"]
        c["face_kinds"] = r["face_kinds"]
        compact.append(c)
    out["rows"] = compact
    out["validation"] = {r["model"]: r["validation"] for r in ok if r.get("validation")}
    return out


def mode2_summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    out: dict = {"n_rows": len(rows), "n_failed": len(rows) - len(ok), "rows": []}
    for r in ok:
        m2, orc = r["mode2_registered"], r["oracle_exact_nodal"]
        out["rows"].append(
            {
                "part": r["part"],
                "family": r["family"],
                "field": r["field"],
                "amplitude": r["amplitude"],
                "registration": r["registration"],
                "mode2": {k: m2[k] for k in ("hausdorff_mm",)}
                | {
                    "gt_corr_rms": m2["gt_correspondence"]["rms"],
                    "gt_corr_max": m2["gt_correspondence"]["max"],
                    "recon_gt_to_pred_max": m2["reconstruction_gt_to_pred"]["max"],
                    "gap_max": m2["edges"].get("gap_max_mm"),
                },
                "oracle": {k: orc[k] for k in ("hausdorff_mm",)}
                | {
                    "gt_corr_rms": orc["gt_correspondence"]["rms"],
                    "gt_corr_max": orc["gt_correspondence"]["max"],
                    "recon_gt_to_pred_max": orc["reconstruction_gt_to_pred"]["max"],
                    "gap_max": orc["edges"].get("gap_max_mm"),
                },
            }
        )
    return out


def e10_summary(rows: list[dict]) -> dict:
    out: dict = {"n_parts": len(rows), "parts": []}
    for r in rows:
        if "error" in r:
            out["parts"].append({"part": r["part"], "error": r["error"]})
            continue
        out["parts"].append(
            {
                "part": r["part"],
                "family": r["family"],
                "runtime_s": r["runtime_s"],
                "round_trip": r["round_trip"],
                "repeated": r["repeated"],
            }
        )
    return out


def main() -> int:
    syn = [r for ln in ("e8_synth_dev.jsonl", "e8_synth_test.jsonl") for r in load(ln)]
    dev = [r for r in syn if r.get("stage") == "dev"]
    test = [r for r in syn if r.get("stage") == "test"]
    dev_groups: dict = defaultdict(lambda: defaultdict(list))
    for r in dev:
        f = synth_row(r)
        if f:
            dev_groups[r["group"]][json.dumps(r["options"], sort_keys=True)].append(f)
    dev_tab = {
        g: [
            {
                "options": json.loads(k),
                "n": len(v),
                "median_recon_max": med([x["recon_max"] for x in v]),
                "median_hausdorff": med([x["hausdorff"] for x in v]),
                "median_corr_rms": med([x["corr_rms"] for x in v]),
                "median_gap_max": med([x["gap_max"] for x in v]),
                "median_g1_err_max": med([x["g1_err_max"] for x in v]),
            }
            for k, v in sorted(d.items())
        ]
        for g, d in dev_groups.items()
    }
    cfg_path = Path(__file__).resolve().parent / "tuned_config.json"
    payload = {
        "experiment": "E8 (Mode 3 morphing) - synthetic, SimJEB, Mode 2 baseline",
        "status": "provisional research prototype; numbers come from the scripts in "
        "research/prototypes/morphing/",
        "environment": environment_record(),
        "tuned_config": json.loads(cfg_path.read_text()) if cfg_path.exists() else None,
        "dev_tuning": dev_tab,
        "synthetic_test": synthetic_summary(test),
        "simjeb": simjeb_summary(load("e8_simjeb_test.jsonl")),
        "simjeb_dev": simjeb_summary(load("e8_simjeb_dev.jsonl")),
        "mode2": mode2_summary(load("mode2.jsonl")),
    }
    write_manifest(MANIFEST_ROOT / "e8_morphing_results.json", payload)
    p10 = {
        "experiment": "E10 hot/cold (Mode 3 morph in both directions, same algorithm)",
        "status": "provisional research prototype",
        "environment": environment_record(),
        **e10_summary(load("e10.jsonl")),
    }
    write_manifest(MANIFEST_ROOT / "e10_hot_cold_results.json", p10)
    for n in ("e8_morphing_results.json", "e10_hot_cold_results.json"):
        print(n, (MANIFEST_ROOT / n).stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
