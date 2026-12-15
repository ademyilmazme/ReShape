"""E2: per-mesh-edge classification (Q1, Q4, Q19).

Run from the repository root (activated env):
    python research/prototypes/edges_segmentation/run_e2.py
Writes benchmarks/manifests/e2_edge_results.json and data/benchmarks/experiments/edges_segmentation/
e2_*.json (raw per part and setting records).

Protocol: every parameter is chosen on parts of split ``dev`` (ranking) and ``val`` (selection among
the three best on dev). Test parts are evaluated once, with the selected parameters. The dedicated
shallow-angle parts (split ``analysis``) are never used for tuning.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "benchmarks", REPO / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from rsbench.manifest import DATA_ROOT, MANIFEST_ROOT, write_manifest  # noqa: E402

from edges_segmentation import catalogue as cat  # noqa: E402
from edges_segmentation import e2  # noqa: E402
from edges_segmentation import evaluation as ev  # noqa: E402

OUT = DATA_ROOT / "experiments" / "edges_segmentation"
TUNE_SETTINGS = [
    "lin0.005_ang0.5",
    "lin0.05_ang0.5",
    "lin0.3_ang0.5",
    "lin1_ang0.5",
    "lin0.05_ang0.1",
    "lin0.05_ang0.4",
    "lin0.05_ang0.8",
    "rel0.002_ang0.5",
]
TA_LEVELS = {
    "cap_deg": [20, 30, 45, 60, 90],
    "rho": [0.2, 0.3, 0.4, 0.5],
    "tang_rel": [0.15, 0.25, 0.35, 0.5],
    "gauss_deg": [1.0, 2.0, 4.0],
    "patch_cap_deg": [10, 20, 30, 45],
    "kappa": [4, 8, 16, 32],
    "patch_k": [3, 6, 12],
    "beta_deg": [10, 20, 35],
    "alpha_flat_deg": [0.1, 0.25, 0.5, 1.0],
    "width_ratio": [1.25, 1.5, 2.5],
}
SMI_H = (1, 2, 3)
N_PROC = 10


def run_tasks(tasks):
    ctx = mp.get_context("spawn")
    with ctx.Pool(N_PROC) as pool:
        return list(pool.imap_unordered(e2.part_task, tasks, chunksize=1))


def add_conf(a, b):
    return np.asarray(a) + np.asarray(b)


def pooled(results, split, config, key="conf", per="setting"):
    """Sum 3x3 confusion over parts of ``split``, grouped by setting (or family)."""
    out: dict[str, np.ndarray] = {}
    for r in results:
        if r["split"] != split:
            continue
        for sname, m in r["meshes"].items():
            e = m["configs"].get(config)
            if e is None:
                continue
            k = sname if per == "setting" else r["family"]
            out[k] = out.get(k, 0) + np.asarray(e[key])
    return out


def macro_sharp_f1(results, split, config):
    per = pooled(results, split, config)
    vals = []
    for c in per.values():
        f = ev.binary_sharp(c)["f1"]
        if np.isfinite(f):
            vals.append(f)
    return float(np.mean(vals)) if vals else float("nan")


def score_table(results, configs):
    rows = {}
    for c in configs:
        rows[c] = {
            "dev": macro_sharp_f1(results, "dev", c),
            "val": macro_sharp_f1(results, "val", c),
        }
    return rows


def pick(rows: dict) -> str:
    top = sorted(rows, key=lambda c: -rows[c]["dev"])[:3]
    return max(top, key=lambda c: rows[c]["val"])


def tuning_tasks(specs, parts):
    return [(r, TUNE_SETTINGS, specs, False) for r in parts]


def tune(cats, spec_of):
    tune_parts = [r for r in cats if r["split"] in ("dev", "val")]

    def register(spec):
        spec_of[e2.spec_name(spec)] = spec
        return e2.spec_name(spec)

    # ---- phase 1a: thresholds and SmI
    specs = [{"kind": "thr", "deg": t} for t in e2.THR_GRID]
    specs += [{"kind": "smi", "h": h, "thr": t} for h in SMI_H for t in e2.SMI_GRID]
    specs += [{"kind": "smi", "h": h, "thr": "merit"} for h in SMI_H]
    for s in specs:
        register(s)
    t0 = time.perf_counter()
    res = run_tasks(tuning_tasks(specs, tune_parts))
    print(f"phase 1a (thr + smi): {time.perf_counter() - t0:.0f} s", flush=True)
    names_thr = [e2.spec_name(s) for s in specs if s["kind"] == "thr"]
    rows_thr = score_table(res, names_thr)
    sel_thr = pick(rows_thr)
    sel_smi, rows_smi = {}, {}
    for h in SMI_H:
        names = [
            e2.spec_name(s)
            for s in specs
            if s["kind"] == "smi" and s["h"] == h and s["thr"] != "merit"
        ]
        rows = score_table(res, names)
        rows_smi[h] = rows
        sel_smi[h] = pick(rows)
    merit_scores = score_table(res, [f"smi_h{h}_merit" for h in SMI_H])
    # ---- phase 1b: tessellation-aware, one parameter at a time, then around the optimum
    base: dict = {}
    ta_rows: dict[str, dict] = {}

    def eval_ta(param_sets):
        ss = [{"kind": "ta", "params": ps} for ps in param_sets]
        for s in ss:
            register(s)
        r = run_tasks(tuning_tasks(ss, tune_parts))
        rows = score_table(r, [e2.spec_name(s) for s in ss])
        ta_rows.update(rows)
        return rows

    t0 = time.perf_counter()
    for rnd in (1, 2):
        sets = [dict(base)]
        for k, levels in TA_LEVELS.items():
            for v in levels:
                if base.get(k) != v:
                    sets.append({**base, k: v})
        rows = eval_ta(sets)
        best_by_param = {}
        ref = rows[e2.spec_name({"kind": "ta", "params": base})]["dev"]
        for k in TA_LEVELS:
            cand = [
                (rows[e2.spec_name({"kind": "ta", "params": {**base, k: v}})]["dev"], v)
                for v in TA_LEVELS[k]
                if base.get(k) != v
            ]
            sc, v = max(cand)
            if sc > ref + 1e-4:
                best_by_param[k] = v
        combined = {**base, **best_by_param}
        eval_ta([combined])
        # keep the better of the combination and the best single change
        order = sorted(ta_rows, key=lambda c: -ta_rows[c]["dev"])
        best_spec = spec_of[order[0]]["params"]
        print(f"  TA round {rnd}: best dev {ta_rows[order[0]]['dev']:.4f} {best_spec}", flush=True)
        if best_spec == base:
            break
        base = dict(best_spec)
    print(f"phase 1b (ta): {time.perf_counter() - t0:.0f} s", flush=True)
    sel_ta = pick({c: ta_rows[c] for c in ta_rows})
    selected = {
        "dihedral_threshold": sel_thr,
        "tessellation_aware": sel_ta,
        **{f"smi_h{h}": sel_smi[h] for h in SMI_H},
        **{f"smi_h{h}_merit": f"smi_h{h}_merit" for h in SMI_H},
    }
    print("selected:", selected, flush=True)
    return selected, rows_thr, rows_smi, merit_scores, ta_rows


def main() -> int:
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cats = cat.catalogue()
    spec_of: dict[str, dict] = {}
    cache = OUT / "e2_tuning.json"
    if "--reuse-tuning" in sys.argv and cache.exists():
        c = json.loads(cache.read_text())
        selected, rows_thr, merit_scores, ta_rows = (
            c["selected"],
            c["rows_thr"],
            c["merit_scores"],
            c["ta_rows"],
        )
        rows_smi = {int(k): v for k, v in c["rows_smi"].items()}
        spec_of = c["spec_of"]
    else:
        selected, rows_thr, rows_smi, merit_scores, ta_rows = tune(cats, spec_of)
        cache.write_text(
            json.dumps(
                {
                    "selected": selected,
                    "rows_thr": rows_thr,
                    "rows_smi": rows_smi,
                    "merit_scores": merit_scores,
                    "ta_rows": ta_rows,
                    "spec_of": spec_of,
                }
            )
        )

    # untuned reference: the default rule constants (no dev/val selection)
    default_spec = {"kind": "ta", "params": {}}
    spec_of[e2.spec_name(default_spec)] = default_spec
    selected["tessellation_aware_default"] = e2.spec_name(default_spec)
    # ---- phase 2: final evaluation of the selected configurations on all parts
    final_specs = [spec_of[v] for v in dict.fromkeys(selected.values())]
    settings = [s.name for s in cat.SETTINGS]
    t0 = time.perf_counter()
    shallow = cat.shallow_parts()
    tasks = [(r, settings, final_specs, True) for r in cats + shallow]
    final = run_tasks(tasks)
    print(f"phase 2 (final, all settings): {time.perf_counter() - t0:.0f} s", flush=True)
    (OUT / "e2_final_records.json").write_text(json.dumps(final))
    manifest = build_manifest(
        final, selected, rows_thr, rows_smi, merit_scores, ta_rows, spec_of, cats
    )
    manifest["runtime_s"] = round(time.perf_counter() - t_start, 1)
    write_manifest(MANIFEST_ROOT / "e2_edge_results.json", manifest)
    print(f"done in {time.perf_counter() - t_start:.0f} s")
    return 0


def reliable_kink(table: dict, level: float = 0.95) -> dict:
    """Per kink kind and setting: smallest angle phi such that the sharp-recall of the kink edges
    is >= ``level`` for phi and for every larger tested angle (None if never reached)."""
    out: dict = {}
    for kind in ("plane", "arc"):
        variants = [v for k, v in table.items() if k.startswith(kind + ":")]
        settings = sorted({s for v in variants for d in v.values() for s in d})
        out[kind] = {}
        for s in settings:
            rec = {}
            for phi in sorted({float(p) for v in variants for p in v}):
                tot = sharp = 0
                for v in variants:
                    c = v.get(f"{phi:g}", {}).get(s)
                    if c:
                        tot += sum(c)
                        sharp += c[1]
                if tot:
                    rec[phi] = sharp / tot
            ok = None
            for phi in sorted(rec, reverse=True):
                if rec[phi] >= level:
                    ok = phi
                else:
                    break
            out[kind][s] = {"smallest_phi_deg": ok, "recall_by_phi": rec}
    return out


def summarise(conf):
    conf = np.asarray(conf)
    return {
        "confusion": conf.tolist(),
        "per_class": ev.class_prf(conf),
        "sharp_vs_smooth": ev.binary_sharp(conf),
        "n_edges": int(conf.sum()),
    }


def build_manifest(final, selected, rows_thr, rows_smi, merit_scores, ta_rows, spec_of, cats):
    split_counts = {}
    for r in cats:
        split_counts[r["split"]] = split_counts.get(r["split"], 0) + 1
    shallow = [r for r in final if r["split"] == "analysis"]
    family = [r for r in final if r["split"] != "analysis"]
    results: dict = {}
    for label, cfg in selected.items():
        entry: dict = {"config": cfg, "spec": spec_of[cfg]}
        for split in ("dev", "val", "test"):
            per = pooled(family, split, cfg)
            entry[f"{split}_pooled"] = summarise(sum(per.values())) if per else None
        for split in ("test", "dev+val"):
            keys = (split,) if split != "dev+val" else ("dev", "val")
            by_set: dict = {}
            by_fam: dict = {}
            for k in keys:
                for s_, c in pooled(family, k, cfg).items():
                    by_set[s_] = by_set.get(s_, 0) + c
                for f_, c in pooled(family, k, cfg, per="family").items():
                    by_fam[f_] = by_fam.get(f_, 0) + c
            entry[f"by_setting_{split}"] = {k_: summarise(v) for k_, v in by_set.items()}
            entry[f"by_family_{split}"] = {k_: summarise(v) for k_, v in by_fam.items()}
        for key in ("facets", "aspect", "dihedral"):
            for split in ("test", "dev+val"):
                keys = (split,) if split != "dev+val" else ("dev", "val")
                acc: dict = {}
                acc_set: dict = {}
                for r in family:
                    if r["split"] not in keys:
                        continue
                    for sname, m in r["meshes"].items():
                        e = m["configs"].get(cfg)
                        if e is None:
                            continue
                        for b, c in e[key].items():
                            acc[b] = acc.get(b, 0) + np.asarray(c)
                            acc_set.setdefault(b, {})
                            acc_set[b][sname] = acc_set[b].get(sname, 0) + np.asarray(c)
                entry[f"by_{key}_{split}"] = {b: summarise(c) for b, c in acc.items()}
                if key == "facets":
                    entry[f"by_facets_x_setting_{split}"] = {
                        b: {s_: summarise(c) for s_, c in d.items()} for b, d in acc_set.items()
                    }
        # dedicated shallow-angle parts: kink-edge detection
        table: dict = {}
        for r in shallow:
            phi = float(r["part_id"].split("_")[2])
            kind = "plane" if r["family"] == "shallow_plane" else "arc"
            variant = r["part_id"].split("_", 3)[3] if kind == "arc" else r["part_id"].split("_")[3]
            for sname, m in r["meshes"].items():
                e = m["configs"].get(cfg)
                if e is None or "kink" not in e:
                    continue
                k = f"{kind}:{variant}"
                d = table.setdefault(k, {}).setdefault(f"{phi:g}", {})
                d[sname] = e["kink"]
        entry["shallow_kink_pred_counts"] = table
        entry["smallest_reliable_kink_deg"] = reliable_kink(table)
        for k in [k for k in entry if k.startswith("by_facets_x_setting")]:
            del entry[k]
        for k in (
            "shallow_kink_pred_counts",
            "by_family_dev+val",
            "by_setting_dev+val",
            "by_facets_dev+val",
            "by_aspect_dev+val",
        ):
            entry.pop(k, None)
        if label == "tessellation_aware_default":
            for k in ("by_family_test", "by_facets_test", "by_aspect_test"):
                entry.pop(k, None)
        if label not in (
            "dihedral_threshold",
            "tessellation_aware",
            "tessellation_aware_default",
            "smi_h2",
        ):
            for k in [k for k in entry if k.startswith(("by_facets", "by_aspect", "by_dihedral"))]:
                del entry[k]
            entry.pop("by_family_test", None)
            entry.pop("smallest_reliable_kink_deg", None)
        results[label] = entry
    settings_meta = {}
    for s in cat.SETTINGS:
        p99, med, tang, tri = [], [], [], []
        for r in family:
            m = r["meshes"].get(s.name)
            if m is None:
                continue
            tri.append(m["n_triangles"])
            if m["interior_alpha_p99_deg"] is not None:
                p99.append(m["interior_alpha_p99_deg"])
                med.append(m["interior_alpha_median_deg"])
            if m["tangent_alpha_median_deg"] is not None:
                tang.append(m["tangent_alpha_median_deg"])
        settings_meta[s.name] = {
            "linear_mm": s.linear_mm,
            "angular_rad": s.angular_rad,
            "relative": s.relative,
            "median_triangles": float(np.median(tri)),
            "interior_facet_angle_median_of_part_medians_deg": float(np.median(med)),
            "interior_facet_angle_p99_median_over_parts_deg": float(np.median(p99)),
            "interior_facet_angle_p99_max_over_parts_deg": float(np.max(p99)),
            "tangent_edge_angle_median_deg": float(np.median(tang)) if tang else None,
        }
    return {
        "experiment": "E2",
        "questions": ["Q1", "Q4", "Q19"],
        "protocol": {
            "ground_truth": "per mesh edge from the B-Rep: interior (same face), "
            "sharp (measured C0), tangent (measured G1); generator measured continuity, "
            "not the kernel-encoded flag",
            "tuning": "dev ranks, val selects among the 3 best on dev; test evaluated once",
            "tuning_objective": "macro over tessellation settings of sharp-vs-smooth F1",
            "tuning_settings": TUNE_SETTINGS,
            "n_parts_per_split": split_counts,
            "per_family": cat.PER_FAMILY,
            "ta_param_levels": TA_LEVELS,
            "smi_note": "vertex normal = area-weighted triangle normals (no medial quadric)",
        },
        "settings": settings_meta,
        "selected": selected,
        "tuning_scores": {
            "dihedral_threshold": rows_thr,
            "smi": {str(h): rows for h, rows in rows_smi.items()},
            "smi_merit": merit_scores,
            "tessellation_aware": ta_rows,
        },
        "results": results,
    }


if __name__ == "__main__":
    raise SystemExit(main())
