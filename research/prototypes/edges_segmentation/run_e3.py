"""E3 baseline: segmentation from classified or oracle edge partitions (Q5, Q6).

Run from the repository root (activated env, after run_e2.py):
    python research/prototypes/edges_segmentation/run_e3.py
Writes benchmarks/manifests/e3_segmentation_results.json and
data/benchmarks/experiments/edges_segmentation/e3_runs.json.

No parameter is tuned for E3: tau comes from rsbench.tolerances (target tier, checked against
the input floor); the partition classifier is the E2 classifier selected on dev/val.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "benchmarks", REPO / "research" / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rsbench.manifest import DATA_ROOT, MANIFEST_ROOT, write_manifest  # noqa: E402
from rsbench.tolerances import InputCharacteristics, ToleranceTarget, floor  # noqa: E402

from edges_segmentation import catalogue as cat  # noqa: E402
from edges_segmentation import e3  # noqa: E402
from edges_segmentation import segment as sg  # noqa: E402

OUT = DATA_ROOT / "experiments" / "edges_segmentation"
SETTINGS = ["lin0.05_ang0.5", "lin1_ang0.5"]
ABLATION_SETTINGS = ["lin0.05_ang0.5"]
ALT_ORDER = ("plane", "cylinder", "cone", "sphere", "torus")
N_PROC = 10


def run_tasks(tasks):
    ctx = mp.get_context("spawn")
    with ctx.Pool(N_PROC) as pool:
        out = []
        for i, r in enumerate(pool.imap_unordered(e3.part_task, tasks, chunksize=1), 1):
            out.append(r)
            if i % 10 == 0:
                print(f"   {i}/{len(tasks)} parts", flush=True)
        return out


def seg_params(tau, **kw) -> dict:
    d = asdict(sg.SegParams(tau_mm=tau, deadline_s=30.0, **kw))
    d["type_order"] = tuple(d["type_order"])
    return d


def pick_best_classifier(m2: dict):
    """Best E2 classifier by val sharp-vs-smooth F1 (dev breaks ties); returns (label, spec)."""
    sel = m2["selected"]
    sc = m2["tuning_scores"]
    cand = {}
    cand["dihedral_threshold"] = sc["dihedral_threshold"][sel["dihedral_threshold"]]
    cand["tessellation_aware"] = sc["tessellation_aware"][sel["tessellation_aware"]]
    for h in (1, 2, 3):
        cand[f"smi_h{h}"] = sc["smi"][str(h)][sel[f"smi_h{h}"]]
        cand[f"smi_h{h}_merit"] = sc["smi_merit"][f"smi_h{h}_merit"]
    label = max(cand, key=lambda k: (cand[k]["val"], cand[k]["dev"]))
    spec = m2["results"][label]["spec"]
    return label, spec, cand


def main() -> int:
    t_start = time.perf_counter()
    m2 = json.loads((MANIFEST_ROOT / "e2_edge_results.json").read_text())
    best_label, best_spec, cand = pick_best_classifier(m2)
    ta_spec = m2["results"]["tessellation_aware"]["spec"]
    thr_spec = m2["results"]["dihedral_threshold"]["spec"]
    print("best E2 classifier on val:", best_label, flush=True)
    cats = cat.catalogue()
    # tolerance: engineering tier target, judged against the input floor (float64 CAD vertices)
    tier = ToleranceTarget.tier("engineering")
    diag = 100.0
    ch = InputCharacteristics(max_abs_coordinate_mm=200.0, diagonal_mm=diag)
    fl = floor(ch).total_mm
    taus = {"engineering": max(tier.value_mm(diag), fl)}
    taus["ultra_precision"] = max(ToleranceTarget.tier("ultra_precision").value_mm(diag), fl)
    taus["standard"] = max(ToleranceTarget.tier("standard").value_mm(diag), fl)
    partitions = [
        ("oracle", "oracle", None),
        (f"best[{best_label}]", "sharp", best_spec),
        ("ta_sharp_tangent", "sharp_tangent", ta_spec),
        ("threshold", "sharp", thr_spec),
    ]
    partitions = list({p[0]: p for p in partitions}.values())
    runs: dict[str, list] = {}

    def go(name, parts, settings, parts_spec, pdict):
        t0 = time.perf_counter()
        res = run_tasks([(r, settings, parts_spec, pdict) for r in parts])
        runs[name] = res
        print(f"{name}: {time.perf_counter() - t0:.0f} s", flush=True)

    go("primary", cats, SETTINGS, partitions, seg_params(taus["engineering"]))
    abl_parts = [r for r in cats if r["split"] == "test"]
    abl_partitions = [p for p in partitions if p[0] in ("oracle", f"best[{best_label}]")]
    go(
        "alt_type_order",
        abl_parts,
        ABLATION_SETTINGS,
        abl_partitions,
        seg_params(taus["engineering"], type_order=ALT_ORDER),
    )
    go(
        "no_facet_check",
        abl_parts,
        ABLATION_SETTINGS,
        abl_partitions,
        seg_params(taus["engineering"], facet_check=False),
    )
    for tn in ("ultra_precision", "standard"):
        go(f"tau_{tn}", abl_parts, ABLATION_SETTINGS, abl_partitions, seg_params(taus[tn]))
    (OUT / "e3_runs.json").write_text(json.dumps(runs, default=str))
    manifest = build_manifest(runs, best_label, cand, taus, partitions, cats)
    manifest["runtime_s"] = round(time.perf_counter() - t_start, 1)
    write_manifest(MANIFEST_ROOT / "e3_segmentation_results.json", manifest)
    print(f"done in {time.perf_counter() - t_start:.0f} s")
    return 0


def collect(res, splits, key_filter=None, family=None, setting=None):
    """Group run records of ``res`` by partition name."""
    out: dict[str, list] = {}
    for r in res:
        if r["split"] not in splits or (family and r["family"] != family):
            continue
        for k, v in r["runs"].items():
            s, name = k.split("|", 1)
            if setting and s != setting:
                continue
            out.setdefault(name, []).append(v)
    return out


def build_manifest(runs, best_label, cand, taus, partitions, cats):
    def agg(res, splits, **kw):
        return {n: e3.aggregate(v) for n, v in collect(res, splits, **kw).items()}

    prim = runs["primary"]
    families = sorted({r["family"] for r in prim})
    settings = sorted({k.split("|")[0] for r in prim for k in r["runs"]})
    out: dict = {
        "experiment": "E3",
        "questions": ["Q5", "Q6"],
        "scope": "segmentation only (no B-Rep building); sharp-edge partition, region growing "
        "and merging, simplest-type model selection on exact vertices",
        "protocol": {
            "tau_mm": taus,
            "primary_tau": "engineering",
            "tolerance_source": "rsbench.tolerances tier target (absolute), floor from "
            "InputCharacteristics(float64, 100 mm diagonal) taken as lower bound",
            "type_order": list(sg.F.TYPE_ORDER),
            "facet_check": "docs/research/02 section 9.3, centroid and edge midpoints",
            "settings": SETTINGS,
            "ablation_settings": ABLATION_SETTINGS,
            "best_classifier_by_val": best_label,
            "classifier_val_scores": cand,
            "partitions": [p[0] for p in partitions],
            "segment_params": {k: v for k, v in seg_params(taus["engineering"]).items()},
            "tuning": "none for E3; the E2 classifier is the one selected on dev/val",
            "abc": "skipped, see README: ABC feature labels index the vertices of the OBJ "
            "meshes, which are not in the extracted subset (stl2 STL only)",
        },
        "primary": {},
        "ablations": {},
    }
    for split in ("test", "dev", "val"):
        out["primary"][split] = {
            "pooled": agg(prim, (split,)),
            "by_setting": {s: agg(prim, (split,), setting=s) for s in settings},
            "by_family": {f: agg(prim, (split,), family=f) for f in families},
        }
    for name in ("alt_type_order", "no_facet_check", "tau_ultra_precision", "tau_standard"):
        out["ablations"][name] = {
            "val": agg(runs[name], ("val",)),
            "test": agg(runs[name], ("test",)),
        }
    out["ablations"]["primary_same_subset"] = {
        "val": {
            n: e3.aggregate(
                [
                    v
                    for r in prim
                    if r["split"] == "val"
                    for k, v in r["runs"].items()
                    if k.split("|", 1)[1] == n and k.split("|")[0] in ABLATION_SETTINGS
                ]
            )
            for n in [p[0] for p in partitions]
        },
        "test": {
            n: e3.aggregate(
                [
                    v
                    for r in prim
                    if r["split"] == "test"
                    for k, v in r["runs"].items()
                    if k.split("|", 1)[1] == n and k.split("|")[0] in ABLATION_SETTINGS
                ]
            )
            for n in [p[0] for p in partitions]
        },
    }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
