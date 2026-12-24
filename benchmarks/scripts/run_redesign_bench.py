"""Redesign benchmark: segmentation and Mode 1 on the cases of redesign_cases.json.

Each case runs in its own process with a timeout (the whole process tree is killed). Rows go
to ``benchmarks/manifests/redesign/<tag>_<job>.jsonl``; ``--summary`` writes
``redesign_<tag>_<job>.json``. The baseline is ``--tag v130`` on the v1.3.0 tree.

    python benchmarks/scripts/run_redesign_bench.py --job seg --tag v130 [--filter synth]
    python benchmarks/scripts/run_redesign_bench.py --job mode1 --tag v130
    python benchmarks/scripts/run_redesign_bench.py --job seg --tag v130 --summary
    python benchmarks/scripts/run_redesign_bench.py --job true --tag r37  # of WORKTAG's shapes

``--job true`` measures the shapes a campaign saved (WORKTAG) against the CAD again: up to report 38
the samples of faces the mesher left too far off were missing (report 39).

RESHAPE_BENCH_INTENT=1: Mode 1 with design intent (rows carry the NX feature history).
RESHAPE_BENCH_TIER=coarse: run at another target tier (default standard, as the 1.3 baseline).
RESHAPE_BENCH_WORKTAG=NAME: job folders ``mode1_<tier>_NAME`` (a campaign keeps the earlier
outputs). Rows carry P95/P99 and the share above the target of the true error and of
the mesh-vertex distance, the reconstruction/validation seconds and the product's
deviation verdict details (report 35).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks" / "manifests" / "redesign"
WORK = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "benchmarks" / "redesign"
TIMEOUT_S = {"seg": 600, "mode1": 900, "true": 600}
# the ReShape sources under test (a clean export of a tagged release for a baseline)
SRC = Path(os.environ.get("RESHAPE_BENCH_SRC", str(ROOT / "src")))
METHODS = ("v13", "partition")


def _labels(method: str, c, tc):
    """Per-triangle labels and a kind per label from the named segmentation method."""
    if method == "v13":
        sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
        from run_segmentation_bench import _regions

        labels, kinds, info = _regions(c.V, c.T, tc.surface_budget_mm,
                                       2.0 * c.sagitta_mm + 1e-4)  # fmt: skip
        return labels, kinds, {k: info.get(k) for k in ("n_groups", "timed_out")}
    from rsbench.redesign.experiment import segment_case

    return segment_case(method, c, tc)


def one_ring_boundary(V, T, gt, pr) -> dict:
    """Boundary precision / recall by length, exact and within one vertex ring."""
    import numpy as np
    from rsbench.metrics.segmentation import boundary_edges

    eg, ep = boundary_edges(T, gt), boundary_edges(T, pr)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    nbr = [set() for _ in range(len(V))]
    for a, b in np.unique(e, axis=0):
        nbr[a].add(b)
        nbr[b].add(a)

    def near(edges, other):
        ring = set(other.ravel().tolist())
        ring |= {n for v in list(ring) for n in nbr[v]}
        ok = np.array([a in ring and b in ring for a, b in edges], bool)
        length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1) if len(edges) else []
        return float(np.sum(length * ok) / max(np.sum(length), 1e-300)) if len(edges) else 1.0

    return {"boundary_precision_1ring": near(ep, eg) if len(eg) else 0.0,
            "boundary_recall_1ring": near(eg, ep) if len(ep) else 0.0}  # fmt: skip


def run_seg(case_id: str, method: str) -> dict:
    from rsbench.metrics.segmentation import segmentation_metrics
    from rsbench.redesign.cases import build, tolerance_context

    c = build(case_id, WORK / "meshes")
    tc = tolerance_context(c)
    t0 = time.perf_counter()
    labels, kinds, info = _labels(method, c, tc)
    secs = time.perf_counter() - t0
    row = {"case": case_id, "method": method, "triangles": int(len(c.T)), "seconds": secs,
           "fit_tol_mm": tc.surface_budget_mm, **c.meta, **info}  # fmt: skip
    if c.gt is not None:
        pred = {k: ("freeform" if v in ("bspline", "freeform") else v) for k, v in kinds.items()}
        rep = segmentation_metrics(c.gt, labels, mesh=(c.V, c.T), gt_types=c.gt_types,
                                   pred_types=pred)  # fmt: skip
        row.update(accuracy=rep.accuracy, mean_iou=rep.mean_iou, n_gt_faces=rep.n_gt_faces,
                   n_regions=rep.n_pred_segments, extra_segments=rep.extra_segments,
                   merged_faces=rep.merged_faces, type_accuracy=rep.type_accuracy,
                   type_accuracy_area=rep.type_accuracy_area,
                   boundary_precision=(rep.boundary or {}).get("length_precision"),
                   boundary_recall=(rep.boundary or {}).get("length_recall"),
                   **one_ring_boundary(c.V, c.T, c.gt, labels))  # fmt: skip
    counts: dict[str, int] = {}
    for v in kinds.values():
        counts[v] = counts.get(v, 0) + 1
    row["region_types"] = counts
    return row


def _topo(h) -> dict:
    return {"faces": len(h.index.faces), "edges": len(h.index.edges),
            "vertices": len(h.index.vertices), "types": h.index.surface_type_counts()}  # fmt: skip


def true_error(ref, out, target_mm: float) -> dict:
    """Distances both ways between a result and the CAD the mesh was made of, at area samples
    0.5 mm apart (at most 30 000 each way, the same choice in every campaign)."""
    import numpy as np
    from rsbench.metrics.dstats import distance_summary

    from reshape.kernel import BRepDistance
    from reshape.kernel.sampling import area_samples

    rng = np.random.default_rng(0)

    def sub(P):
        return P[rng.choice(len(P), 30000, replace=False)] if len(P) > 30000 else P

    d1 = BRepDistance(out).distance(sub(area_samples(ref, 0.5)[0])).distance
    d2 = BRepDistance(ref).distance(sub(area_samples(out, 0.5)[0])).distance
    d = np.concatenate([d1, d2])
    return {
        "true_error_max_mm": float(d.max()),
        "true_error_rms_mm": float(np.sqrt(np.mean(d * d))),
        "true_error": distance_summary(d, target_mm),
    }


def job_folder(case_id: str) -> Path:
    from rsbench.redesign.cases import TIER

    tag = os.environ.get("RESHAPE_BENCH_WORKTAG", "")
    return WORK / (f"mode1_{TIER}_{tag}" if tag else f"mode1_{TIER}") / case_id.replace(":", "_")


def run_true(case_id: str, method: str) -> dict:
    """The true error of the shape an earlier campaign saved for this case."""
    from rsbench.redesign.cases import TIER, build

    from reshape.core.tolerance import TIERS_MM
    from reshape.kernel import ShapeHandle, read_step

    c, out = build(case_id, WORK / "meshes"), job_folder(case_id) / "outputs"
    saved = (out / "result.step", out / "partial_result.step")
    step = next((p for p in saved if p.is_file()), None)
    row = {"case": case_id, "method": method, "shape": step and step.name}
    if step is not None and c.shape is not None:
        ref = ShapeHandle.from_shape(c.shape, "gt")
        row.update(true_error(ref, read_step(step).handle, TIERS_MM[TIER]))
    return row


def run_mode1(case_id: str, method: str) -> dict:
    import numpy as np
    from rsbench.metrics.continuity import edge_continuity
    from rsbench.metrics.dstats import distance_summary, runtime_split
    from rsbench.redesign.cases import TIER, build

    from reshape.api import reconstruct_mesh, step_properties
    from reshape.core.tolerance import TIERS_MM
    from reshape.kernel import BRepDistance, ShapeHandle, read_step
    from reshape.kernel.checks import analyzer_report

    c = build(case_id, WORK / "meshes")
    target = TIERS_MM[TIER]
    work = job_folder(case_id)
    t0 = time.perf_counter()
    intent = os.environ.get("RESHAPE_BENCH_INTENT") == "1"  # design intent + NX feature history
    r = reconstruct_mesh(c.stl_path, tolerance=TIER, output_dir=work, design_intent=intent)
    wall = time.perf_counter() - t0
    rec = r.report.sections.get("reconstruction") or {}
    seg = rec.get("segmentation") or {}
    row = {"case": case_id, "method": method, "triangles": int(len(c.T)), "wall_s": wall,
           "status": r.status.value, "level": rec.get("level"),
           "fallback_reason": rec.get("fallback_reason"), "regions": seg.get("n_regions"),
           "region_types": rec.get("region_types"), "verdicts": dict(r.report.verdicts),
           "issue_codes": sorted({i.code for i in r.issues}), **c.meta}  # fmt: skip
    stages = [dict(st) for st in r.report.stages]
    row["stage_seconds"] = {}
    for st in stages:
        row["stage_seconds"][st["name"]] = row["stage_seconds"].get(st["name"], 0.0) + float(
            st.get("seconds") or 0.0)  # fmt: skip
    row["runtime"] = runtime_split(stages)
    row["product_peak_mb"] = (r.report.peak_working_set_bytes or 0) / 2**20
    dev = r.report.sections.get("deviation") or {}
    row["mesh_deviation_product"] = {
        k: (dev.get(k) or {}).get("upper_mm") if isinstance(dev.get(k), dict) else dev.get(k)
        for k in ("mesh_to_result", "result_to_mesh", "combined_max_error",
                  "share_of_samples_above_target", "verdict_at_target")}  # fmt: skip
    row["mixed_rejected"] = rec.get("mixed_rejected")
    fh = r.report.sections.get("feature_history")
    if fh is not None:  # the parametric history (recon.parametric): verified features
        row["feature_history"] = {k: fh.get(k) for k in ("base", "verified", "parametric",
                                                          "features")}  # fmt: skip
    ref = ShapeHandle.from_shape(c.shape, "gt") if c.shape is not None else None
    if ref is not None:
        row["original"] = _topo(ref)
    step = r.outputs.get("step") or r.outputs.get("partial_step")
    if step is not None:
        out = read_step(step).handle  # the STEP round trip: what a CAD system reads
        row["result"] = _topo(out)
        row["result_valid"] = analyzer_report(ShapeHandle.from_shape(out.shape, "r")).valid
        row["step_volume_mm3"] = step_properties(step, eps=1e-6)["volume_mm3"]
        t = c.V[c.T]
        row["mesh_volume_mm3"] = float(
            np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
        )
        if len(out.index.faces) <= 3000:
            row["result_continuity"] = edge_continuity(out.shape, g1_tol_deg=1.0).summary()
        if ref is not None:
            row.update(true_error(ref, out, target))
        # the mesh vertices (at most 30 000, a random sample) to the STEP result, exact at the
        # vertices (the product's two-sided measure: mesh_deviation_product). Measured last and
        # only with time to spare: the case limit (TIMEOUT_S) is the same as in earlier campaigns
        if time.perf_counter() - t0 < 0.6 * TIMEOUT_S["mode1"]:
            V = np.asarray(c.V, float)
            if len(V) > 30000:
                V = V[np.random.default_rng(1).choice(len(V), 30000, replace=False)]
            row["mesh_vertex_distance"] = distance_summary(
                BRepDistance(out).distance(V).distance, target)  # fmt: skip
        else:
            row["mesh_vertex_distance"] = "skipped: case near its time limit"
    return row


def _one(case_id: str, job: str, method: str) -> None:
    sys.path[:0] = [str(ROOT / "benchmarks"), str(SRC)]
    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from run_segmentation_bench import _peak_mb

    try:
        row = {"seg": run_seg, "mode1": run_mode1, "true": run_true}[job](case_id, method)
        row["status_run"] = "ok"
    except Exception as exc:  # noqa: BLE001 - recorded per case
        row = {"case": case_id, "method": method, "status_run": "error",
               "error": f"{type(exc).__name__}: {exc}"[:400]}  # fmt: skip
    row["peak_working_set_mb"] = _peak_mb()
    print("ROW:" + json.dumps(row, default=str), flush=True)


def _worker(case_id: str, job: str, method: str) -> dict:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from rsbench.mode3_simjeb import run_tree

    cmd = [sys.executable, __file__, "--one", case_id, job, method]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{SRC}"}
    t0 = time.perf_counter()
    try:
        p = run_tree(cmd, TIMEOUT_S[job], env)
    except subprocess.TimeoutExpired:
        return {"case": case_id, "method": method, "status_run": "timeout",
                "seconds": time.perf_counter() - t0}  # fmt: skip
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line:
        return json.loads(line[4:])
    return {"case": case_id, "method": method, "status_run": "error",
            "error": (p.stderr or p.stdout)[-600:]}  # fmt: skip


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        _one(*sys.argv[2:5])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("seg", "mode1", "true"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--method", choices=METHODS, default="v13")
    ap.add_argument("--filter", default="", help="comma-separated substrings of case ids")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--budget-min", type=float, default=0.0,
                    help="job wall-time budget (0: none); a case not started by then is left "
                         "for a later run (resume)")  # fmt: skip
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows_path = OUT / f"{a.tag}_{a.job}.jsonl"
    if a.summary:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from rsbench.redesign.summary import summarise

        rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
        out = OUT.parent / f"redesign_{a.tag}_{a.job}.json"
        out.write_text(json.dumps(summarise(rows, a.job), indent=1) + "\n")
        print(out.read_text()[:3000])
        return 0
    cases = json.loads((ROOT / "benchmarks" / "manifests" / "redesign_cases.json").read_text())
    pats = [p for p in a.filter.split(",") if p]
    todo = [c for c in cases["cases"] if not pats or any(p in c for p in pats)]
    done = set()
    if rows_path.is_file():  # resume: a case already recorded is not run again
        done = {json.loads(x)["case"] for x in rows_path.read_text().splitlines() if x.strip()}
    todo = [c for c in todo if c not in done]
    print(f"{len(todo)} cases, {a.workers} workers", flush=True)
    t_end = time.perf_counter() + 60 * a.budget_min if a.budget_min > 0 else float("inf")

    def job(c):
        return None if time.perf_counter() > t_end else _worker(c, a.job, a.method)

    with ThreadPoolExecutor(a.workers) as ex, open(rows_path, "a") as fh:
        for row in ex.map(job, todo):
            if row is None:  # past the job budget: not run, not recorded
                continue
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            keys = ("accuracy", "extra_segments", "seconds", "status", "level", "wall_s",
                    "true_error_max_mm")  # fmt: skip
            print(row["case"], row.get("status_run"),
                  {k: row[k] for k in keys if k in row}, flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
