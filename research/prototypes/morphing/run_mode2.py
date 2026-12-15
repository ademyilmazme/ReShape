"""Mode 2 baseline (Q31): deformed STL (correspondence withheld) -> rigid ICP + non-rigid ICP
of a nominal tessellation -> estimated nodal displacements -> the same morph as Mode 3.

The registration uses a nominal tessellation of the CAD (deflection 1 mm) as source and the
deformed STL (an independent 0.3 mm tessellation, vertex order discarded by re-reading the
file) as target. Ground truth is the exact analytic field. The "oracle" row runs the same morph
with the exact displacements on the same nodes, so the difference is the registration error.

    python research/prototypes/morphing/run_mode2.py --workers 3
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "research" / "prototypes"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

if sys.platform == "win32":  # own process only: slightly above normal on a shared machine
    import ctypes

    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)

OUT = ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results"


def run_case(task: dict) -> dict:
    import trimesh
    from rsbench.deform import make_mode2_input
    from rsbench.occ_utils import read_step, tessellate
    from trimesh.registration import icp, nricp_amberg

    from morphing.cases import make_field, split_nodes
    from morphing.evaluate import evaluate_synthetic
    from morphing.morph import Options, morph

    row = {k: v for k, v in task.items() if k != "path"}
    try:
        t0 = time.perf_counter()
        shape = read_step(task["path"])
        fld = make_field(task["field"], shape, task["amplitude"])
        stl = OUT.parent / "tmp" / f"m2_{os.getpid()}.stl"
        stl.parent.mkdir(parents=True, exist_ok=True)
        make_mode2_input(shape, fld, stl, deflection_mm=0.3, seed=1)
        target = trimesh.load(stl, process=True)  # re-read: vertex order is not the original
        nominal = tessellate(shape, 1.0, 0.3)
        src = trimesh.Trimesh(nominal.vertices.copy(), nominal.triangles.copy(), process=False)
        X = nominal.vertices
        U_true = fld.displacement(X)
        # rigid ICP (points of the source onto the target surface), then non-rigid
        T, _, cost = icp(src.vertices, target, max_iterations=50, threshold=1e-7)
        src_r = trimesh.Trimesh(trimesh.transform_points(src.vertices, T), src.faces, process=False)
        thr = max(1.0, 3.0 * task["amplitude"])
        steps = [[0.5, 0.0, 0.0, 10], [0.1, 0.0, 0.0, 10], [0.02, 0.0, 0.0, 10]]
        reg = nricp_amberg(
            src_r, target, steps=steps, distance_threshold=thr, use_vertex_normals=False
        )
        U_est = np.asarray(reg) - X
        t_reg = time.perf_counter() - t0
        err = np.linalg.norm(U_est - U_true, axis=1)
        row["registration"] = {
            "n_vertices": int(len(X)),
            "time_s": t_reg,
            "icp_cost": float(cost),
            "u_true_max": float(np.linalg.norm(U_true, axis=1).max()),
            "u_est_error_max": float(err.max()),
            "u_est_error_rms": float(np.sqrt(np.mean(err**2))),
            "u_est_error_p99": float(np.percentile(err, 99)),
            "target_float32_quantisation_mm": float(
                np.abs(
                    target.vertices.astype(np.float32).astype(np.float64) - target.vertices
                ).max()
            ),
        }
        tr, ho = split_nodes(len(X), 0.2, 1)
        opts = replace(Options(), analytic="convert", edge="J", smooth=1e-2)
        for label, U in (("mode2_registered", U_est), ("oracle_exact_nodal", U_true)):
            res = morph(shape, X[tr], U[tr], opts)
            ev = evaluate_synthetic(shape, fld, res, X[ho], eval_lin_mm=0.005, max_gt=6000)
            ev["edges"].pop("per_edge_worst", None)
            row[label] = ev
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["trace"] = traceback.format_exc()[-800:]
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-parts", type=int, default=4)
    args = ap.parse_args()
    from run_e8_synth import list_parts

    parts = [p for p in list_parts() if p["split"] == "test"][: args.max_parts]
    tasks = [
        {"part": p["id"], "family": p["family"], "path": p["path"], "field": f, "amplitude": a}
        for p in parts
        for f in ("rigid", "bending", "torsion", "combined")
        for a in (0.1, 1.0)
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "mode2.jsonl"
    done = set()
    if out.exists():
        done = {
            (r["part"], r["field"], r["amplitude"])
            for r in map(json.loads, out.read_text().splitlines())
        }
    todo = [t for t in tasks if (t["part"], t["field"], t["amplitude"]) not in done]
    print(len(todo), "tasks", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as fh:
        for i, row in enumerate(pool.imap_unordered(run_case, todo), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(i, row["part"], row["field"], row.get("error"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
