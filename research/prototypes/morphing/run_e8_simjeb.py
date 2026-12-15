"""E8 SimJEB: Mode 3 morph with real FE nodal displacements (four load cases).

Nodes = OBJ vertices = CSV rows with ``surf > 0`` (first N rows). Hold-out: random 20 % of the
nodes, never used in the fit. Scaled fields ``s * u`` are NOT physical FE solutions; they probe
amplitude behaviour only.

    python research/prototypes/morphing/run_e8_simjeb.py --stage dev --workers 4
    python research/prototypes/morphing/run_e8_simjeb.py --stage test --workers 4 \
        --config tuned.json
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

import numpy as np  # noqa: E402

if sys.platform == "win32":  # own process only: slightly above normal on a shared machine
    import ctypes

    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)

SJ = ROOT / "data" / "benchmarks" / "subsets" / "simjeb"
OUT = ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results"
LOAD_CASES = {"ver": 5, "hor": 10, "dia": 15, "tor": 20}  # first displacement column in CSV


def load_model(mid: str):
    d = np.genfromtxt(SJ / "csv" / f"{mid}field.csv", delimiter=",", skip_header=1)
    surf = d[:, 1] > 0
    n_obj = sum(1 for ln in open(SJ / "obj" / f"{mid}.obj") if ln.startswith("v "))
    d = d[surf]
    X = d[:, 2:5].copy()
    U = {lc: d[:, c : c + 3].copy() for lc, c in LOAD_CASES.items()}
    return d[:, 0].astype(np.int64), X, U, n_obj


def validate_model(mid: str, shape, ids, X, U) -> dict:
    """Write the nodal file in the Mode 3 format and run the rsbench validator on it."""
    from rsbench.deform import read_nodal_file, validate_nodal, write_nodal_file

    path = OUT.parent / "tmp" / f"simjeb_{mid}_ver.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_nodal_file(path, ids, X, U, {"units": "mm", "source": f"SimJEB {mid} (ver)"}, digits=9)
    rep = validate_nodal(read_nodal_file(path), shape)
    out = {c.name: {"status": c.status, "message": c.message[:140]} for c in rep.checks}
    d = rep.get("node_to_cad_distance").values
    out["node_to_cad"] = {
        k: d[k] for k in ("median_mm", "p95_mm", "max_mm", "exact_max_mm") if k in d
    }
    return out


def run_case(task: dict) -> dict:
    from rsbench.metrics.distance import distance_to_mesh
    from rsbench.metrics.perf import measure
    from rsbench.occ_utils import bounding_box, read_step
    from rsbench.tolerances import InputCharacteristics, tier_report

    from morphing.evaluate import (
        _lost_face_local,
        evaluation_meshes,
        mesh_chord_error,
        predicted_mesh,
    )
    from morphing.morph import Options, morph

    row = {k: v for k, v in task.items()}
    try:
        mid = task["model"]
        shape = read_step(str(SJ / "step" / f"{mid}.stp"))
        ids, X, Uall, n_obj = load_model(mid)
        lc, s = task["load_case"], task["scale"]
        U = s * Uall[lc]
        rng = np.random.default_rng(task.get("seed", 1))
        perm = rng.permutation(len(X))
        k = int(round(0.2 * len(X)))
        ho, tr = np.sort(perm[:k]), np.sort(perm[k:])
        opts = replace(Options(), **task["options"])
        res, perf = measure(morph, shape, X[tr], U[tr], opts, trace_python=False)
        lo, hi = bounding_box(shape)
        diag = float(np.linalg.norm(hi - lo))
        Xh, Uh = X[ho], U[ho]
        ho_assoc = res.associate_nodes(Xh)
        errs, nid = [], []
        for f in np.unique(ho_assoc.face):
            sel = np.flatnonzero(ho_assoc.face == f)
            Xf = Xh[ho_assoc.node[sel]]
            pred = res.predict(int(f), Xf, np.c_[ho_assoc.u[sel], ho_assoc.v[sel]])
            errs.append(np.linalg.norm(pred - (Xf + Uh[ho_assoc.node[sel]]), axis=1))
            nid.append(np.full(len(sel), f))
        e = np.concatenate(errs)
        lin = task.get("eval_lin", 0.02)
        meshes = evaluation_meshes(res, lin, task.get("eval_h", 2.0))
        pm, _ = predicted_mesh(res, meshes)
        chord = mesh_chord_error(res, pm, Xh, ho_assoc)
        d_rec = np.abs(distance_to_mesh(Xh + Uh, pm)[0])
        # lost normal deformation (face-local) at held-out nodes
        fid = np.concatenate(nid)
        nodes_i = ho_assoc.node[
            np.concatenate([np.flatnonzero(ho_assoc.face == f) for f in np.unique(ho_assoc.face)])
        ]
        Nn = np.zeros((len(fid), 3))
        pos = 0
        for f in np.unique(ho_assoc.face):
            sel = np.flatnonzero(ho_assoc.face == f)
            fs = res.faces[int(f)]
            Nn[pos : pos + len(sel)] = fs.sign * fs.patch0.normals(ho_assoc.u[sel], ho_assoc.v[sel])
            pos += len(sel)
        lost = _lost_face_local(pm, Xh[nodes_i], Nn, Xh[nodes_i] + Uh[nodes_i], fid)
        # edges: gaps and normal-angle change (no exact field for FE data)
        gaps, dang = [], []
        for ed in res.edges:
            x0 = res.predict(ed.f0, ed.P, ed.uv0)
            x1 = res.predict(ed.f1, ed.P, ed.uv1)
            n0 = res.predict_normals(ed.f0, ed.P, ed.uv0)
            n1 = res.predict_normals(ed.f1, ed.P, ed.uv1)
            ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n0, n1), -1, 1)))
            ang0 = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ed.n0, ed.n1), -1, 1)))
            gaps.append(np.linalg.norm(x0 - x1, axis=1))
            dang.append((np.abs(ang - ang0), ed.g1))
        gp = np.concatenate(gaps) if gaps else np.zeros(1)
        g1 = np.concatenate([a for a, g in dang if g]) if any(g for _, g in dang) else np.zeros(1)
        ch = InputCharacteristics(
            max_abs_coordinate_mm=float(max(np.abs(lo).max(), np.abs(hi).max())),
            diagonal_mm=diag,
            measurement_resolution_mm=max(lin, chord),
            input_uncertainty_mm=float(res.stats["assoc_dist_max_mm"]),
        )
        row.update(
            n_nodes=int(len(X)),
            n_obj_vertices=int(n_obj),
            n_train=int(len(tr)),
            n_holdout=int(len(ho)),
            diag_mm=diag,
            holdout_unassociated=int(len(Xh) - len(np.unique(ho_assoc.node))),
            u_max=float(np.linalg.norm(Uh, axis=1).max()),
            u_rms_holdout=float(np.sqrt(np.mean(np.sum(Uh**2, axis=1)))),
            corr_max=float(e.max()),
            corr_rms=float(np.sqrt(np.mean(e**2))),
            corr_p99=float(np.percentile(e, 99)),
            recon_max=float(d_rec.max()),
            recon_rms=float(np.sqrt(np.mean(d_rec**2))),
            recon_p99=float(np.percentile(d_rec, 99)),
            lost_face_local=lost,
            eval_mesh_chord_error_max=chord,
            gap_max=float(gp.max()),
            gap_p99=float(np.percentile(gp, 99)),
            g1_edges_angle_change_max_deg=float(g1.max()),
            n_edges=len(res.edges),
            tiers_recon_max=tier_report(float(d_rec.max()), ch),
            stats=res.stats,
            timings=res.timings,
            perf=perf.to_dict(),
            face_kinds={k2: res.face_kinds().count(k2) for k2 in ("analytic", "nurbs", "none")},
        )
        if task.get("validate"):
            row["validation"] = validate_model(mid, shape, ids, X, Uall["ver"])
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["trace"] = traceback.format_exc()[-600:]
    return row


def dev_tasks() -> list[dict]:
    base = {"assoc_tol": 0.01, "rho": 4.0, "lam0": 10.0, "lam1": 1.0, "analytic": "convert"}
    grid = [
        {**base, "edge": "none", "smooth": 1e-1},
        {**base, "edge": "S", "smooth": 1e-1},
        {**base, "edge": "J", "smooth": 1e-1},
        {**base, "edge": "J", "smooth": 1e-2},
    ]
    tasks = []
    for mid in ("576", "268", "121"):
        for i, o in enumerate(grid):
            tasks.append(
                {
                    "stage": "dev",
                    "model": mid,
                    "load_case": "ver",
                    "scale": 1.0,
                    "options": o,
                    "validate": i == 0,
                }
            )
    return tasks


def test_tasks(cfg: dict, models: list[str]) -> list[dict]:
    """All four load cases for every model; scaled fields and variants for the first model."""
    tasks = []
    for k, mid in enumerate(models):
        for i, lc in enumerate(LOAD_CASES):
            tasks.append(
                {
                    "stage": "test",
                    "model": mid,
                    "load_case": lc,
                    "scale": 1.0,
                    "options": cfg,
                    "validate": i == 0,
                }
            )
        if k > 0:
            continue
        for s in (0.25, 4.0):  # scaled fields: NOT physical FE solutions
            tasks.append(
                {"stage": "test", "model": mid, "load_case": "ver", "scale": s, "options": cfg}
            )
        for edge in ("none", "S"):
            tasks.append(
                {
                    "stage": "test",
                    "model": mid,
                    "load_case": "ver",
                    "scale": 1.0,
                    "options": {**cfg, "edge": edge},
                }
            )
        other = "refit" if cfg.get("analytic") == "convert" else "convert"
        tasks.append(
            {
                "stage": "test",
                "model": mid,
                "load_case": "ver",
                "scale": 1.0,
                "options": {**cfg, "analytic": other},
            }
        )
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "test"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=["329", "552"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        tasks = dev_tasks()
    else:
        cfg = json.loads(args.config.read_text()) if args.config else {}
        cfg.setdefault("assoc_tol", 0.01)
        tasks = test_tasks(cfg, args.models)
    if args.limit:
        tasks = tasks[: args.limit]
    out = OUT / f"e8_simjeb_{args.stage}.jsonl"

    def key(t):
        return json.dumps(
            {k: t[k] for k in ("model", "load_case", "scale", "options")}, sort_keys=True
        )

    done = set()
    if out.exists():
        done = {key(json.loads(ln)) for ln in out.read_text().splitlines()}
    todo = [t for t in tasks if key(t) not in done]
    print(f"{len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as fh:
        for i, row in enumerate(pool.imap_unordered(run_case, todo), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{i}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
