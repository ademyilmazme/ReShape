"""E10 hot/cold: round trips and repeated morphing with the same Mode 3 algorithm.

(a) forward field F on the nominal CAD, then the externally supplied inverse field G on the
    deformed nodes (``rsbench.deform.make_inverse``, generated test data), morphed from the
    forward result; error versus the original CAD.
(b) k chained morphs of small increments versus one morph from the original CAD with the
    accumulated field; error growth with k.
(c) NAIVE REVERSAL, TEST DATA ONLY: the forward field negated and evaluated at the deformed
    nodes, ``v(Y) = -u(Y)`` (the exact inverse is ``v(Y) = -u(X)`` with ``Y = X + u(X)``).
    An illustration only; it is not a
    ReShape feature and no production path negates displacements.

Chained morphs use ``morph(..., base=previous_result)``: the deformed patches of the previous
result are the nominal geometry of the next one (no B-Rep is rebuilt in between; a sewn B-Rep
could not be rebuilt reliably, see README).

    python research/prototypes/morphing/run_e10.py --workers 1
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

OUT = ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results"


def exact_mesh(shape, lin: float, h: float):
    """Nominal tessellation of the ORIGINAL CAD (vertices on the exact surface), refined."""
    import trimesh
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCC.Core.Geom import Geom_BSplineSurface
    from OCC.Core.GeomConvert import geomconvert
    from OCC.Core.TopoDS import topods
    from rsbench.occ_utils import face_map

    from morphing.assoc import face_meshes, refine_mesh
    from morphing.nurbs import geom_to_patch

    conv = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    ms = face_meshes(conv, lin)
    fm = face_map(conv)
    V, T, off = [], [], 0
    for i, m in enumerate(ms):
        s = BRep_Tool.Surface(topods.Face(fm.FindKey(i + 1)))
        g = Geom_BSplineSurface.DownCast(s) or geomconvert.SurfaceToBSplineSurface(s)
        patch = geom_to_patch(Geom_BSplineSurface.DownCast(g.Copy()))
        r = refine_mesh(m, patch, h)
        V.append(r.V)
        T.append(r.T + off)
        off += len(r.V)
    return np.vstack(V), np.vstack(T), trimesh


def state_metrics(res, V0, T0, phi, Y_ho, lin=0.01, h=2.0):
    """Errors of a morph result against the exact deformed state ``phi`` (callable on points)."""
    import trimesh
    from rsbench.metrics.distance import distance_to_mesh

    from morphing.evaluate import evaluation_meshes, predicted_mesh

    pm, _ = predicted_mesh(res, evaluation_meshes(res, lin, h))
    gm = trimesh.Trimesh(phi(V0), T0, process=False)
    d_gt = np.abs(distance_to_mesh(gm.vertices, pm)[0])
    d_pr = np.abs(distance_to_mesh(pm.vertices, gm)[0])
    d_nodes = np.abs(distance_to_mesh(Y_ho, pm)[0])
    return {
        "hausdorff": float(max(d_gt.max(), d_pr.max())),
        "gt_to_pred_max": float(d_gt.max()),
        "gt_to_pred_rms": float(np.sqrt(np.mean(d_gt**2))),
        "pred_to_gt_max": float(d_pr.max()),
        "holdout_nodes_to_pred_max": float(d_nodes.max()),
        "holdout_nodes_to_pred_rms": float(np.sqrt(np.mean(d_nodes**2))),
    }


def compose(delta, k: int):
    """Exact accumulated map: ``k`` applications of ``X -> X + delta(X)``."""

    def phi(P):
        P = np.asarray(P, float)
        for _ in range(k):
            P = P + delta.displacement(P)
        return P

    return phi


def run_part(task: dict) -> dict:
    from rsbench.deform import Torsion, make_inverse
    from rsbench.occ_utils import bounding_box, read_step

    from morphing.cases import make_field, make_nodes, split_nodes
    from morphing.morph import Options, morph

    row = {k: v for k, v in task.items() if k != "path"}
    t0 = time.perf_counter()
    try:
        shape = read_step(task["path"])
        lo, hi = bounding_box(shape)
        ext = hi - lo
        cfg = json.loads((Path(__file__).resolve().parent / "tuned_config.json").read_text())
        opts = replace(Options(), **{**cfg, "analytic": "convert", "edge": "J", "assoc_tol": 1e-6})
        opts2 = replace(
            opts, assoc_tol=0.05
        )  # stage >= 2 nodes sit on a fitted, not exact, surface
        V0, T0, _ = exact_mesh(shape, 0.01, 2.0)
        tmp = OUT.parent / "tmp" / f"e10_{os.getpid()}.csv"
        tmp.parent.mkdir(parents=True, exist_ok=True)

        # ---------------- (a) round trip and (c) naive reversal ----------------
        a_rows = []
        axis_i = int(np.argmax(ext))
        rref = 0.5 * float(max(ext[[i for i in range(3) if i != axis_i]]))
        specs = [("uniform_expansion", 1.0, None)]
        for deg in (1.0, 5.0):
            specs.append(("torsion", float(rref * np.radians(deg)), deg))
        for name, amp, deg in specs:
            fld = make_field(name, shape, amp)
            if name == "torsion":
                c = 0.5 * (lo + hi)
                ax = np.eye(3)[axis_i]
                fld = Torsion(amp, rref, 0.5 * float(ext[axis_i]), ax, c)
            X, U = make_nodes(shape, fld, 1500, 1.0, 1, tmp)
            tr, ho = split_nodes(len(X), 0.2, 1)
            inv, rec = make_inverse(fld, sample=X)
            Y = X + U  # deformed node positions (exact)
            r1 = morph(shape, X[tr], U[tr], opts)
            rec_row = {
                "field": name,
                "amplitude_mm": amp,
                "angle_deg": deg,
                "inverse_record": {k: v for k, v in rec.items() if k != "note"},
                "forward": state_metrics(r1, V0, T0, lambda P, f=fld: P + f.displacement(P), Y[ho]),
            }
            for label, V in (
                ("exact_inverse", inv.displacement(Y)),
                ("naive_reversal_TEST_DATA_ONLY", -fld.displacement(Y)),
            ):  # (c): never a ReShape path
                r2 = morph(None, Y[tr], V[tr], opts2, base=r1)
                rec_row[label] = state_metrics(r2, V0, T0, lambda P: P, X[ho])
            a_rows.append(rec_row)
        row["round_trip"] = a_rows

        # ---------------- (b) repeated morphing ----------------
        b_rows = []
        for name in ("bending", "torsion"):
            for total in (2.0,):
                kmax = 4
                if name == "torsion":
                    delta = Torsion(
                        total / kmax,
                        rref,
                        0.5 * float(ext[axis_i]),
                        np.eye(3)[axis_i],
                        0.5 * (lo + hi),
                    )
                else:
                    delta = make_field(name, shape, total / kmax)
                X, _ = make_nodes(shape, delta, 1500, 1.0, 1, tmp)
                tr, ho = split_nodes(len(X), 0.2, 1)
                prev, Ycur = None, X.copy()
                chain, single = [], []
                for k in range(1, kmax + 1):
                    phi_k = compose(delta, k)
                    Uk = delta.displacement(Ycur)
                    o = opts if k == 1 else opts2
                    rk = morph(shape if prev is None else None, Ycur[tr], Uk[tr], o, base=prev)
                    Ycur = Ycur + Uk
                    chain.append({"k": k, **state_metrics(rk, V0, T0, phi_k, Ycur[ho])})
                    prev = rk
                    rs = morph(shape, X[tr], (phi_k(X) - X)[tr], opts)
                    single.append({"k": k, **state_metrics(rs, V0, T0, phi_k, phi_k(X)[ho])})
                b_rows.append(
                    {
                        "field": name,
                        "total_amplitude_mm": total,
                        "steps": kmax,
                        "chained": chain,
                        "single_from_original": single,
                    }
                )
        row["repeated"] = b_rows
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["trace"] = traceback.format_exc()[-800:]
    row["runtime_s"] = time.perf_counter() - t0
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--parts", nargs="+", default=None, help="part ids (default: test parts)")
    args = ap.parse_args()
    from run_e8_synth import list_parts

    parts = list_parts()
    if args.parts:
        sel = [p for p in parts if p["id"] in args.parts]
    else:
        sel = [
            p
            for p in parts
            if p["split"] == "test"
            and p["family"]
            in ("bspline_solid", "bracket", "cover_plate", "shaft", "flange", "disk", "aerofoil")
        ][:6]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "e10.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(ln)["part"] for ln in out.read_text().splitlines()}
    todo = [
        {"part": p["id"], "family": p["family"], "split": p["split"], "path": p["path"]}
        for p in sel
        if p["id"] not in done
    ]
    print(f"{len(todo)} parts to run", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as fh:
        for row in pool.imap_unordered(run_part, todo):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("done", row["part"], row.get("error"), flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
