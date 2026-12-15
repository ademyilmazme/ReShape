"""Glue: morph (as in E8) -> topology-preserving update -> strict checks -> geometric error."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import checks
from .update import UpdateOptions, update_topology

ROOT = Path(__file__).resolve().parents[3]
DENSITY = {"sparse": (300, 2.0), "medium": (1500, 1.0), "dense": (5000, 0.5)}
SCRATCH = ROOT / "data" / "benchmarks" / "experiments" / "brep_update" / "tmp"


def prepare(task: dict):
    """Same inputs as ``run_e8_synth.run_case``: shape, field, nodes, split, morph result."""
    from morphing.cases import make_field, make_nodes, split_nodes
    from morphing.morph import Options, morph
    from rsbench.occ_utils import read_step

    shape = read_step(task["path"])
    fld = make_field(task["field"], shape, task["amplitude"])
    n_s, defl = DENSITY[task.get("density", "medium")]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tmp = SCRATCH / f"nodes_{os.getpid()}.csv"
    seed = task.get("seed", 1)
    X, U = make_nodes(shape, fld, n_s, defl, seed, tmp)
    tr, ho = split_nodes(len(X), 0.2, seed)
    opts = replace(Options(), **{**task["options"], "analytic": "convert"})
    t0 = time.perf_counter()
    res = morph(shape, X[tr], U[tr], opts)
    return shape, fld, X, U, tr, ho, res, time.perf_counter() - t0


def global_similarity(X: np.ndarray, U: np.ndarray):
    """Umeyama similarity (scale s, rotation R, translation t) of ``X -> X + U`` and its max
    residual."""
    Y = X + U
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    S = Yc.T @ Xc / len(X)
    Uu, D, Vt = np.linalg.svd(S)
    sgn = np.sign(np.linalg.det(Uu) * np.linalg.det(Vt))
    Dm = np.diag([1, 1, sgn])
    R = Uu @ Dm @ Vt
    s = float((D * np.diag(Dm)).sum() / ((Xc**2).sum() / len(X)))
    t = my - s * R @ mx
    res = np.linalg.norm(Y - (s * X @ R.T + t), axis=1).max()
    return s, R, t, float(res)


def similarity_update(ref_shape, X, U):
    """Exact path for similarity fields (rigid motion, uniform expansion): ``gp_Trsf`` on a
    copy of the reference; every entity type and the topology are preserved by construction."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCC.Core.gp import gp_Trsf

    s, R, t, resid = global_similarity(X, U)
    A = s * R
    tr = gp_Trsf()
    tr.SetValues(*np.column_stack([A, t]).reshape(-1).tolist())
    return BRepBuilderAPI_Transform(ref_shape, tr, True).Shape(), {"scale": s, "residual": resid}


def tau_checked(shape, ref_counts, tau, ref_tol_max, n_si=None):
    return checks.strict_report(shape, ref_counts, tau, ref_tol_max, n_si)


def run_update_case(
    task: dict,
    opts: UpdateOptions,
    heal_report: bool = True,
    old_assemble: bool = False,
    similarity_path: bool = False,
) -> dict:
    """One case. Never raises: failures become rows with ``error``."""
    import traceback

    row = {k: v for k, v in task.items() if k != "options"}
    row["options"] = task["options"]
    try:
        shape, fld, X, U, tr, ho, res, t_morph = prepare(task)
        ref_counts = checks.topology_counts(shape)
        ref_tol = checks.tolerances(shape)
        ref_tol_max = max(ref_tol["edge_max"], ref_tol["vertex_max"])
        ref_types = checks.face_types(shape)
        row.update(
            ref_counts=ref_counts,
            ref_tol=ref_tol,
            ref_face_types=checks.surface_types(shape),
            time_morph_s=t_morph,
        )
        new, rep = update_topology(shape, res, X[tr], U[tr], opts)
        row["update"] = rep
        n_si = None
        if opts.settle_si and checks.brepcheck_ok(new):
            row["si_settle"] = checks.settle_face_tolerances(new, opts.tau)
            n_si = row["si_settle"]["flagged_final"]
        row["strict"] = tau_checked(new, ref_counts, opts.tau, ref_tol_max, n_si)
        after = checks.face_types(new)
        row["face_types_after"] = checks.surface_types(new)
        analytic_ref = [i for i, t in enumerate(ref_types) if t != "bspline"]
        row["analytic_ref"] = len(analytic_ref)
        row["analytic_type_kept"] = sum(after[i] == ref_types[i] for i in analytic_ref)
        if not row["strict"]["strict_success"] and heal_report:
            healed, hrep = checks.heal(new, ref_counts)
            hs = tau_checked(healed, ref_counts, opts.tau, ref_tol_max)
            hrep["strict_success_after_heal"] = hs["strict_success"]
            hrep["brepcheck_valid_after_heal"] = hs["brepcheck_valid"]
            row["heal"] = hrep
        if row["strict"]["brepcheck_valid"] and row["strict"]["volume"] > 0:
            from .evaluate_brep import geometric_error

            row["geom"] = geometric_error(new, shape, fld, res)
        if similarity_path and task["field"] in ("rigid", "uniform_expansion"):
            sim, info = similarity_update(shape, X[tr], U[tr])
            row["similarity"] = {
                **info,
                "strict": tau_checked(sim, ref_counts, opts.tau, ref_tol_max),
                "types_equal_reference": checks.face_types(sim) == ref_types,
                "face_types": checks.surface_types(sim),
            }
        if old_assemble:
            from morphing.assemble import assemble

            res_old = res
            if task["options"].get("analytic") != "convert":  # E8 morph with the analytic refit
                from morphing.morph import Options, morph

                res_old = morph(shape, X[tr], U[tr], replace(Options(), **task["options"]))
            old_shape, orep = assemble(res_old, 0.01)
            orep.pop("validity", None)
            old = {"status": orep.get("status"), "e8_valid": orep.get("status") == "valid"}
            old["free_edges_after_sewing"] = orep.get("free_edges_after_sewing")
            if old_shape is not None:
                try:
                    old["diagnosis"] = checks.diagnose_shape(old_shape)
                except Exception as exc:  # noqa: BLE001
                    old["diagnosis_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
                try:
                    old["strict"] = tau_checked(old_shape, ref_counts, opts.tau, ref_tol_max)
                except Exception as exc:  # noqa: BLE001 - old output may be a face collection
                    old["strict_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
            row["old_assembly"] = old
    except Exception as exc:  # noqa: BLE001 - report, do not stop the sweep
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        row["trace"] = traceback.format_exc()[-900:]
    return row
