"""Tessellation-free two-sided evaluation of a morph against the exact ground truth.

For every face the predicted surface ``S1`` and the ground-truth surface ``G = phi(S0)`` are
sampled *exactly* at Gauss-Legendre nodes in (u, v) (area-weighted by the surface element).
Four exact quantities are computed, with no mesh anywhere:

- ``pred -> gt``: distance from each predicted node to the whole ground-truth surface;
- ``gt -> pred``: distance from each ground-truth node to the whole predicted surface;
- ``corr``: material-point error |S1(u, v) - G(u, v)| (no projection; Mode 3 metric);
- stationarity residuals of every projection (certificate).
"""

from __future__ import annotations

import time

import numpy as np

from .bounds import (
    adaptive_bound,
    cell_mask,
    control_net_bound,
    covering_radius,
    error_field,
    local_ascent,
    node_grid,
    second_order,
    signed_projection,
)
from .morph_adapters import gt_faces, predicted_faces
from .param_surface import ParamSurfaceSet

#: stationarity residual (mm) below which a projection foot counts as certified
CERT_TOL = 1e-7


def _wstats(d: np.ndarray, w: np.ndarray) -> dict:
    if len(d) == 0:
        return {"n": 0, "rms": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "n": int(len(d)),
        "rms": float(np.sqrt(np.sum(w * d * d) / np.sum(w))),
        "mean": float(np.sum(w * d) / np.sum(w)),
        "max": float(d.max()),
    }


def exact_evaluate(
    res,
    field,
    *,
    n_cells=(4, 4),
    order=3,
    n_seeds=3,
    grid=(24, 24),
    pred=None,
    gt=None,
) -> dict:
    """Exact projection and correspondence statistics. ``pred``/``gt`` may be reused."""
    t0 = time.perf_counter()
    pred = pred or predicted_faces(res, grid)
    gt = gt or gt_faces(res, field, grid)
    PS, GS = ParamSurfaceSet(pred), ParamSurfaceSet(gt)
    t_build = time.perf_counter() - t0
    d_pg, w_pg, d_gp, w_gp, corr, w_c = [], [], [], [], [], []
    rho_max, n_unc, n_pts = 0.0, 0, 0
    t_proj = 0.0
    per_face = []
    for k in range(len(pred)):
        uv, w = pred[k].quadrature(n_cells, order)
        uv2, w2 = gt[k].quadrature(n_cells, order)
        if len(uv) == 0:
            continue
        P = pred[k].eval(uv)
        G = gt[k].eval(uv)
        c = np.linalg.norm(P - G, axis=1)
        t = time.perf_counter()
        d1, r1, _, _ = GS.distance(P, n_seeds)
        Q = gt[k].eval(uv2)
        d2, r2, _, _ = PS.distance(Q, n_seeds)
        t_proj += time.perf_counter() - t
        d_pg.append(d1)
        w_pg.append(w)
        d_gp.append(d2)
        w_gp.append(w2)
        corr.append(c)
        w_c.append(w)
        rho_max = max(rho_max, float(r1.max()), float(r2.max()))
        n_unc += int((r1 > CERT_TOL).sum() + (r2 > CERT_TOL).sum())
        n_pts += len(d1) + len(d2)
        per_face.append(
            {
                "face": k,
                "corr_max": float(c.max()),
                "pg_max": float(d1.max()),
                "gp_max": float(d2.max()),
                "area": float(w.sum()),
            }
        )
    cat = np.concatenate
    s_pg, s_gp = _wstats(cat(d_pg), cat(w_pg)), _wstats(cat(d_gp), cat(w_gp))
    s_c = _wstats(cat(corr), cat(w_c))
    return {
        "pred_to_gt": s_pg,
        "gt_to_pred": s_gp,
        "correspondence": s_c,
        "hausdorff_lb": max(s_pg["max"], s_gp["max"]),
        "rms_sym": float(np.sqrt(0.5 * (s_pg["rms"] ** 2 + s_gp["rms"] ** 2))),
        "rho_max_mm": rho_max,
        "n_uncertified": n_unc,
        "n_points": n_pts,
        "seconds_build": t_build,
        "seconds_projection": t_proj,
        "seconds_total": time.perf_counter() - t0,
        "per_face": per_face,
        "n_faces": len(pred),
    }


def _local_set(gt, pf, margin: float) -> ParamSurfaceSet:
    """Ground-truth faces whose box meets the box of ``pf`` grown by ``margin`` (the nearest
    ground-truth point of a point within ``margin`` of the face can only lie on those)."""
    lo, hi = pf.box()
    keep = []
    for g in gt:
        glo, ghi = g.box()
        if np.all(glo <= hi + margin) and np.all(ghi >= lo - margin):
            keep.append(g)
    return ParamSurfaceSet(keep)


def bound_report(
    res,
    field,
    pred,
    gt,
    *,
    n_nodes=12,
    safety=3.0,
    top_faces=3,
    top_k=3,
    ascent=True,
    dense_ref=False,
) -> dict:
    """Bounds of the maximum one-sided projection error pred -> gt, per face and overall.

    Per face (exact signed projections on a node grid, ``adaptive_bound``):
      lb0 / ub0_*   node maximum and the non-adaptive bounds from the first grid
      lb / ub       after adaptive refinement (``ub`` heuristic, see ``bounds.adaptive_bound``)
      so_corr       second-order bound of the correspondence field |S1 - G| (an upper bound of the
                    distance too: e <= |S1 - G|; it is the exact Mode 3 metric and tight there)
    On the ``top_faces`` faces with the largest ``lb``: Nelder-Mead ascent (lower bound), the
    covering-radius Lipschitz bound, and optionally a 4x denser reference (best estimate of the
    true maximum).
    """
    faces = []
    for k, (pf, gf) in enumerate(zip(pred, gt, strict=True)):
        local = _local_set(gt, pf, 0.5)
        grid = node_grid(pf, n_nodes)
        cells = cell_mask(pf, grid)
        R = error_field(pf, gf, grid)
        so_corr = second_order(R, grid, cells, safety)
        local = _local_set(gt, pf, max(5 * so_corr["max_corner"], 0.2))
        ab = adaptive_bound(
            pf,
            lambda uv, pf=pf, local=local: signed_projection(pf, local, uv),
            n0=n_nodes,
            safety=safety,
        )
        faces.append({"face": k, "adaptive": ab, "so_corr": so_corr})
    worst = sorted(faces, key=lambda r: -r["adaptive"]["lb"])[:top_faces]
    for rec in worst:
        k = rec["face"]
        pf = pred[k]
        grid = node_grid(pf, n_nodes)
        cells = cell_mask(pf, grid)
        local = _local_set(gt, pf, max(5 * rec["so_corr"]["max_corner"], 0.2))
        uvn = grid.uv.reshape(-1, 2)
        ins = pf.trim(uvn) if pf.trim is not None else np.ones(len(uvn), bool)
        d = local.distance(pf.eval(uvn[ins]))[0]
        rec["lipschitz_unit_ub"] = float(d.max()) + covering_radius(pf, grid, cells)

        def e(u, pf=pf, local=local):
            return float(local.distance(pf.eval(u[None]))[0][0])

        if ascent:
            v, _, nev = local_ascent(e, pf, uvn[ins][np.argsort(-d)[:top_k]], grid, maxiter=60)
            rec["ascent_max"], rec["ascent_evals"] = float(v), nev
        if dense_ref:
            gd = node_grid(pf, 4 * n_nodes)
            ud = gd.uv.reshape(-1, 2)
            insd = pf.trim(ud) if pf.trim is not None else np.ones(len(ud), bool)
            dd = local.distance(pf.eval(ud[insd]))[0]
            v2, _, _ = local_ascent(e, pf, ud[insd][np.argsort(-dd)[:top_k]], gd, maxiter=100)
            rec["dense_ascent_max"] = float(max(v2, dd.max()))
            rec["dense_node_max"] = float(dd.max())
    ad = [r["adaptive"] for r in faces]
    return {
        "faces": faces,
        "lb_node0": max(a["lb0"] for a in ad),
        "lb_adaptive": max(a["lb"] for a in ad),
        "lb_ascent": max([a["lb"] for a in ad] + [r.get("ascent_max", 0.0) for r in worst]),
        "ub0_second_order": max(a["ub0_second_order"] for a in ad),
        "ub0_field_lipschitz": max(a["ub0_field_lipschitz"] for a in ad),
        "ub_adaptive": max(a["ub"] for a in ad),
        "all_converged": all(a["converged"] for a in ad),
        "ub_lipschitz_unit_worst_faces": max(r["lipschitz_unit_ub"] for r in worst),
        "ub_corr_second_order": max(r["so_corr"]["ub"] for r in faces),
        "evals_total": sum(a["evals"] for a in ad),
        "reference_max": max(
            [r.get("dense_ascent_max", 0.0) for r in worst] + [a["lb"] for a in ad]
        ),
        "control_net": control_net_bound(res, field),
    }


def reverse_and_correspondence_bounds(res, field, pred, gt, *, n_nodes=12, n_corr=24) -> dict:
    """Bounds for the other direction (gt -> pred) and for the correspondence metric.

    - ``reverse``: ``adaptive_bound`` of the signed projection of the *ground-truth* surface onto
      the predicted surface (the one-sided distances are not symmetric in general).
    - ``corr``: adaptive bound of ``|S1 - G|`` (no projection, cheap, so a finer grid is used);
      for affine fields also the rigorous local control-net bound.
    """
    from .bounds import control_net_bound_local

    PS_all = pred
    rev, corr = [], []
    for k, (pf, gf) in enumerate(zip(pred, gt, strict=True)):
        local = _local_set(PS_all, gf, 0.5)
        ab = adaptive_bound(
            gf, lambda uv, gf=gf, local=local: signed_projection(gf, local, uv), n0=n_nodes
        )
        rev.append(
            {
                "face": k,
                "lb": ab["lb"],
                "ub": ab["ub"],
                "evals": ab["evals"],
                "converged": ab["converged"],
            }
        )
        ac = adaptive_bound(
            pf,
            lambda uv, pf=pf, gf=gf: np.linalg.norm(pf.eval(uv) - gf.eval(uv), axis=1),
            n0=n_corr,
            depth=6,
            gap_abs=1e-6,
            gap_rel=0.01,
        )
        corr.append(
            {
                "face": k,
                "lb": ac["lb"],
                "ub": ac["ub"],
                "evals": ac["evals"],
                "converged": ac["converged"],
            }
        )
    cn = control_net_bound_local(res, field, pred)
    return {
        "reverse": rev,
        "reverse_lb": max(r["lb"] for r in rev),
        "reverse_ub": max(r["ub"] for r in rev),
        "corr": corr,
        "corr_lb": max(r["lb"] for r in corr),
        "corr_ub": max(r["ub"] for r in corr),
        "control_net_local": cn,
    }
