"""Evaluation of a morph against exact analytic ground truth (E8 synthetic) or FE nodes."""

from __future__ import annotations

import numpy as np
import trimesh
from rsbench.deform import DeformationField, ground_truth_samples
from rsbench.metrics.displacement import displacement_preservation
from rsbench.metrics.distance import distance_to_mesh, one_sided_stats
from rsbench.occ_utils import bounding_box
from rsbench.tolerances import InputCharacteristics, tier_report

from .assoc import face_meshes, refine_mesh
from .morph import MorphResult


def evaluation_meshes(res: MorphResult, lin_mm: float, h_mm: float):
    """Kernel tessellation (deflection ``lin_mm``) refined to edge lengths <= ``h_mm``."""
    ms = face_meshes(res.conv, lin_mm, 0.5) if res.conv is not None else res.meshes
    return [refine_mesh(m, res.faces[i].patch0, h_mm) for i, m in enumerate(ms)]


def mesh_chord_error(res: MorphResult, pm, X: np.ndarray, assoc) -> float:
    """Measurement resolution of the predicted mesh: max distance from exact predicted
    surface points (at the given associated nodes) to the mesh."""
    P = np.zeros((len(assoc.node), 3))
    for f in np.unique(assoc.face):
        sel = np.flatnonzero(assoc.face == f)
        P[sel] = res.predict(int(f), X[assoc.node[sel]], np.c_[assoc.u[sel], assoc.v[sel]])
    return float(np.abs(distance_to_mesh(P, pm)[0]).max()) if len(P) else 0.0


def predicted_mesh(res: MorphResult, meshes, field: DeformationField | None = None):
    """Mesh of the morphed surface (outward-oriented triangles) and, if a field is given, the
    exact deformed mesh (same triangles, vertices mapped by the exact field)."""
    Vp, Vg, T, off = [], [], [], 0
    spans = []
    for f, m in enumerate(meshes):
        fs = res.faces[f]
        if fs.kind == "nurbs":
            P = fs.patch0.evaluate(m.UV[:, 0], m.UV[:, 1], fs.poles1)
        elif fs.kind == "analytic":
            P = fs.fit.map_points(m.V)
        else:
            P = m.V.copy()
        t = m.T[:, [0, 2, 1]] if fs.sign < 0 else m.T
        Vp.append(P)
        if field is not None:
            Vg.append(m.V + field.displacement(m.V))
        T.append(t + off)
        spans.append((off, off + len(m.V), len(np.concatenate(T[:-1])) if len(T) > 1 else 0))
        off += len(m.V)
    pred = trimesh.Trimesh(np.vstack(Vp), np.vstack(T), process=False)
    pred.metadata["face_spans"] = spans
    gt = trimesh.Trimesh(np.vstack(Vg), np.vstack(T), process=False) if field is not None else None
    return pred, gt


def _stats(d: np.ndarray) -> dict:
    return {
        "max": float(np.max(d)) if len(d) else 0.0,
        "rms": float(np.sqrt(np.mean(d**2))) if len(d) else 0.0,
        "mean": float(np.mean(d)) if len(d) else 0.0,
        "p99": float(np.percentile(d, 99)) if len(d) else 0.0,
        "n": int(len(d)),
    }


def _lost_face_local(pm, Xn, Nn, Yd, fid) -> dict:
    """Lost normal deformation with the signed distance taken to the predicted *same face*
    only. The all-faces value of the generic metric is dominated by points whose tangential
    displacement moves the nominal point next to another deformed face."""
    spans = pm.metadata["face_spans"]
    u_n = np.einsum("ij,ij->i", Yd - Xn, Nn)
    lost = np.full(len(Xn), np.nan)
    for f, (v0, v1, t0) in enumerate(spans):
        sel = np.flatnonzero(fid == f)
        if len(sel) == 0:
            continue
        tri = pm.faces[t0 : t0 + _n_tri(spans, f, pm)]
        sub = trimesh.Trimesh(pm.vertices[v0:v1], tri - v0, process=False)
        s, _ = distance_to_mesh(Xn[sel], sub, signed=True)
        lost[sel] = u_n[sel] + s
    ok = np.isfinite(lost)
    d = np.abs(lost[ok])
    mu = np.abs(u_n[ok]).max() if ok.any() else 0.0
    return {
        "max": float(d.max()) if ok.any() else 0.0,
        "rms": float(np.sqrt(np.mean(d**2))) if ok.any() else 0.0,
        "p99": float(np.percentile(d, 99)) if ok.any() else 0.0,
        "P": float(1.0 - d.max() / mu) if mu > 0 else None,
    }


def _n_tri(spans, f, pm) -> int:
    t0 = spans[f][2]
    t1 = spans[f + 1][2] if f + 1 < len(spans) else len(pm.faces)
    return t1 - t0


def edge_metrics(res: MorphResult, field: DeformationField | None) -> dict:
    """G0 gaps and G1 normal-angle jumps of the predicted faces along nominal edges."""
    gaps, g1_err, g1_abs, exact_err = [], [], [], []
    per_edge = []
    for e in res.edges:
        x0 = res.predict(e.f0, e.P, e.uv0)
        x1 = res.predict(e.f1, e.P, e.uv1)
        n0 = res.predict_normals(e.f0, e.P, e.uv0)
        n1 = res.predict_normals(e.f1, e.P, e.uv1)
        gap = np.linalg.norm(x0 - x1, axis=1)
        ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n0, n1), -1, 1)))
        rec = {
            "edge": e.eidx,
            "g1_nominal": e.g1,
            "gap_max": float(gap.max()),
            "angle_pred_max_deg": float(ang.max()),
            "seam": e.seam,
        }
        if field is not None:
            exact = e.P + field.displacement(e.P)
            exact_err.append(
                np.maximum(np.linalg.norm(x0 - exact, axis=1), np.linalg.norm(x1 - exact, axis=1))
            )
            F = np.eye(3)[None] + field.jacobian(e.P)
            Fi = np.linalg.inv(F)
            m0 = np.einsum("nji,nj->ni", Fi, e.n0)
            m1 = np.einsum("nji,nj->ni", Fi, e.n1)
            m0 /= np.linalg.norm(m0, axis=1, keepdims=True)
            m1 /= np.linalg.norm(m1, axis=1, keepdims=True)
            ang_ex = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", m0, m1), -1, 1)))
            err = np.abs(ang - ang_ex)
            rec["angle_error_max_deg"] = float(err.max())
            g1_err.append(err)
        gaps.append(gap)
        if e.g1:
            g1_abs.append(ang)
        per_edge.append(rec)
    out: dict = {"n_edges": len(res.edges), "n_g1_nominal": sum(e.g1 for e in res.edges)}
    if gaps:
        gp = np.concatenate(gaps)
        out["gap_max_mm"] = float(gp.max())
        out["gap_rms_mm"] = float(np.sqrt(np.mean(gp**2)))
        out["gap_median_mm"] = float(np.median(gp))
    if g1_abs:
        a = np.concatenate(g1_abs)
        out["g1_edges_angle_max_deg"] = float(a.max())
        out["g1_edges_angle_mean_deg"] = float(a.mean())
    if g1_err:
        a = np.concatenate(g1_err)
        out["angle_error_max_deg"] = float(a.max())
        out["angle_error_mean_deg"] = float(a.mean())
    if exact_err:
        out["edge_point_error_max_mm"] = float(np.concatenate(exact_err).max())
    out["per_edge_worst"] = sorted(per_edge, key=lambda r: -r["gap_max"])[:3]
    return out


def evaluate_synthetic(
    shape,
    field: DeformationField,
    res: MorphResult,
    X_holdout: np.ndarray,
    *,
    gt_spacing_mm: float | None = None,
    eval_lin_mm: float = 0.005,
    eval_h_mm: float = 2.0,
    max_gt: int = 15000,
) -> dict:
    """Metrics against the exact field. Ground-truth samples are independent of the nodes."""
    lo, hi = bounding_box(shape)
    diag = float(np.linalg.norm(hi - lo))
    out: dict = {"diag_mm": diag}
    # held-out nodes: correspondence and reconstruction at node positions
    ho = res.associate_nodes(X_holdout)
    err = []
    for f in np.unique(ho.face):
        sel = np.flatnonzero(ho.face == f)
        Xf = X_holdout[ho.node[sel]]
        pred = res.predict(int(f), Xf, np.c_[ho.u[sel], ho.v[sel]])
        err.append(np.linalg.norm(pred - (Xf + field.displacement(Xf)), axis=1))
    err = np.concatenate(err) if err else np.zeros(0)
    out["holdout_correspondence"] = _stats(err)
    out["holdout_unassociated"] = int(len(X_holdout) - len(np.unique(ho.node)))
    # dense ground truth
    spacing = gt_spacing_mm or max(diag / 90.0, 0.2)
    gt = ground_truth_samples(shape, field, spacing, max_per_direction=300)
    n = len(gt.points_nominal)
    if n > max_gt:
        sel = np.random.default_rng(0).choice(n, max_gt, replace=False)
    else:
        sel = np.arange(n)
    Xn = gt.points_nominal[sel]
    Yd = gt.points_deformed[sel]
    Nn = gt.normals_nominal[sel]
    fid = gt.face_ids[sel] - 1
    pred_pos = np.zeros_like(Xn)
    for f in np.unique(fid):
        s = np.flatnonzero(fid == f)
        pred_pos[s] = res.predict(int(f), Xn[s])
    corr = np.linalg.norm(pred_pos - Yd, axis=1)
    out["gt_correspondence"] = _stats(corr)
    meshes = evaluation_meshes(res, eval_lin_mm, eval_h_mm)
    pm, gm = predicted_mesh(res, meshes, field)
    chord = mesh_chord_error(res, pm, X_holdout, ho)
    out["eval_mesh_chord_error_max_mm"] = chord
    d_gt_to_pred = distance_to_mesh(Yd, pm)[0]
    d_pred_to_gt = distance_to_mesh(pm.vertices, gm)[0]
    out["reconstruction_gt_to_pred"] = _stats(np.abs(d_gt_to_pred))
    out["reconstruction_pred_to_gt"] = _stats(np.abs(d_pred_to_gt))
    hd = max(float(np.abs(d_gt_to_pred).max()), float(np.abs(d_pred_to_gt).max()))
    out["hausdorff_mm"] = hd
    good = np.all(np.isfinite(Nn), axis=1)
    rep = displacement_preservation(Xn[good], Nn[good], (Yd - Xn)[good], predicted_surface=pm)
    out["lost_face_local"] = _lost_face_local(pm, Xn, Nn, Yd, fid)
    out["lost_deformation_max"] = rep.lost_normal_deformation_max
    out["lost_deformation_rms"] = rep.lost_normal_deformation_rms
    out["max_abs_u_n"] = rep.max_abs_u_n
    out["max_abs_u"] = rep.max_abs_u
    out["preservation_P"] = rep.preservation_ratio
    out["edges"] = edge_metrics(res, field)
    ch = InputCharacteristics(
        max_abs_coordinate_mm=float(max(np.abs(lo).max(), np.abs(hi).max())),
        diagonal_mm=diag,
        measurement_resolution_mm=max(eval_lin_mm, chord),
    )
    out["tiers_hausdorff"] = tier_report(hd, ch)
    out["tiers_correspondence_max"] = tier_report(out["gt_correspondence"]["max"], ch)
    out["eval_lin_mm"] = eval_lin_mm
    out["eval_h_mm"] = eval_h_mm
    return out


__all__ = ["edge_metrics", "evaluate_synthetic", "predicted_mesh", "one_sided_stats"]
