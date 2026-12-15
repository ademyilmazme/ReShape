"""Geometric error of an updated B-Rep against the exact deformation field.

Mesh-free for the updated shape (a kernel tessellation of the updated spline faces was seen to
leave gaps at fine deflections, see README): ground-truth samples are measured with the exact
``BRepExtrema`` distance to the new B-Rep, and samples of the new B-Rep (trimmed (u, v) grid,
``ground_truth_samples`` with a zero field) are measured against the exact deformed mesh built
as in ``morphing.evaluate`` (kernel mesh refined to 3 mm edges, vertices mapped by the exact
field). The floor of the second direction is the chord error of that mesh (about 3.5e-3 mm).
"""

from __future__ import annotations

import numpy as np
import trimesh
from morphing.evaluate import evaluation_meshes
from rsbench.deform import UniformExpansion, ground_truth_samples
from rsbench.metrics.distance import distance_to_brep, distance_to_mesh
from rsbench.occ_utils import bounding_box


def geometric_error(new_shape, ref_shape, field, res, lin_mm=0.005, h_mm=3.0, max_gt=1500) -> dict:
    lo, hi = bounding_box(ref_shape)
    diag = float(np.linalg.norm(hi - lo))
    spacing = max(diag / 90.0, 0.2)
    meshes = evaluation_meshes(res, lin_mm, h_mm)
    Vg, T, off = [], [], 0
    for m in meshes:
        Vg.append(m.V + field.displacement(m.V))
        T.append(m.T + off)
        off += len(m.V)
    gm = trimesh.Trimesh(np.vstack(Vg), np.vstack(T), process=False)
    rng = np.random.default_rng(0)
    gt = ground_truth_samples(ref_shape, field, spacing, max_per_direction=300)
    n = len(gt.points_deformed)
    sel = rng.choice(n, max_gt, replace=False) if n > max_gt else np.arange(n)
    d_gt_pred = np.abs(distance_to_brep(gt.points_deformed[sel], new_shape)[0])
    pred = ground_truth_samples(
        new_shape, UniformExpansion(0.0, 1.0), spacing, max_per_direction=300
    ).points_nominal
    if len(pred) > 6000:
        pred = pred[rng.choice(len(pred), 6000, replace=False)]
    d_pred_gt = np.abs(distance_to_mesh(pred, gm)[0])
    return {
        "hausdorff_mm": float(max(d_gt_pred.max(), d_pred_gt.max())),
        "gt_to_pred_max": float(d_gt_pred.max()),
        "gt_to_pred_rms": float(np.sqrt(np.mean(d_gt_pred**2))),
        "pred_to_gt_max": float(d_pred_gt.max()),
        "pred_to_gt_rms": float(np.sqrt(np.mean(d_pred_gt**2))),
        "n_gt": int(len(sel)),
        "n_pred": int(len(pred)),
    }
