"""E3 driver: segmentation of tessellated synthetic parts from classified or oracle cuts."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_BENCH = Path(__file__).resolve().parents[3] / "benchmarks"
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

from rsbench import occ_utils as ou  # noqa: E402
from rsbench.metrics.segmentation import segmentation_metrics  # noqa: E402

from . import catalogue as cat  # noqa: E402
from . import classifiers as cl  # noqa: E402
from . import segment as sg  # noqa: E402
from .gt_edges import edge_ground_truth  # noqa: E402
from .meshgraph import build_edge_table  # noqa: E402

ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")


def gt_type(surface_type: str) -> str:
    return surface_type if surface_type in ANALYTIC else sg.FREEFORM


def cut_mask(kind: str, table, gt_cls, spec: dict | None):
    """Cut edges for a partition: 'oracle', or a classifier spec with sharp(+tangent) cuts."""
    if kind == "oracle":
        return (gt_cls == 1) | (gt_cls == 2)
    if spec["kind"] == "thr":
        lab = cl.classify_threshold(table, spec["deg"])
    elif spec["kind"] == "ta":
        lab = cl.classify_ta(table, cl.TAParams(**spec.get("params", {})))
    else:
        smi = cl.smi_vertices(table, spec["h"])
        thr = spec["thr"]
        if thr == "merit":
            from .e2 import MERIT_GRID

            thr = cl.merit_threshold(smi, cl.vertex_adjacency(table), MERIT_GRID)
        lab = cl.classify_smi(table, smi, thr)
    if kind == "sharp_tangent":
        return (lab == 1) | (lab == 2)
    return lab == 1


def run_one(part, table, mesh, kind: str, spec, params: sg.SegParams, gt_cls):
    cut = cut_mask(kind, table, gt_cls, spec)
    t0 = time.perf_counter()
    labels, types, info = sg.segment(table, cut, params)
    gtt = {f.index: gt_type(f.surface_type) for f in part.gt.faces}
    rep = segmentation_metrics(
        mesh.face_ids,
        labels,
        mesh=(mesh.vertices, mesh.triangles),
        gt_types=gtt,
        pred_types=types,
    )
    return {
        "accuracy": rep.accuracy,
        "mean_iou": rep.mean_iou,
        "n_gt_faces": rep.n_gt_faces,
        "n_pred_segments": rep.n_pred_segments,
        "extra_segments": rep.extra_segments,
        "over_segmented_faces": rep.over_segmented_faces,
        "merged_faces": rep.merged_faces,
        "under_segmenting_segments": rep.under_segmenting_segments,
        "boundary": rep.boundary,
        "type_accuracy": rep.type_accuracy,
        "type_accuracy_area": rep.type_accuracy_area,
        "confusion": rep.confusion,
        "n_cut": int(cut.sum()),
        "info": info,
        "seconds": time.perf_counter() - t0,
    }


def part_task(args) -> dict:
    """Worker. args = (rec, setting names, partitions, seg-param dict).

    ``partitions``: list of (name, kind, spec) with kind in oracle / sharp / sharp_tangent.
    """
    rec, setting_names, partitions, pdict = args
    part = cat.build_part(rec["family"], rec["index"])
    params = sg.SegParams(**pdict)
    out = {"part_id": rec["part_id"], "family": rec["family"], "split": rec["split"], "runs": {}}
    for sname in setting_names:
        st = cat.SETTING_BY_NAME[sname]
        mesh = ou.tessellate(part.shape, st.linear_mm, st.angular_rad, relative=st.relative)
        table = build_edge_table(mesh.vertices, mesh.triangles)
        gt = edge_ground_truth(part, mesh, table)
        # GT edge classes: edges not between two analytic B-Rep faces are still B-Rep faces
        for name, kind, spec in partitions:
            out["runs"][f"{sname}|{name}"] = run_one(
                part, table, mesh, kind, spec, params, gt["cls"]
            )
    return out


def aggregate(runs: list[dict]) -> dict:
    """Mean accuracy / IoU, summed over/under counts and pooled type confusion."""
    if not runs:
        return {}
    acc = [r["accuracy"] for r in runs]
    iou = [r["mean_iou"] for r in runs]
    bp = [r["boundary"]["length_precision"] for r in runs if r["boundary"]]
    br = [r["boundary"]["length_recall"] for r in runs if r["boundary"]]
    n_gt = sum(r["n_gt_faces"] for r in runs)
    conf: dict[str, dict[str, int]] = {}
    ta_num = ta_den = 0.0
    for r in runs:
        if r["confusion"]:
            for a, row in r["confusion"].items():
                for b, v in row.items():
                    conf.setdefault(a, {}).setdefault(b, 0)
                    conf[a][b] += v
        ta_num += (r["type_accuracy"] or 0.0) * r["n_gt_faces"]
        ta_den += r["n_gt_faces"]
    return {
        "n_meshes": len(runs),
        "n_gt_faces": n_gt,
        "n_pred_segments": sum(r["n_pred_segments"] for r in runs),
        "accuracy_mean": float(np.mean(acc)),
        "accuracy_min": float(np.min(acc)),
        "mean_iou_mean": float(np.mean(iou)),
        "extra_segments": sum(r["extra_segments"] for r in runs),
        "over_segmented_faces": sum(r["over_segmented_faces"] for r in runs),
        "merged_faces": sum(r["merged_faces"] for r in runs),
        "under_segmenting_segments": sum(r["under_segmenting_segments"] for r in runs),
        "boundary_length_precision_mean": float(np.mean(bp)) if bp else None,
        "boundary_length_recall_mean": float(np.mean(br)) if br else None,
        "type_accuracy_face_weighted": ta_num / ta_den if ta_den else None,
        "type_confusion": conf,
        "timeouts": sum(1 for r in runs if r["info"]["timed_out"]),
        "seconds_total": float(sum(r["seconds"] for r in runs)),
        "seconds_max": float(max(r["seconds"] for r in runs)),
    }
