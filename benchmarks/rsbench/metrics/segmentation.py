"""Face-label segmentation metrics on mesh triangles (area weighted).

Ground-truth and predicted labels are per-triangle integers of the same mesh; the
label values themselves are arbitrary (only the partition matters). Predicted
segments are matched one-to-one to ground-truth faces by maximising the total
overlap area (Hungarian algorithm, ``scipy.optimize.linear_sum_assignment``).

Definitions
- accuracy: matched overlap area / total area;
- IoU per ground-truth face: ``inter / (area_gt + area_pred - inter)`` for the matched
  segment, 0 if the face has no match;
- over-segmentation: a ground-truth face ``g`` is *over-segmented* if two or more
  predicted segments have ``g`` as their dominant ground-truth face; the count of extra
  segments is ``sum(n_g - 1)``;
- under-segmentation: a predicted segment is *under-segmenting* if it is the dominant
  segment of two or more ground-truth faces; merged faces ``sum(n_p - 1)``;
- boundary edges: mesh edges between triangles with different labels; precision /
  recall are computed over the set of boundary edges (count and length weighted).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class SegmentationReport:
    accuracy: float
    mean_iou: float
    iou_per_face: dict[int, float]
    n_gt_faces: int
    n_pred_segments: int
    over_segmented_faces: int
    extra_segments: int
    under_segmenting_segments: int
    merged_faces: int
    matching: dict[int, int]  # gt label -> pred label
    boundary: dict[str, float] | None = None
    type_accuracy: float | None = None
    type_accuracy_area: float | None = None
    confusion: dict[str, dict[str, int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["iou_per_face"] = {str(k): v for k, v in self.iou_per_face.items()}
        d["matching"] = {str(k): v for k, v in self.matching.items()}
        return d


def triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    t = vertices[triangles]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def boundary_edges(triangles: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Unique sorted vertex pairs of mesh edges whose two triangles differ in label."""
    he = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    owner = np.tile(np.arange(len(triangles)), 3)
    key = np.sort(he, axis=1)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    inv_s, own_s = inv[order], owner[order]
    pairs = np.nonzero(cnt[inv_s] == 2)[0][::2]
    a, b = own_s[pairs], own_s[pairs + 1]
    diff = labels[a] != labels[b]
    return uniq[inv_s[pairs[diff]]]


def _edge_set(edges: np.ndarray) -> set[tuple[int, int]]:
    return {(int(a), int(b)) for a, b in edges}


def segmentation_metrics(
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    areas: np.ndarray | None = None,
    *,
    mesh: tuple[np.ndarray, np.ndarray] | None = None,
    gt_types: dict[int, str] | None = None,
    pred_types: dict[int, str] | None = None,
) -> SegmentationReport:
    """Compare two labelings; ``mesh=(vertices, triangles)`` enables areas and boundaries."""
    gt = np.asarray(gt_labels)
    pr = np.asarray(pred_labels)
    if gt.shape != pr.shape:
        raise ValueError("label arrays must have the same shape")
    if areas is None:
        areas = triangle_areas(*mesh)[: len(gt)] if mesh is not None else np.ones(len(gt))
    areas = np.asarray(areas, dtype=np.float64)
    g_ids, gi = np.unique(gt, return_inverse=True)
    p_ids, pi = np.unique(pr, return_inverse=True)
    overlap = np.zeros((len(g_ids), len(p_ids)))
    np.add.at(overlap, (gi, pi), areas)
    a_g, a_p = overlap.sum(axis=1), overlap.sum(axis=0)
    total = float(areas.sum())
    rows, cols = linear_sum_assignment(-overlap)
    inter = overlap[rows, cols]
    iou = inter / (a_g[rows] + a_p[cols] - inter)
    iou_per_face = {int(g_ids[r]): 0.0 for r in range(len(g_ids))}
    for r, v in zip(rows, iou, strict=True):
        iou_per_face[int(g_ids[r])] = float(v)
    matching = {int(g_ids[r]): int(p_ids[c]) for r, c in zip(rows, cols, strict=True)}
    # over / under segmentation by dominant assignment
    dom_gt_of_pred = overlap.argmax(axis=0)  # for each predicted segment
    dom_pred_of_gt = overlap.argmax(axis=1)  # for each ground-truth face
    n_per_g = np.bincount(dom_gt_of_pred, minlength=len(g_ids))
    n_per_p = np.bincount(dom_pred_of_gt, minlength=len(p_ids))
    rep = SegmentationReport(
        accuracy=float(inter.sum() / total),
        mean_iou=float(np.mean(list(iou_per_face.values()))),
        iou_per_face=iou_per_face,
        n_gt_faces=len(g_ids),
        n_pred_segments=len(p_ids),
        over_segmented_faces=int((n_per_g >= 2).sum()),
        extra_segments=int(np.maximum(n_per_g - 1, 0).sum()),
        under_segmenting_segments=int((n_per_p >= 2).sum()),
        merged_faces=int(np.maximum(n_per_p - 1, 0).sum()),
        matching=matching,
    )
    if mesh is not None:
        vertices, triangles = np.asarray(mesh[0]), np.asarray(mesh[1])
        eg, ep = boundary_edges(triangles, gt), boundary_edges(triangles, pr)
        sg, sp = _edge_set(eg), _edge_set(ep)
        common = sg & sp

        def length(es):
            if not es:
                return 0.0
            e = np.array(sorted(es))
            return float(np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1).sum())

        lc = length(common)
        rep.boundary = {
            "n_gt_edges": len(sg),
            "n_pred_edges": len(sp),
            "precision": len(common) / len(sp) if sp else 1.0,
            "recall": len(common) / len(sg) if sg else 1.0,
            "length_precision": lc / length(sp) if sp else 1.0,
            "length_recall": lc / length(sg) if sg else 1.0,
        }
    if gt_types is not None and pred_types is not None:
        classes = sorted({*gt_types.values(), *pred_types.values()})
        conf = {a: {b: 0 for b in classes} for a in classes}
        ok = ok_area = 0.0
        for r, c in zip(rows, cols, strict=True):
            tg = gt_types[int(g_ids[r])]
            tp = pred_types.get(int(p_ids[c]), "none")
            conf.setdefault(tg, {}).setdefault(tp, 0)
            conf[tg][tp] += 1
            ok += tg == tp
            ok_area += (tg == tp) * a_g[r]
        n_faces = len(g_ids)
        rep.type_accuracy = float(ok / n_faces)
        rep.type_accuracy_area = float(ok_area / a_g.sum())
        rep.confusion = conf
    return rep
