"""Evaluation of boundary proposals (cut edge sets) against ground-truth faces.

Ground-truth boundary mesh edges are split into C0 (a crease of the B-Rep) and G1 (a tangent
edge) by the B-Rep's own edge regularity (``BRepLib::EncodeRegularity``, 1 degree).
Recall and precision are by length, within one vertex ring. Regions are the connected
components of triangles across uncut edges; a region is *leaky* when less than 99% of its area
lies on one ground-truth face.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def gt_edge_kinds(shape, table, gt) -> np.ndarray:
    """Per interior mesh edge: 0 not a GT boundary, 1 C0, 2 G1 (B-Rep edge regularity)."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepLib import breplib
    from OCC.Core.GeomAbs import GeomAbs_C0
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopoDS import topods
    from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    from rsbench import occ_utils as ou

    breplib.EncodeRegularity(shape, math.radians(1.0))
    fm = ou.face_map(shape)
    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    smooth: dict[tuple[int, int], bool] = {}
    for i in range(1, emap.Size() + 1):
        fs = list(emap.FindFromIndex(i))
        if len(fs) != 2:
            continue
        a, b = fm.FindIndex(fs[0]), fm.FindIndex(fs[1])
        e = topods.Edge(emap.FindKey(i))
        g1 = BRep_Tool.Continuity(e, topods.Face(fs[0]), topods.Face(fs[1])) != GeomAbs_C0
        key = (min(a, b), max(a, b))
        smooth[key] = smooth.get(key, True) and g1  # several edges: C0 if any is a crease
    ga, gb = gt[table.tri[:, 0]], gt[table.tri[:, 1]]
    out = np.zeros(len(ga), np.int8)
    bd = ga != gb
    for k in np.flatnonzero(bd):
        key = (min(ga[k], gb[k]), max(ga[k], gb[k]))
        out[k] = 2 if smooth.get(key, False) else 1
    return out


def _ring_ok(table, sel: np.ndarray, other: np.ndarray, nbr) -> np.ndarray:
    ring = set(np.unique(table.edges[other]).tolist())
    ring |= {n for v in list(ring) for n in nbr[v]}
    e = table.edges[sel]
    return np.array([a in ring and b in ring for a, b in e], bool)


def _neighbours(table):
    nbr = [[] for _ in range(len(table.vertices))]
    for a, b in table.edges:
        nbr[a].append(b)
        nbr[b].append(a)
    return nbr


def regions_of(table, cut: np.ndarray) -> np.ndarray:
    m = len(table.triangles)
    t = table.tri[~cut]
    g = sp.coo_matrix((np.ones(len(t)), (t[:, 0], t[:, 1])), shape=(m, m))
    return connected_components(g, directed=False)[1]


def evaluate(table, cut: np.ndarray, kinds: np.ndarray, gt: np.ndarray, nbr=None) -> dict:
    nbr = nbr or _neighbours(table)
    L = table.length
    gt_b = kinds > 0
    out = {}
    if cut.any() and gt_b.any():
        okp = _ring_ok(table, cut, gt_b, nbr)
        out["precision"] = float((L[cut] * okp).sum() / L[cut].sum())
    for name, sel in (("recall_c0", kinds == 1), ("recall_g1", kinds == 2)):
        if sel.any():
            okr = _ring_ok(table, sel, cut, nbr) if cut.any() else np.zeros(sel.sum(), bool)
            out[name] = float((L[sel] * okr).sum() / L[sel].sum())
    reg = regions_of(table, cut)
    area = table.tri_area
    n_r = reg.max() + 1
    g_ids, gi = np.unique(gt, return_inverse=True)
    ov = sp.coo_matrix((area, (reg, gi)), shape=(n_r, len(g_ids))).toarray()
    tot = ov.sum(1)
    dom = ov.max(1)
    leaky = dom < 0.99 * tot
    out.update(regions=int(n_r), gt_faces=int(len(g_ids)), leaky_regions=int(leaky.sum()),
               leaky_area=float(tot[leaky].sum() / tot.sum()),
               regions_per_face=float(n_r / len(g_ids)))  # fmt: skip
    # the same against smooth patches (ground-truth faces joined across G1 edges): what edge
    # evidence alone can separate
    tp = table.tri[kinds == 2]
    fa, fb = np.searchsorted(g_ids, gt[tp[:, 0]]), np.searchsorted(g_ids, gt[tp[:, 1]])
    fg = sp.coo_matrix((np.ones(len(fa)), (fa, fb)), shape=(len(g_ids), len(g_ids)))
    fpatch = connected_components(fg, directed=False)[1]
    ovp = sp.coo_matrix((area, (reg, fpatch[gi])), shape=(n_r, fpatch.max() + 1)).toarray()
    leak_c0 = ovp.max(1) < 0.99 * tot
    out.update(smooth_patches=int(fpatch.max() + 1),
               leaky_area_c0=float(tot[leak_c0].sum() / tot.sum()))  # fmt: skip
    return out
