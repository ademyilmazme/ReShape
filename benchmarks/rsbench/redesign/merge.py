"""Proposals by description-length region merging (R1/R2).

Superfacets (compact patches of at most ``SUPER_TRIS`` triangles inside the topology regions,
split in two while no surface holds them) are fitted, then adjacent regions are merged in the
order of the largest decrease of the description length

    DL(region) = sum_t D(t, model) + h(model)        (the partition's units, partition.py)
    gain(a, b) = DL(a) + DL(b) + B(a, b) - DL(a u b)  (B: the boundary cost between them)

while some merge shortens it (Leclerc 1989: the simplest stable description). The union is
fitted from the children's surfaces (warm starts), then any type (analytic). Freeform faces are
proposed after the merging: one B-spline per connected set of regions without an exact analytic
surface (halved while it has no fit). Every model created is a proposal for the
alpha-expansion, which places the final boundaries triangle by triangle.
"""

from __future__ import annotations

import heapq

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

SUPER_TRIS = 48  # triangles per superfacet
EXACT = 3.0  # an exact fit: RMS within this many sigma_0 (the data's own scale)
MAX_SPLIT = 4  # halvings of a superfacet no surface holds


def _graph(prob, mask_edges: np.ndarray):
    t = prob.table.tri[mask_edges]
    w = prob.table.length[mask_edges] + 1e-12
    g = sp.coo_matrix((w, (t[:, 0], t[:, 1])), shape=(prob.m, prob.m)).tocsr()
    return g + g.T


def _voronoi(prob, g, tris: np.ndarray, k: int) -> np.ndarray:
    """``tris`` split into k compact parts (farthest-point seeds, geodesic Voronoi)."""
    from rsbench.redesign.partition import _seeds

    seeds = _seeds(prob, tris, max(1, k))
    _d, _p, src = dijkstra(g, indices=seeds, min_only=True, return_predecessors=True)
    part = src[tris]
    part[part < 0] = seeds[0]
    return part


def superfacets(prob, regions: np.ndarray, blocked: np.ndarray):
    """Compact patches with a surface each where one holds them: (label per triangle, models
    {label: Model or None})."""
    g = _graph(prob, ~blocked)
    lab = np.full(prob.m, -1, np.int64)
    models: dict[int, object] = {}
    nxt = 0
    work = [(np.flatnonzero(regions == r), 0) for r in np.unique(regions)]
    queue = []  # one superfacet per SUPER_TRIS triangles
    for tris, _ in work:
        k = int(np.ceil(len(tris) / SUPER_TRIS))
        if k <= 1:
            queue.append((tris, 0))
            continue
        part = _voronoi(prob, g, tris, k)
        for s in np.unique(part):
            queue.append((tris[part == s], 0))
    while queue:
        tris, depth = queue.pop()
        mdl = prob.fit(None, tris) if len(tris) >= 3 else None
        if mdl is None and depth < MAX_SPLIT and len(tris) >= 12:
            part = _voronoi(prob, g, tris, 2)
            parts = [tris[part == s] for s in np.unique(part)]
            if len(parts) == 2:
                queue += [(p, depth + 1) for p in parts]
                continue
        lab[tris] = nxt
        models[nxt] = mdl
        nxt += 1
    return lab, models


class _Node:
    __slots__ = ("tris", "model", "dl", "alive")

    def __init__(self, tris, model, dl):
        self.tris, self.model, self.dl, self.alive = tris, model, dl, True


def merge_proposals(prob, regions: np.ndarray, strength: np.ndarray):
    """All models of the MDL merging (see the module notes) and the final regions with their
    models: (models, [(triangles, model or None), ...])."""

    lab, models = superfacets(prob, regions, strength >= 0.5)
    out = [m for m in models.values() if m is not None]

    def dl_of(tris, mdl):
        if mdl is None:
            return float(prob.w_out[tris].sum())
        pos = np.searchsorted(mdl.idx, tris)
        pos = np.minimum(pos, max(len(mdl.idx) - 1, 0))
        ok = (len(mdl.idx) > 0) & (mdl.idx[pos] == tris)
        cost = np.where(ok, mdl.cost[pos] if len(mdl.idx) else 0.0, prob.w_out[tris])
        return float(cost.sum() + mdl.h)

    nodes = {k: _Node(np.flatnonzero(lab == k), m, 0.0) for k, m in models.items()}
    for n in nodes.values():
        n.dl = dl_of(n.tris, n.model)
    # adjacency across edges that are not confirmed creases, with the boundary cost
    e = prob.table.tri
    la, lb = lab[e[:, 0]], lab[e[:, 1]]
    keep = (la != lb) & (strength < 1.0)
    bcost: dict[tuple[int, int], float] = {}
    for a, b, w in zip(la[keep], lb[keep], prob.edge_w[keep], strict=True):
        key = (int(min(a, b)), int(max(a, b)))
        bcost[key] = bcost.get(key, 0.0) + float(w)

    def exact(n):
        return n.model is not None and n.model.kind != "bspline" and \
            n.model.rms <= EXACT * prob.sigma0  # fmt: skip

    def union_model(na, nb, tris):
        cands = []
        for n in (na, nb):
            if n.model is not None and n.model.kind != "bspline":
                m = prob.fit(n.model.kind, tris, n.model.params)
                if m is not None:
                    cands.append(m)
        if not cands:
            m = prob.fit(None, tris)
            if m is not None:
                cands.append(m)
        if not cands:
            return None, np.inf
        best = min(cands, key=lambda m: dl_of(tris, m))
        return best, dl_of(tris, best)

    heap = []

    def push(a, b):
        key = (min(a, b), max(a, b))
        na, nb = nodes[key[0]], nodes[key[1]]
        tris = np.union1d(na.tris, nb.tris)
        mdl, dl = union_model(na, nb, tris)
        if mdl is None:
            return
        gain = na.dl + nb.dl + bcost.get(key, 0.0) - dl
        if gain > 0:
            heapq.heappush(heap, (-gain, key, id(mdl), mdl, dl, tris))

    for a, b in list(bcost):
        push(a, b)
    nxt = max(nodes) + 1 if nodes else 0
    while heap:
        _neg, (a, b), _i, mdl, dl, tris = heapq.heappop(heap)
        if not (nodes[a].alive and nodes[b].alive):
            continue
        nodes[a].alive = nodes[b].alive = False
        out.append(mdl)
        nodes[nxt] = _Node(tris, mdl, dl)
        # the new node's neighbours and boundary costs
        nb_cost: dict[int, float] = {}
        for (x, y), w in list(bcost.items()):
            if x in (a, b) or y in (a, b):
                other = y if x in (a, b) else x
                del bcost[(x, y)]
                if other in (a, b):
                    continue
                nb_cost[other] = nb_cost.get(other, 0.0) + w
        for other, w in nb_cost.items():
            bcost[(min(other, nxt), max(other, nxt))] = w
        for other in nb_cost:
            if nodes[other].alive:
                push(other, nxt)
        nxt += 1
    final = [n for n in nodes.values() if n.alive]
    out += _freeform_proposals(prob, final, lab_of(final, prob.m), strength, exact)
    return out, [(n.tris, n.model) for n in final]


def lab_of(final, m: int) -> np.ndarray:
    lab = np.full(m, -1, np.int64)
    for i, n in enumerate(final):
        lab[n.tris] = i
    return lab


def _freeform_proposals(prob, final, lab, strength, exact) -> list:
    """One B-spline per connected set of final regions without an exact analytic surface
    (joined across edges that are not confirmed creases), halved while it has no fit: the
    freeform faces at their own scale, a few fits instead of one per pair."""
    from scipy.sparse.csgraph import connected_components

    from rsbench.redesign.partition import MIN_BSPLINE_TRIS

    loose = np.array([not exact(n) for n in final])
    e = prob.table.tri
    la, lb = lab[e[:, 0]], lab[e[:, 1]]
    sel = (la >= 0) & (lb >= 0) & (la != lb) & (strength < 1.0)
    sel &= loose[np.maximum(la, 0)] & loose[np.maximum(lb, 0)]
    g = sp.coo_matrix((np.ones(sel.sum()), (la[sel], lb[sel])), shape=(len(final),) * 2)
    comp = connected_components(g, directed=False)[1]
    gm = _graph(prob, strength < 1.0)
    out, queue = [], []
    for c in np.unique(comp[loose]):
        tris = np.concatenate([final[i].tris for i in np.flatnonzero((comp == c) & loose)])
        queue.append((tris, 0))
    from rsbench.redesign.partition import grow_bspline

    for tris, _depth in queue:
        if len(tris) < MIN_BSPLINE_TRIS:
            continue
        mdl = prob.fit_bspline(tris)
        if mdl is not None:
            out.append(mdl)
            continue
        # no one-to-one parametrisation of the whole set (a profile wrapped round a leading
        # edge): B-splines grown from farthest seeds inside it, at the scale of its faces
        allowed = np.zeros(prob.m, bool)
        allowed[tris] = True
        covered = np.zeros(prob.m, bool)
        for s in _seeds_of(prob, tris, 4):
            if not covered[s]:
                g = grow_bspline(prob, gm, s, allowed)
                if g is not None:
                    out.append(g)
                    covered[g.idx] = True
    return out


def _seeds_of(prob, tris, k):
    from rsbench.redesign.partition import _seeds

    return _seeds(prob, tris, k)
