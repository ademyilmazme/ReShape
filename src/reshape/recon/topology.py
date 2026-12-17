"""Mesh topology: feature chains, junctions and regions from boundary evidence (no fitting).

The stage proposes the face / edge / vertex structure of the part before any surface is
fitted (the role of HyperMesh's "FE geometry", ``Connected`` method): boundary evidence per
mesh edge, feature chains between junctions, gaps in the chains closed, dangling chains
removed, regions as the connected triangles between closed chains. It is a hypothesis: the
fit-driven partition may split or merge regions; the final edges come from the surfaces.

Evidence (``strength`` in [0, 1]) comes from the tessellation-aware classifier with crease
confirmation (``edges.classify_ta``, ``creases.confirm_creases``): a confirmed crease is 1,
a tangent (curvature) boundary 0.6; other edges have their dihedral angle over ``SOFT_DEG``
(at most ``SOFT_MAX``), which only makes them cheaper paths for gap closure.

Gap closure: a crease chain (at least ``CLOSE_MIN_EDGES`` confirmed crease edges) that ends
inside a face (a vertex with one cut edge) is extended by the cheapest mesh path (edge length
times ``1 - strength``) to another chain's vertex, when that path is at most ``GAP_EDGES`` local
edge lengths long. Weaker chains are not extended: joining spurious dangling lines on an
anisotropic or noisy tessellation closes loops around facets (measured: ten times the regions
on the NASA medium meshes). Chains still dangling bound nothing and are kept apart as open
features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra

from .creases import confirm_creases
from .edges import INTERIOR, SHARP, TANGENT, classify_ta
from .meshgraph import EdgeTable

SOFT_DEG = 30.0
SOFT_MAX = 0.5
TANGENT_STRENGTH = 0.6
GAP_EDGES = 4.0  # a gap closed by a path of at most this many local edge lengths
CLOSE_MIN_EDGES = 3  # crease edges a chain needs before its open ends are extended


@dataclass(frozen=True, slots=True)
class MeshTopology:
    strength: np.ndarray  # (E,) boundary evidence per interior edge
    cut: np.ndarray  # (E,) closed boundaries: edges of chains that bound regions
    open: np.ndarray  # (E,) dangling feature lines (bound nothing)
    regions: np.ndarray  # (m,) region per triangle
    chains: list[np.ndarray]  # edge indices of each chain (junction to junction, or a loop)
    junctions: np.ndarray  # vertices where three or more chains meet
    closed_gaps: int = 0

    @property
    def n_regions(self) -> int:
        return int(self.regions.max()) + 1 if len(self.regions) else 0


def evidence(table: EdgeTable, labels: np.ndarray) -> np.ndarray:
    soft = np.minimum(table.alpha / np.radians(SOFT_DEG), 1.0) * SOFT_MAX
    return np.where(labels == SHARP, 1.0, np.where(labels == TANGENT, TANGENT_STRENGTH, soft))


def _degree(table: EdgeTable, cut: np.ndarray) -> np.ndarray:
    return np.bincount(table.edges[cut].ravel(), minlength=len(table.vertices))


def chains_of(table: EdgeTable, cut: np.ndarray) -> list[np.ndarray]:
    """Maximal edge paths of ``cut`` through vertices of degree two (loops included)."""
    idx = np.flatnonzero(cut)
    deg = _degree(table, cut)
    inc: dict[int, list[int]] = {}
    for k in idx:
        a, b = table.edges[k]
        inc.setdefault(int(a), []).append(int(k))
        inc.setdefault(int(b), []).append(int(k))
    seen = np.zeros(len(table.edges), bool)
    out = []
    for k0 in idx:
        if seen[k0]:
            continue
        seen[k0] = True
        chain = [int(k0)]
        for end in (0, 1):  # walk from both ends of the first edge
            v = int(table.edges[k0][end])
            prev = int(k0)
            while deg[v] == 2:
                nxt = inc[v][0] if inc[v][0] != prev else inc[v][1]
                if seen[nxt]:
                    break
                seen[nxt] = True
                chain = chain + [nxt] if end == 1 else [nxt] + chain
                a, b = table.edges[nxt]
                v = int(b) if a == v else int(a)
                prev = nxt
        out.append(np.array(chain, np.int64))
    return out


def close_gaps(table: EdgeTable, cut: np.ndarray, strength: np.ndarray) -> tuple[np.ndarray, int]:
    """Extend chains that end inside a face to a nearby feature vertex (see module notes)."""
    cut = cut.copy()
    n = len(table.vertices)
    deg = _degree(table, cut)
    ends = np.flatnonzero(deg == 1)
    if len(ends) == 0:
        return cut, 0
    # paths run over edges not yet cut (along a chain itself a path costs nothing and would
    # reach the next chain through the corner without closing anything)
    free = np.flatnonzero(~cut)
    e = table.edges
    ef = e[free]
    w = table.length[free] * (1.0 - np.minimum(strength[free], 0.95)) + 1e-12
    rows, cols = np.concatenate([ef[:, 0], ef[:, 1]]), np.concatenate([ef[:, 1], ef[:, 0]])
    G = sp.csr_matrix((np.concatenate([w, w]), (rows, cols)), shape=(n, n))
    eid = sp.csr_matrix((np.concatenate([free, free]) + 1, (rows, cols)), shape=(n, n))
    vlen = np.zeros(n)
    np.maximum.at(vlen, e[:, 0], table.length)
    np.maximum.at(vlen, e[:, 1], table.length)
    chain_of = np.full(len(e), -1, np.int64)
    creases = set()
    for c, ch in enumerate(chains_of(table, cut)):
        chain_of[ch] = c
        if int((strength[ch] >= 1.0).sum()) >= CLOSE_MIN_EDGES:
            creases.add(c)
    vchain: dict[int, set[int]] = {}
    for k in np.flatnonzero(cut):
        for v in e[k]:
            vchain.setdefault(int(v), set()).add(int(chain_of[k]))
    feature = deg > 0
    closed = 0
    for v in ends:
        if vchain.get(int(v), set()) & creases and _degree_one(cut, e, v):
            limit = GAP_EDGES * vlen[v]
            dist, pred = dijkstra(G, indices=int(v), limit=limit, return_predecessors=True)
            own = vchain.get(int(v), set())
            cand = np.flatnonzero(feature & np.isfinite(dist))
            cand = [int(t) for t in cand if t != v and not (vchain.get(int(t), set()) <= own)]
            if not cand:
                continue
            t = min(cand, key=lambda x: dist[x])
            path = []
            while t != v and t >= 0:
                p = pred[t]
                path.append(int(eid[p, t]) - 1)
                t = p
            cut[path] = True
            closed += 1
    return cut, closed


def _degree_one(cut: np.ndarray, e: np.ndarray, v: int) -> bool:
    return int(((e[cut] == v).any(axis=1)).sum()) == 1


def prune(table: EdgeTable, cut: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``cut`` into closed boundaries and dangling chains (repeatedly peeled)."""
    closed = cut.copy()
    while True:
        deg = _degree(table, closed)
        dangling = [
            ch
            for ch in chains_of(table, closed)
            if deg[table.edges[ch[0]]].min() == 1 or deg[table.edges[ch[-1]]].min() == 1
        ]
        if not dangling:
            break
        for ch in dangling:
            closed[ch] = False
    return closed, cut & ~closed


def regions_of(table: EdgeTable, cut: np.ndarray) -> np.ndarray:
    m = len(table.triangles)
    t = table.tri[~cut]
    g = sp.coo_matrix((np.ones(len(t)), (t[:, 0], t[:, 1])), shape=(m, m))
    return connected_components(g, directed=False)[1]


def extract(table: EdgeTable, *, tol_mm: float, labels: np.ndarray | None = None) -> MeshTopology:
    """The mesh topology proposal (see module notes). ``labels``: edge labels to start from
    (default: the tessellation-aware classifier with crease confirmation)."""
    if labels is None:
        labels = confirm_creases(table, np.asarray(classify_ta(table)), tol_mm)
    strength = evidence(table, labels)
    cut, n_closed = close_gaps(table, labels != INTERIOR, strength)
    closed, open_ = prune(table, cut)
    chains = chains_of(table, closed)
    deg = _degree(table, closed)
    return MeshTopology(strength=strength, cut=closed, open=open_,
                        regions=regions_of(table, closed), chains=chains,
                        junctions=np.flatnonzero(deg >= 3), closed_gaps=n_closed)  # fmt: skip
