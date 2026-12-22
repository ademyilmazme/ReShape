"""The patch network (Mode 1 and the Retopology workspace, report 34): a closed triangle mesh
divided into regions, each the data of one surface patch, and the boundary curves between them.

The state the user edits is small and canonical:

- ``labels``: the region of every triangle (Mode 1's segmentation to start with, ``edit``);
- ``corners``: extra topology vertices (mesh vertex ids) on region boundaries, beyond the
  junctions where three or more regions meet, which are always vertices;
- ``specs``: per region the surface asked for (``PatchSpec``: automatic, an analytic kind,
  B-spline or closed tube) and whether the region is locked;
- ``continuity``: per pair of neighbouring regions, ``G0`` or ``G1`` across their boundary
  (``auto``: as the mesh's edges between them were classified).

The **boundary curves** are derived, never stored: the mesh edges between two regions, chained
and split at the topology vertices (``curves``). Two neighbouring patches therefore share each
boundary curve by construction, whatever is edited. A curve is a polyline of mesh vertices; the
reconstruction gives it its exact geometry (an intersection of the two surfaces, or a fitted
curve shared by both). ``check`` lists every broken invariant. ``History`` keeps the versions
for undo and redo.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

KINDS = ("auto", "plane", "cylinder", "cone", "sphere", "torus", "bspline", "tube")
CONTINUITY = ("auto", "G0", "G1")
DEFAULT_TOL_MM = 0.10


@dataclass(frozen=True, slots=True)
class PatchSpec:
    """What surface a region is reconstructed with (``kind`` of ``KINDS``) and whether it is
    locked against edits."""

    kind: str = "auto"
    locked: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown patch kind {self.kind!r}; one of {', '.join(KINDS)}")


@dataclass(frozen=True, slots=True)
class Curve:
    """A boundary curve: the mesh vertices along the boundary between regions ``regions``
    (``a < b``) from one topology vertex to the next (``closed``: a loop with none)."""

    key: tuple[int, int, int, int]  # (a, b, first vertex, last vertex): stable across edits
    regions: tuple[int, int]
    chain: np.ndarray  # mesh vertex ids in order
    closed: bool


@dataclass(frozen=True, slots=True, eq=False)
class Network:
    vertices: np.ndarray  # (n, 3) mm
    triangles: np.ndarray  # (m, 3)
    labels: np.ndarray  # (m,) region per triangle
    corners: frozenset[int] = frozenset()
    specs: dict[int, PatchSpec] = field(default_factory=dict)
    continuity: dict[tuple[int, int], str] = field(default_factory=dict)
    tol_mm: float = DEFAULT_TOL_MM
    origin: str = ""

    def regions(self) -> np.ndarray:
        return np.unique(self.labels)

    def spec(self, region: int) -> PatchSpec:
        return self.specs.get(int(region), PatchSpec())

    def with_labels(self, labels: np.ndarray, **changes) -> Network:
        """A new network with ``labels`` (specs and continuity of vanished regions dropped)."""
        keep = set(np.unique(labels).tolist())
        specs = {r: s for r, s in changes.pop("specs", self.specs).items() if r in keep}
        cont = {p: c for p, c in changes.pop("continuity", self.continuity).items()
                if p[0] in keep and p[1] in keep}  # fmt: skip
        return replace(self, labels=np.asarray(labels, np.int64), specs=specs, continuity=cont,
                       **changes)  # fmt: skip


# -- derived topology ---------------------------------------------------------------------------


_EDGES: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]] = []  # (triangles, result)


def edge_pairs(net: Network) -> tuple[np.ndarray, np.ndarray]:
    """Interior mesh edges ``(E, 2)`` (sorted vertex ids) and their two triangles ``(E, 2)``.
    Cached per triangle array: every version of a session shares its mesh."""
    T = net.triangles
    for arr, res in _EDGES:
        if arr is T:
            return res
    T64 = np.asarray(T, np.int64)
    he = np.concatenate([T64[:, [0, 1]], T64[:, [1, 2]], T64[:, [2, 0]]])
    owner = np.tile(np.arange(len(T64)), 3)
    lo, hi = he.min(axis=1), he.max(axis=1)
    key = lo * (int(T64.max(initial=0)) + 1) + hi
    order = np.argsort(key, kind="stable")
    ks, own = key[order], owner[order]
    start = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    count = np.diff(np.r_[start, len(ks)])
    first = start[count == 2]
    res = (np.stack([lo[order][first], hi[order][first]], axis=1),
           np.stack([own[first], own[first + 1]], axis=1))  # fmt: skip
    _EDGES.insert(0, (T, res))
    del _EDGES[4:]
    return res


def boundary_edges(net: Network) -> tuple[np.ndarray, np.ndarray]:
    """Mesh edges between two regions ``(B, 2)`` and their region pairs ``(B, 2)`` (``a < b``)."""
    edges, tri = edge_pairs(net)
    la, lb = net.labels[tri[:, 0]], net.labels[tri[:, 1]]
    cut = la != lb
    pairs = np.sort(np.stack([la[cut], lb[cut]], axis=1), axis=1)
    return edges[cut], pairs


def junctions(net: Network) -> set[int]:
    """Mesh vertices where three or more regions meet (always topology vertices)."""
    T = np.asarray(net.triangles, np.int64).ravel()
    lab = np.repeat(net.labels - net.labels.min(initial=0), 3)
    base = int(lab.max(initial=0)) + 1
    key = np.unique(T * base + lab)
    v, n = np.unique(key // base, return_counts=True)
    return set(v[n >= 3].tolist())


def topology_vertices(net: Network) -> set[int]:
    """Junctions and the user's corners that lie on a boundary."""
    b, _ = boundary_edges(net)
    on = np.zeros(len(net.vertices), bool)
    on[b.ravel()] = True
    return junctions(net) | {int(v) for v in net.corners if 0 <= v < len(on) and on[v]}


def curves(net: Network, stops: set[int] | None = None) -> list[Curve]:
    """The boundary curves (see the module notes), each chain from one topology vertex to the
    next along the boundary of one region pair, or a closed loop without a vertex. ``stops``:
    the topology vertices, when the caller has them."""
    edges, pairs = boundary_edges(net)
    stops = topology_vertices(net) if stops is None else stops
    out: list[Curve] = []
    el = edges.tolist()
    by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (a, b) in enumerate(pairs.tolist()):
        by_pair[(a, b)].append(i)
    for pair, ids in sorted(by_pair.items()):
        adj: dict[int, list[int]] = defaultdict(list)
        for i in ids:
            u, v = el[i]
            adj[u].append(i)
            adj[v].append(i)
        used: set[int] = set()
        starts = [v for v in adj if v in stops or len(adj[v]) != 2]
        for s in starts + list(adj):  # open chains from their ends, then the closed loops
            for i0 in adj[s]:
                if i0 in used:
                    continue
                chain, cur, i = [s], s, i0
                while True:
                    used.add(i)
                    u, v = el[i]
                    nxt = v if u == cur else u
                    chain.append(nxt)
                    cur = nxt
                    if cur == s or cur in stops or len(adj[cur]) != 2:
                        break
                    i = next((j for j in adj[cur] if j not in used), None)
                    if i is None:
                        break
                closed = chain[0] == chain[-1] and chain[0] not in stops
                out.append(Curve((pair[0], pair[1], chain[0], chain[-1]), pair,
                                 np.asarray(chain, np.int64), closed))  # fmt: skip
    return out


def region_adjacency(net: Network) -> dict[int, set[int]]:
    _, pairs = boundary_edges(net)
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in pairs.tolist():
        adj[a].add(b)
        adj[b].add(a)
    return dict(adj)


def check(net: Network) -> list[str]:
    """Broken invariants (empty when the network is sound): labels for every triangle, every
    region one edge-connected piece, specs and continuity naming existing regions and pairs,
    corners on boundaries."""
    out = []
    if len(net.labels) != len(net.triangles):
        return [f"{len(net.labels)} labels for {len(net.triangles)} triangles"]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, tri = edge_pairs(net)
    same = tri[net.labels[tri[:, 0]] == net.labels[tri[:, 1]]]
    m = len(net.triangles)
    graph = coo_matrix((np.ones(len(same)), (same[:, 0], same[:, 1])), shape=(m, m))
    _, comp = connected_components(graph, directed=False)
    pieces = np.unique(np.stack([net.labels, comp], axis=1), axis=0)
    regs_all, n_pieces = np.unique(pieces[:, 0], return_counts=True)
    split = zip(regs_all.tolist(), n_pieces.tolist(), strict=True)
    out += [f"region {r} has {k} separate pieces" for r, k in split if k > 1]
    roots = dict.fromkeys(regs_all.tolist())
    regs = set(roots)
    out += [f"spec of missing region {r}" for r in net.specs if r not in regs]
    adj = region_adjacency(net)
    out += [f"continuity of regions {p} that do not touch" for p in net.continuity
            if p[1] not in adj.get(p[0], set())]  # fmt: skip
    b, _ = boundary_edges(net)
    on = set(np.unique(b).tolist())
    out += [f"corner {v} is not on a boundary" for v in sorted(net.corners) if v not in on]
    return out


# -- versions -----------------------------------------------------------------------------------


class History:
    """Versions of a network for undo and redo (an edit after an undo drops the redo branch)."""

    def __init__(self, first: Network, limit: int = 100) -> None:
        self._items, self._pos, self._limit = [first], 0, limit

    @property
    def current(self) -> Network:
        return self._items[self._pos]

    def push(self, net: Network) -> Network:
        del self._items[self._pos + 1 :]
        self._items.append(net)
        if len(self._items) > self._limit:
            self._items.pop(0)
        self._pos = len(self._items) - 1
        return net

    def can_undo(self) -> bool:
        return self._pos > 0

    def can_redo(self) -> bool:
        return self._pos < len(self._items) - 1

    def undo(self) -> Network:
        self._pos = max(0, self._pos - 1)
        return self.current

    def redo(self) -> Network:
        self._pos = min(len(self._items) - 1, self._pos + 1)
        return self.current


# -- files --------------------------------------------------------------------------------------


def save(net: Network, path: str | Path) -> Path:
    """The network as ``<path>.npz`` (mesh and labels) beside ``<path>.json`` (the rest)."""
    p = Path(path)
    np.savez_compressed(p.with_suffix(".npz"), vertices=net.vertices, triangles=net.triangles,
                        labels=net.labels)  # fmt: skip
    meta = {"corners": sorted(int(v) for v in net.corners), "tol_mm": net.tol_mm,
            "origin": net.origin,
            "specs": {str(r): {"kind": s.kind, "locked": s.locked} for r, s in net.specs.items()},
            "continuity": [[a, b, c] for (a, b), c in sorted(net.continuity.items())]}  # fmt: skip
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return p.with_suffix(".json")


def load(path: str | Path) -> Network:
    p = Path(path)
    arr = np.load(p.with_suffix(".npz"))
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    return Network(np.asarray(arr["vertices"], float), np.asarray(arr["triangles"], np.int64),
                   np.asarray(arr["labels"], np.int64), frozenset(meta["corners"]),
                   {int(r): PatchSpec(**s) for r, s in meta["specs"].items()},
                   {(int(a), int(b)): str(c) for a, b, c in meta["continuity"]},
                   float(meta["tol_mm"]), str(meta.get("origin", "")))  # fmt: skip


__all__ = ["CONTINUITY", "DEFAULT_TOL_MM", "KINDS", "Curve", "History", "Network", "PatchSpec",
           "boundary_edges", "check", "curves", "edge_pairs", "junctions", "load",
           "region_adjacency", "save", "topology_vertices"]  # fmt: skip
