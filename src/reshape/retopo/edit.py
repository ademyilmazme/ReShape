"""Edits of the Retopology patch network (report 34 section 4.2): the initial network from Mode 1's
segmentation, regions merged, split along a curve drawn on the mesh or reassigned by brush,
topology vertices added, moved or removed, patch kinds and continuity set.

Every edit returns a **new** ``Network`` (the input is never changed) or raises ``ValueError``
saying why the edit is impossible; none changes the triangles of a locked region. After an edit
the invariants of ``network.check`` hold when they held before: the regions it touches are
tested to stay one edge-connected piece each, specs and continuity of vanished regions or of
pairs that no longer touch are dropped, and user corners no longer on a boundary dissolve (as
Analysis Situs dissolves the valence-two vertices of a merged patch). Everything is vectorised
over the mesh's interior edges (one sort per edit), so an edit of a 10^5-triangle network takes
a few tens of milliseconds.

Reference (report 33 sections 5 and 9): Analysis Situs extracts the mesh region bounded by a
drawn contour (``asiEngine_RE::ExtractBoundedRegion``) by flooding from the facet nearest the
contour's centroid and stopping at the facets the contour's polyline crosses. Here a curve is
a chain of mesh edges (``curves.path``) and a region is cut exactly along it: the connected
components of the region's triangles with the curve's edges removed from their adjacency. No
seed is guessed (a centroid can lie outside a non-convex contour), no triangle is lost under
the curve, and the boundary curves of the pieces are the drawn curve itself. Idea only (BSD-3);
no code is taken.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..mesh.stl import mesh_sagitta
from ..recon.edges import SHARP
from ..recon.fits import residuals
from ..recon.network import CONTINUITY, KINDS, Network, PatchSpec
from ..recon.reconstruct import chord_cap
from ..recon.regions import Regions, find_regions
from ..recon.repair import Repair
from ..recon.segment import FREEFORM
from ..recon.sortout import sort_out
from .fit import tolerances_at

# -- mesh topology (vectorised) ---------------------------------------------------------------


def interior_edges(T: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges shared by exactly two triangles: sorted keys ``lo * n + hi`` ``(E,)``, vertex pairs
    ``(E, 2)`` (``lo < hi``) and the two triangles ``(E, 2)`` (as ``network.edge_pairs``, with a
    1-D key sort instead of a row-wise ``unique``)."""
    T = np.asarray(T, np.int64)
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = he.min(axis=1) * n_vertices + he.max(axis=1)
    owner = np.tile(np.arange(len(T)), 3)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    count = np.diff(np.r_[start, len(ks)])
    two = start[count == 2]
    keys = ks[two]
    tri = np.stack([owner[order[two]], owner[order[two + 1]]], axis=1)
    return keys, np.stack([keys // n_vertices, keys % n_vertices], axis=1), tri


def _pair_keys(la: np.ndarray, lb: np.ndarray, base: int) -> np.ndarray:
    return np.minimum(la, lb) * base + np.maximum(la, lb)


def adjacent_pairs(labels: np.ndarray, tri: np.ndarray) -> set[tuple[int, int]]:
    """Pairs ``(a, b)``, ``a < b``, of regions that share at least one mesh edge."""
    la, lb = labels[tri[:, 0]], labels[tri[:, 1]]
    cut = la != lb
    if not cut.any():
        return set()
    lo = int(labels.min())
    base = int(labels.max()) - lo + 1
    u = np.unique(_pair_keys(la[cut] - lo, lb[cut] - lo, base))
    return {(int(k // base) + lo, int(k % base) + lo) for k in u}


def boundary_vertices(labels: np.ndarray, pairs: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Sorted mesh vertices on a region boundary."""
    cut = labels[tri[:, 0]] != labels[tri[:, 1]]
    return np.unique(pairs[cut])


def junction_mask(net: Network, vertices: np.ndarray) -> np.ndarray:
    """Per vertex of ``vertices``: whether three or more regions meet there."""
    return regions_at(net, vertices) >= 3


def regions_at(net: Network, vertices: np.ndarray) -> np.ndarray:
    """Per vertex of ``vertices``: the number of regions among its triangles (2 or more: on a
    boundary; 3 or more: a junction)."""
    vertices = np.asarray(vertices, np.int64)
    if len(vertices) == 0:
        return np.zeros(0, np.int64)
    T = np.asarray(net.triangles, np.int64)
    look = np.full(len(net.vertices), -1, np.int64)
    look[vertices] = np.arange(len(vertices))
    pos = look[T]
    rows, cols = np.nonzero(pos >= 0)
    if len(rows) == 0:
        return np.zeros(len(vertices), np.int64)
    which = pos[rows, cols]
    lab = net.labels[rows]
    lo = int(lab.min())
    span = int(lab.max()) - lo + 1
    u = np.unique(which * span + (lab - lo))
    return np.bincount(u // span, minlength=len(vertices))


def pieces(labels: np.ndarray, tri: np.ndarray, regions: Iterable[int] | None = None,
           cut: np.ndarray | None = None) -> dict[int, int]:  # fmt: skip
    """Number of edge-connected pieces of each region (``regions``: only those), the mesh
    edges marked in ``cut`` (per interior edge) not joining their triangles."""
    m = len(labels)
    la, lb = labels[tri[:, 0]], labels[tri[:, 1]]
    join = la == lb
    if cut is not None:
        join &= ~cut
    sel = np.ones(m, bool)
    if regions is not None:
        want = np.fromiter((int(r) for r in regions), np.int64)
        sel = np.isin(labels, want)
        join &= sel[tri[:, 0]]
    g = sp.coo_matrix((np.ones(int(join.sum())), (tri[join, 0], tri[join, 1])), shape=(m, m))
    _, comp = connected_components(g, directed=False)
    lab, cmp_ = labels[sel], comp[sel]
    if len(lab) == 0:
        return {}
    lo = int(lab.min())
    u = np.unique((lab - lo) * m + cmp_)
    regs, counts = np.unique(u // m, return_counts=True)
    return {int(r) + lo: int(c) for r, c in zip(regs, counts, strict=True)}


# -- shared steps of the edits ----------------------------------------------------------------


def _region_ids(net: Network, regions: Iterable[int]) -> list[int]:
    have = set(net.regions().tolist())
    out = sorted({int(r) for r in regions})
    missing = [r for r in out if r not in have]
    if missing:
        raise ValueError(f"no region {', '.join(map(str, missing))} in the network")
    return out


def _refuse_locked(net: Network, regions: Iterable[int]) -> None:
    locked = sorted(int(r) for r in regions if net.spec(int(r)).locked)
    if locked:
        raise ValueError(f"region {', '.join(map(str, locked))} is locked: unlock it to change "
                         "its triangles")  # fmt: skip


def _vertex(net: Network, v) -> int:
    v = int(v)
    if not 0 <= v < len(net.vertices):
        raise ValueError(f"vertex {v} is not a mesh vertex (0..{len(net.vertices) - 1})")
    return v


def _finish(net: Network, labels: np.ndarray, pairs: np.ndarray, tri: np.ndarray, *,
            specs: dict[int, PatchSpec] | None = None,
            continuity: dict[tuple[int, int], str] | None = None,
            corners: Iterable[int] | None = None) -> Network:  # fmt: skip
    """The edited network: specs of vanished regions, continuity of pairs that no longer touch
    and corners no longer on a boundary dropped."""
    labels = np.asarray(labels, np.int64)
    present = set(np.unique(labels).tolist())
    specs = {r: s for r, s in (net.specs if specs is None else specs).items() if r in present}
    touch = adjacent_pairs(labels, tri)
    cont = {p: c for p, c in (net.continuity if continuity is None else continuity).items()
            if p in touch}  # fmt: skip
    cs = np.fromiter((int(v) for v in (net.corners if corners is None else corners)), np.int64)
    on = boundary_vertices(labels, pairs, tri)
    keep = frozenset(cs[np.isin(cs, on)].tolist())
    return replace(net, labels=labels, specs=specs, continuity=cont, corners=keep)


def _relabel_pieces(labels: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Each edge-connected piece of a region its own region (the largest keeps the id, the
    others get new ones); the original region of every id."""
    labels = np.asarray(labels, np.int64).copy()
    if (labels < 0).any():
        labels[labels < 0] = int(labels.max()) + 1
    m = len(labels)
    join = labels[tri[:, 0]] == labels[tri[:, 1]]
    g = sp.coo_matrix((np.ones(int(join.sum())), (tri[join, 0], tri[join, 1])), shape=(m, m))
    _, comp = connected_components(g, directed=False)
    size = np.bincount(comp)
    first = np.full(len(size), m, np.int64)
    np.minimum.at(first, comp, np.arange(m))
    owner = labels[first]  # region of each component
    origin = {int(r): int(r) for r in np.unique(labels)}
    nxt = int(labels.max()) + 1
    order = np.lexsort((first, -size, owner))  # per region: largest piece first
    seen: set[int] = set()
    new_id = owner.copy()
    for c in order.tolist():
        r = int(owner[c])
        if r in seen:
            new_id[c] = nxt
            origin[nxt] = r
            nxt += 1
        seen.add(r)
    return new_id[comp], origin


# -- the initial network ----------------------------------------------------------------------


def fit_kind(fit: tuple[str, dict] | None) -> str:
    """The ``network.KINDS`` name of a Mode 1 fit value (``auto`` for none)."""
    if fit is None:
        return "auto"
    kind, params = fit
    if kind == "bspline":
        return "tube" if getattr(params.get("surface"), "closed", False) else "bspline"
    return kind if kind in KINDS else "auto"


def mode1_regions(V, T, tol_mm: float, cap: float,
                  cancel: Callable[[], None] | None = None) -> Regions:  # fmt: skip
    """The regions a Mode 1 run assembles at the target ``tol_mm``: its segmentation at the fit
    tolerance (``fit.tolerances_at``) and the facet cap ``cap`` (``recon.regions``) after the step
    that follows it (``recon.sortout``): regions that are no faces of the part go to the surfaces
    beside them or become one surface. It is done once, before the user sees the network: a
    region they draw later is theirs."""
    tau, sew = tolerances_at(tol_mm)
    reg = find_regions(V, T, fit_tol_mm=tau, facet_cap_mm=cap, cancel_check=cancel)
    V, T, sharp = reg.table.vertices, reg.table.triangles, reg.edge_label == SHARP
    labels, fits, _ = sort_out(V, T, reg.table, sharp, reg.labels, reg.fits, tau_mm=tau,
                               cap_mm=cap, sew_mm=sew,
                               join=Repair(reg.table, sharp, tau, cap).surface)  # fmt: skip
    other = labels != reg.labels
    new = {r for r, f in fits.items() if f is not reg.fits.get(r)}
    errors = {r: e for r, e in reg.errors.items() if r in fits}
    for r in new | (set(np.unique(labels[other]).tolist()) & set(fits)):
        d = np.abs(residuals(*fits[r], V[np.unique(T[labels == r])]))
        errors[r] = (float(d.max()), float(np.sqrt(np.mean(d * d))))
    ids = np.unique(labels).tolist()
    return replace(reg, labels=labels, fits=fits, errors=errors,
                   types={r: fits[r][0] if r in fits else FREEFORM for r in ids},
                   free=[r for r in ids if r not in fits])  # fmt: skip


def from_segmentation(V, T, tol_mm: float, origin: str = "",
                      cancel: Callable[[], None] | None = None,
                      regions: list | None = None) -> Network:  # fmt: skip
    """Mode 1's automatic segmentation of the mesh as the initial network.

    The regions are those a Mode 1 run at the target ``tol_mm`` assembles (``mode1_regions``):
    fitted at the run's surface budget (``ErrorBudget.surface_share`` x ``tol_mm``, as
    ``ToleranceContext.surface_budget_mm``), with the facet cap of the mesh's chord error
    (``recon.reconstruct.chord_cap`` of ``mesh.stl.mesh_sagitta``, as
    ``pipeline.mode1.facet_cap``).
    Every region's spec is ``auto``: an untouched region keeps Mode 1's choice and fit (the
    session's fit cache is seeded with them, ``fit.seed_segmentation``); forcing a kind is the
    user's edit. A region in several edge-connected pieces becomes one region per piece.
    Continuity per neighbouring pair from the edge classification of the mesh edges between
    them: only sharp edges ``G0``, no sharp edge
    (tangent, or smooth where the segmentation split a smooth group) ``G1``, both ``auto``.
    ``cancel`` is called between the stages and may raise to stop. ``regions``: a list that
    receives these ``Regions`` (their fits seed the session's fit cache)."""
    V = np.asarray(V, float)
    T = np.asarray(T, np.int64)
    if not tol_mm > 0:
        raise ValueError(f"the tolerance must be positive, got {tol_mm!r}")
    if V.ndim != 2 or V.shape[1] != 3 or T.ndim != 2 or T.shape[1] != 3 or len(T) == 0:
        raise ValueError("need vertices (n, 3) and a non-empty triangle array (m, 3)")
    reg = mode1_regions(V, T, float(tol_mm), chord_cap(mesh_sagitta(V, T)), cancel)
    if regions is not None:
        regions.append(reg)
    t = reg.table
    labels, origin_of = _relabel_pieces(reg.labels, t.tri)
    specs: dict[int, PatchSpec] = {}  # every region Automatic: Mode 1's own choice and fit
    la, lb = labels[t.tri[:, 0]], labels[t.tri[:, 1]]
    cut = la != lb
    base = int(labels.max()) + 1
    keys, inv = np.unique(_pair_keys(la[cut], lb[cut], base), return_inverse=True)
    n_all = np.bincount(inv.reshape(-1), minlength=len(keys))
    n_sharp = np.bincount(inv.reshape(-1), weights=(reg.edge_label[cut] == SHARP),
                          minlength=len(keys))  # fmt: skip
    value = np.where(n_sharp == n_all, "G0", np.where(n_sharp == 0, "G1", "auto"))
    cont = {(int(k // base), int(k % base)): str(c) for k, c in zip(keys, value, strict=True)}
    return Network(V, T, labels, frozenset(), specs, cont, float(tol_mm), str(origin))


# -- region edits -----------------------------------------------------------------------------


def merge_regions(net: Network, regions: Iterable[int]) -> Network:
    """The regions joined into one (they must form one edge-connected piece). It keeps the id
    of the largest (most triangles; the smallest id on a tie) and their spec when all had the
    same, else the default (``auto``). Continuity towards a neighbour is kept where every merged
    region had the same value with it, else ``auto``; the curves between them vanish."""
    regs = _region_ids(net, regions)
    if len(regs) < 2:
        raise ValueError("merging needs at least two regions")
    _refuse_locked(net, regs)
    _, pairs, tri = interior_edges(net.triangles, len(net.vertices))
    touch = adjacent_pairs(net.labels, tri)
    reach, todo = {regs[0]}, [regs[0]]
    while todo:
        a = todo.pop()
        for b in regs:
            if b not in reach and (min(a, b), max(a, b)) in touch:
                reach.add(b)
                todo.append(b)
    if len(reach) != len(regs):
        apart = sorted(set(regs) - reach)
        raise ValueError(f"regions {', '.join(map(str, apart))} do not touch the others: the "
                         "merged region would be in several pieces")  # fmt: skip
    count = np.bincount(net.labels[np.isin(net.labels, regs)] - min(regs))
    keep = max(regs, key=lambda r: (int(count[r - min(regs)]), -r))
    labels = np.where(np.isin(net.labels, regs), keep, net.labels)
    first = net.spec(regs[0])
    specs = dict(net.specs)
    specs[keep] = first if all(net.spec(r) == first for r in regs) else PatchSpec()
    for r in regs:
        if r != keep:
            specs.pop(r, None)
    member = set(regs)
    toward: dict[int, set[str]] = {}
    for a, b in touch:
        if (a in member) != (b in member):
            other = b if a in member else a
            toward.setdefault(other, set()).add(net.continuity.get((a, b), "auto"))
    cont = {p: c for p, c in net.continuity.items() if p[0] not in member and p[1] not in member}
    for other, values in toward.items():
        cont[(min(other, keep), max(other, keep))] = values.pop() if len(values) == 1 else "auto"
    return _finish(net, labels, pairs, tri, specs=specs, continuity=cont)


def _path_edges(net: Network, path, keys: np.ndarray) -> np.ndarray:
    """Indices into the interior edges of the consecutive vertex pairs of ``path``."""
    p = np.asarray(path, np.int64).reshape(-1)
    if len(p) and (p.min() < 0 or p.max() >= len(net.vertices)):
        raise ValueError("the curve names vertices that are not in the mesh")
    if len(p) > 1:
        p = p[np.r_[True, p[1:] != p[:-1]]]  # repeated picks
    if len(p) < 2:
        raise ValueError("the curve needs at least two distinct mesh vertices")
    n = len(net.vertices)
    if len(keys) == 0:
        raise ValueError("the mesh has no interior edges")
    want = np.minimum(p[:-1], p[1:]) * n + np.maximum(p[:-1], p[1:])
    at = np.clip(np.searchsorted(keys, want), 0, len(keys) - 1)
    bad = keys[at] != want
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"vertices {int(p[i])} and {int(p[i + 1])} of the curve are not joined "
                         "by a mesh edge (draw it with curves.path)")  # fmt: skip
    return np.unique(at)


def split_region(net: Network, path) -> Network:
    """One region cut along a curve drawn across it (``path``: mesh vertex ids along mesh
    edges, from its boundary to its boundary or a closed loop inside it). The region's
    triangles fall into the edge-connected components left when the curve's edges no longer
    join them; the largest keeps the region's id, every other gets a new id with a copy of its
    spec. Continuity with the old neighbours is kept for the pieces that still touch them."""
    keys, pairs, tri = interior_edges(net.triangles, len(net.vertices))
    on = _path_edges(net, path, keys)
    la, lb = net.labels[tri[on, 0]], net.labels[tri[on, 1]]
    cand = set(la.tolist()) | set(lb.tolist())
    for a, b in zip(la.tolist(), lb.tolist(), strict=True):
        cand &= {a, b}
    if not cand:
        raise ValueError("the curve crosses several regions: draw it across one region")
    if len(cand) > 1:
        a, b = sorted(cand)
        raise ValueError(f"the curve runs along the boundary between regions {a} and {b}: it "
                         "divides neither")  # fmt: skip
    r = cand.pop()
    _refuse_locked(net, [r])
    cut = np.zeros(len(keys), bool)
    cut[on] = True
    tris = np.flatnonzero(net.labels == r)
    local = np.full(len(net.labels), -1, np.int64)
    local[tris] = np.arange(len(tris))
    inside = (net.labels[tri[:, 0]] == r) & (net.labels[tri[:, 1]] == r) & ~cut
    g = sp.coo_matrix((np.ones(int(inside.sum())),
                       (local[tri[inside, 0]], local[tri[inside, 1]])),
                      shape=(len(tris), len(tris)))  # fmt: skip
    k, comp = connected_components(g, directed=False)
    if k < 2:
        raise ValueError(f"the curve does not divide region {r}: it must run from the region's "
                         "boundary to its boundary, or close on itself")  # fmt: skip
    size = np.bincount(comp, minlength=k)
    first = np.full(k, len(tris), np.int64)
    np.minimum.at(first, comp, np.arange(len(tris)))
    order = np.lexsort((first, -size))
    labels = net.labels.copy()
    nxt = int(net.labels.max()) + 1
    specs = dict(net.specs)
    new_ids = []
    for c in order[1:].tolist():
        labels[tris[comp == c]] = nxt
        if r in net.specs:
            specs[nxt] = net.specs[r]
        new_ids.append(nxt)
        nxt += 1
    cont = dict(net.continuity)
    for (a, b), c in net.continuity.items():
        if r in (a, b):
            other = b if a == r else a
            for q in new_ids:
                cont[(min(q, other), max(q, other))] = c
    return _finish(net, labels, pairs, tri, specs=specs, continuity=cont)


def assign_triangles(net: Network, triangles, region: int | None = None) -> Network:
    """Brush: the ``triangles`` moved to ``region`` (``None``: a new region with the default
    spec). Refused when a locked region would change or when any region touched (the target
    and every region that gives triangles) would no longer be one edge-connected piece."""
    t = np.unique(np.asarray(triangles, np.int64).reshape(-1))
    if len(t) == 0:
        raise ValueError("no triangles to assign")
    if t.min() < 0 or t.max() >= len(net.triangles):
        raise ValueError("the brush names triangles that are not in the mesh")
    if region is None:
        target = int(net.labels.max()) + 1
    else:
        target = _region_ids(net, [region])[0]
    donors = sorted(set(net.labels[t].tolist()) - {target})
    if not donors:
        raise ValueError(f"the triangles already belong to region {target}")
    _refuse_locked(net, donors + ([target] if region is not None else []))
    labels = net.labels.copy()
    labels[t] = target
    _, pairs, tri = interior_edges(net.triangles, len(net.vertices))
    count = pieces(labels, tri, donors + [target])
    split = sorted(r for r, c in count.items() if c > 1)
    if split:
        what = "the brushed triangles" if split == [target] and region is None else (
            f"region {', '.join(map(str, split))}")  # fmt: skip
        raise ValueError(f"{what} would be in several pieces: every region must stay one "
                         "edge-connected piece")  # fmt: skip
    return _finish(net, labels, pairs, tri)


# -- topology vertices ------------------------------------------------------------------------


def _boundary_state(net: Network, v: int) -> tuple[bool, bool]:
    """Whether vertex ``v`` is on a region boundary and whether it is a junction."""
    n = int(regions_at(net, np.array([v]))[0])
    return n >= 2, n >= 3


def add_corner(net: Network, vertex: int) -> Network:
    """A topology vertex at mesh vertex ``vertex`` on a region boundary: the boundary curve
    through it is split there."""
    v = _vertex(net, vertex)
    on, junction = _boundary_state(net, v)
    if not on:
        raise ValueError(f"vertex {v} is not on a region boundary")
    if junction or v in net.corners:
        raise ValueError(f"vertex {v} is already a topology vertex")
    return replace(net, corners=net.corners | {v})


def move_corner(net: Network, vertex: int, to: int) -> Network:
    """The corner at ``vertex`` moved to mesh vertex ``to``, which must be on a region boundary
    and not already a topology vertex."""
    v, w = _vertex(net, vertex), _vertex(net, to)
    if v not in net.corners:
        _, junction = _boundary_state(net, v)
        raise ValueError(f"vertex {v} is a junction of three or more regions: it follows the "
                         "regions and cannot be moved" if junction else
                         f"vertex {v} is not a corner")  # fmt: skip
    if v == w:
        raise ValueError("the corner is already there")
    on, junction = _boundary_state(net, w)
    if not on:
        raise ValueError(f"vertex {w} is not on a region boundary: a corner stays on one")
    if junction or w in net.corners:
        raise ValueError(f"vertex {w} is already a topology vertex")
    return replace(net, corners=(net.corners - {v}) | {w})


def remove_corner(net: Network, vertex: int) -> Network:
    """The corner at ``vertex`` removed (the two curves it separated become one). Junctions of
    three or more regions are implied by the regions and cannot be removed."""
    v = _vertex(net, vertex)
    _, junction = _boundary_state(net, v)
    if junction:
        raise ValueError(f"vertex {v} is a junction of three or more regions: it is implied by "
                         "the regions and cannot be removed")  # fmt: skip
    if v not in net.corners:
        raise ValueError(f"vertex {v} is not a corner")
    return replace(net, corners=net.corners - {v})


# -- patch specification ----------------------------------------------------------------------


def set_spec(net: Network, region: int, kind: str, locked: bool = False) -> Network:
    """The surface kind (``network.KINDS``) of ``region`` and its lock."""
    r = _region_ids(net, [region])[0]
    specs = dict(net.specs)
    specs[r] = PatchSpec(str(kind), bool(locked))
    return replace(net, specs=specs)


def set_continuity(net: Network, a: int, b: int, value: str) -> Network:
    """The continuity (``network.CONTINUITY``) across the boundary of two touching regions."""
    if value not in CONTINUITY:
        raise ValueError(f"unknown continuity {value!r}; one of {', '.join(CONTINUITY)}")
    if int(a) == int(b):
        raise ValueError("continuity is set between two different regions")
    ra, rb = _region_ids(net, [a, b])
    _, _, tri = interior_edges(net.triangles, len(net.vertices))
    if (ra, rb) not in adjacent_pairs(net.labels, tri):
        raise ValueError(f"regions {ra} and {rb} do not touch")
    cont = dict(net.continuity)
    cont[(ra, rb)] = value
    return replace(net, continuity=cont)


__all__ = ["add_corner", "adjacent_pairs", "assign_triangles", "boundary_vertices", "fit_kind",
           "from_segmentation", "interior_edges", "junction_mask", "merge_regions",
           "mode1_regions", "move_corner", "pieces", "regions_at", "remove_corner",
           "set_continuity", "set_spec", "split_region"]  # fmt: skip
