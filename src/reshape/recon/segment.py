"""E3 baseline: cut at classified edges, then region growing with simplest-type analytic fits.

No B-Rep is built. Stages:
 1. cut edges (predicted sharp, optionally tangent; or the oracle sharp + tangent edges);
 2. smooth groups = connected triangle components over uncut edges;
 3. whole-group fit with the simplest of plane, sphere, cylinder, cone, torus whose maximum
    vertex distance is within tau; accepted groups are final regions;
 4. otherwise sequential seeded region growing inside the group (grow while all three vertices of
    a triangle are within tau of the model; refit the same type on the grown region; repeat),
    then merging of adjacent regions of the same type that a joint fit accepts;
 5. leftovers become ``freeform`` regions.

Freeform (B-spline) regions: a group without an analytic fit is also fitted as one B-spline
surface (``recon.freeform``: vertex distance within tau and facet-consistent, like an analytic
fit). It is used when the analytic split of the group is not clean (a leftover without a fit,
or more than ``split_max_regions`` regions: analytic patches approximating a freeform
surface); a clean split keeps its analytic regions. Leftovers of a split without a group
B-spline are fitted one by one. A group that wraps around a crease (a blade cut at its
trailing edge) becomes two B-spline regions on one surface, split along an iso-parameter line
(``split`` in their parameters: the twin region and the line).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .meshgraph import EdgeTable

FREEFORM = "freeform"  # no surface fit: the region stays faceted
BSPLINE = "bspline"  # freeform region fitted as a B-spline surface
SPLIT_OVERLAP = 0.03  # parameter overlap of the two surfaces of a split wrapped region


@dataclass(frozen=True, slots=True)
class SegParams:
    tau_mm: float = 0.01
    seed_min_tri: int = 20  # minimum triangles of a seed patch
    n_seeds: int = 4
    max_regions_per_group: int = 80
    refit_rounds: int = 4
    deadline_s: float = 120.0
    facet_cap_mm: float | None = None  # the mesh's faceting error bounds the facet test
    type_order: tuple[str, ...] = F.TYPE_ORDER  # parameter-count order (docs 04 section 7.1B)
    facet_check: bool = True  # facet consistency of docs 02 section 9.3
    freeform_fit: bool = True  # fit regions without an analytic surface as B-splines
    merge_across_groups: bool = True  # adjacent regions on one surface become one region
    split_max_regions: int = 8  # a cleaner analytic split than this beats a group B-spline


class _Ctx:
    def __init__(self, table: EdgeTable):
        self.V, self.T = table.vertices, table.triangles
        self.facet_cap: float | None = None
        self.m = len(self.T)
        self.fn = table.tri_normal
        self.area = table.tri_area
        self.cen = self.V[self.T].mean(axis=1)
        t = table.tri
        rows = np.concatenate([t[:, 0], t[:, 1]])
        cols = np.concatenate([t[:, 1], t[:, 0]])
        self.adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.m, self.m))

    def neighbors(self, tris: np.ndarray) -> np.ndarray:
        if len(tris) == 0:
            return tris
        sub = self.adj[tris]
        return np.unique(sub.indices)

    def region_data(self, tris: np.ndarray):
        vi = np.unique(self.T[tris])
        P = self.V[vi]
        FN = self.fn[tris]
        TC = self.cen[tris]
        w = self.area[tris][:, None] * FN
        vn = np.zeros((len(self.V), 3))
        for k in range(3):
            np.add.at(vn, self.T[tris][:, k], w)
        VN = vn[vi]
        nr = np.linalg.norm(VN, axis=1, keepdims=True)
        VN = np.divide(VN, nr, out=np.zeros_like(VN), where=nr > 0)
        return vi, P, FN, TC, VN


def _tri_resid_ok(ctx: _Ctx, tris: np.ndarray, fit: F.Fit, tau: float, facet: bool) -> np.ndarray:
    P = ctx.V[ctx.T[tris].ravel()]
    r = np.abs(F.residuals(fit.kind, fit.params, P)).reshape(-1, 3).max(axis=1)
    ok = r <= tau
    if facet and ok.any():
        ok[ok] = F.facet_ok(fit.kind, fit.params, ctx.V, ctx.T[tris[ok]], tau, cap=ctx.facet_cap)
    return ok


def _simplest(ctx: _Ctx, tris: np.ndarray, params: SegParams):
    """Simplest type (in ``params.type_order``) within tau and facet-consistent."""
    _, P, FN, TC, VN = ctx.region_data(tris)
    best = None
    for kind in params.type_order:
        f = F.fit_type(kind, P, FN, TC, VN)
        if f is None:
            continue
        if f.max_resid <= params.tau_mm and (
            not params.facet_check
            or F.facet_ok(
                kind, f.params, ctx.V, ctx.T[tris], params.tau_mm, cap=ctx.facet_cap
            ).all()
        ):
            return f, True
        if best is None or f.rms < best.rms:
            best = f
    return best, False


def _grow(ctx, seed_tris, group_mask, assigned, fit, tau, params):
    """Grow a region from ``seed_tris`` while triangles fit; refit the same type; repeat."""
    region = np.zeros(ctx.m, bool)
    region[seed_tris] = True
    last_size = -1
    for _ in range(params.refit_rounds + 1):
        while True:
            tris = np.nonzero(region)[0]
            cand = ctx.neighbors(tris)
            cand = cand[group_mask[cand] & ~assigned[cand] & ~region[cand]]
            if len(cand) == 0:
                break
            ok = _tri_resid_ok(ctx, cand, fit, tau, params.facet_check)
            if not ok.any():
                break
            region[cand[ok]] = True
        tris = np.nonzero(region)[0]
        if len(tris) == last_size:
            break
        last_size = len(tris)
        _, P, FN, TC, VN = ctx.region_data(tris)
        nf = F.fit_type(fit.kind, P, FN, TC, VN)
        if nf is None or nf.max_resid > tau:
            break
        if (
            params.facet_check
            and not F.facet_ok(nf.kind, nf.params, ctx.V, ctx.T[tris], tau, cap=ctx.facet_cap).all()
        ):
            break
        fit = nf
    return np.nonzero(region)[0], fit


def _seed_patch(ctx, seed, group_mask, assigned, n_min):
    patch = np.array([seed])
    inpatch = np.zeros(ctx.m, bool)
    inpatch[seed] = True
    while len(patch) < n_min:
        cand = ctx.neighbors(patch)
        cand = cand[group_mask[cand] & ~assigned[cand] & ~inpatch[cand]]
        if len(cand) == 0:
            break
        # add nearest first so that the patch stays compact
        d = np.linalg.norm(ctx.cen[cand] - ctx.cen[seed], axis=1)
        cand = cand[np.argsort(d)][: max(n_min - len(patch), 1)]
        inpatch[cand] = True
        patch = np.concatenate([patch, cand])
    return patch


def _pick_seeds(ctx, free: np.ndarray, k: int, rng) -> list[int]:
    if len(free) <= k:
        return list(free)
    cand = free if len(free) <= 3000 else rng.choice(free, 3000, replace=False)
    seeds = [int(cand[np.argmax(ctx.area[cand])])]
    d = np.linalg.norm(ctx.cen[cand] - ctx.cen[seeds[0]], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        seeds.append(int(cand[j]))
        d = np.minimum(d, np.linalg.norm(ctx.cen[cand] - ctx.cen[cand[j]], axis=1))
    return seeds


def _components(ctx, tris: np.ndarray) -> list[np.ndarray]:
    sub = ctx.adj[tris][:, tris]
    n, lab = connected_components(sub, directed=False)
    return [tris[lab == i] for i in range(n)]


def _split_group(ctx, tris, params, rng, deadline, max_regions=None):
    max_regions = params.max_regions_per_group if max_regions is None else max_regions
    group_mask = np.zeros(ctx.m, bool)
    group_mask[tris] = True
    assigned = np.zeros(ctx.m, bool)
    regions: list[tuple[np.ndarray, str, Any]] = []
    tau = params.tau_mm
    n_min = params.seed_min_tri
    while len(regions) < max_regions and time.perf_counter() < deadline:
        free = np.nonzero(group_mask & ~assigned)[0]
        if len(free) == 0:
            break
        best = None
        for seed in _pick_seeds(ctx, free, params.n_seeds, rng):
            patch = _seed_patch(ctx, seed, group_mask, assigned, n_min)
            fit, ok = _simplest(ctx, patch, params)
            if not ok:
                continue
            reg, fit = _grow(ctx, patch, group_mask, assigned, fit, tau, params)
            area = ctx.area[reg].sum()
            if best is None or area > best[0]:
                best = (area, reg, fit)
        if best is None:
            if n_min > 4:
                n_min = max(4, n_min // 3)
                continue
            break
        _, reg, fit = best
        assigned[reg] = True
        regions.append((reg, fit.kind, fit))
        n_min = params.seed_min_tri
    left = np.nonzero(group_mask & ~assigned)[0]
    if len(left):
        for comp in _components(ctx, left):
            regions.append((comp, FREEFORM, None))
    return _merge_regions(ctx, regions, params, deadline)


def _merge_regions(ctx, regions, params, deadline):
    """Merge adjacent regions of the same analytic type if a joint fit is within tau."""
    changed = True
    tau = params.tau_mm
    while changed and len(regions) > 1 and time.perf_counter() < deadline:
        changed = False
        owner = {}
        for i, (r, *_rest) in enumerate(regions):
            for t in r:
                owner[int(t)] = i
        pairs = set()
        for i, (r, *_rest) in enumerate(regions):
            nb = ctx.neighbors(r)
            for t in nb:
                j = owner.get(int(t))
                if j is not None and j != i:
                    pairs.add((min(i, j), max(i, j)))
        for i, j in sorted(pairs, key=lambda p: len(regions[p[0]][0]) + len(regions[p[1]][0])):
            ki, kj = regions[i][1], regions[j][1]
            if ki != kj or ki == FREEFORM:
                continue
            tris = np.concatenate([regions[i][0], regions[j][0]])
            _, P, FN, TC, VN = ctx.region_data(tris)
            f = F.fit_type(ki, P, FN, TC, VN)
            if (
                f is not None
                and f.max_resid <= tau
                and (
                    not params.facet_check
                    or F.facet_ok(ki, f.params, ctx.V, ctx.T[tris], tau, cap=ctx.facet_cap).all()
                )
            ):
                regions[i] = (tris, ki, f)
                regions.pop(j)
                changed = True
                break
    return regions


def _merge_across(ctx: _Ctx, table: EdgeTable, labels, types, fits, params: SegParams,
                  deadline: float):  # fmt: skip
    """Merge adjacent analytic regions that lie on one surface: a joint fit, of the larger
    region's type or else of the smaller one's, within tau and facet-consistent. Edges
    classified tangent or sharp inside one surface must not split a face: at the seam of the
    original surface the tessellation leaves two-triangle strips that pass for planes within
    tau, cut off the cone they belong to (their corners then lie on one line with the cone's
    other corners, and the face's seam split an edge next to a corner). Returns relabelled
    (labels, types, fits, number of merges); split twins of wrapped freeform regions are
    renumbered too."""
    a, b = labels[table.tri[:, 0]], labels[table.tri[:, 1]]
    diff = a != b
    pairs = np.unique(np.sort(np.stack([a[diff], b[diff]], 1), axis=1), axis=0)
    parent = {r: r for r in types}

    def root(r):
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    types = dict(types)
    size = np.bincount(labels, minlength=len(types))
    members = {r: np.flatnonzero(labels == r) for r in types}
    cur = dict(fits)
    n = 0
    order = np.argsort(size[pairs].sum(axis=1), kind="stable")
    for i, j in pairs[order]:
        if time.perf_counter() > deadline:
            break
        ri, rj = root(int(i)), root(int(j))
        if ri == rj:
            continue
        if types[ri] == BSPLINE or types[rj] == BSPLINE:
            # an analytic sliver at the border of a freeform region (border facets that pass
            # for a plane within tau) belongs to the B-spline surface when its own vertices
            # and facets lie on that surface: else its corners with the surface and the next
            # face are ill-conditioned (a 0.29 mm overshoot on the benchmark)
            ri, rj = (ri, rj) if types[ri] == BSPLINE else (rj, ri)
            if types[rj] not in F.TYPE_ORDER or len(members[rj]) > len(members[ri]):
                continue
            g = cur[ri].params
            P = ctx.V[np.unique(ctx.T[members[rj]])]
            if np.abs(F.residuals(BSPLINE, g, P)).max() > params.tau_mm or (
                params.facet_check
                and not F.facet_ok(BSPLINE, g, ctx.V, ctx.T[members[rj]], params.tau_mm,
                                   cap=ctx.facet_cap).all()
            ):  # fmt: skip
                continue
            parent[rj] = ri
            members[ri] = np.concatenate([members[ri], members[rj]])
            n += 1
            continue
        if types[ri] not in F.TYPE_ORDER or types[rj] not in F.TYPE_ORDER:
            continue
        if len(members[rj]) > len(members[ri]):
            ri, rj = rj, ri
        tris = np.concatenate([members[ri], members[rj]])
        _, P, FN, TC, VN = ctx.region_data(tris)
        for k in dict.fromkeys((types[ri], types[rj])):
            f = F.fit_type(k, P, FN, TC, VN)
            if f is None or f.max_resid > params.tau_mm:
                continue
            if (
                params.facet_check
                and not F.facet_ok(
                    k, f.params, ctx.V, ctx.T[tris], params.tau_mm, cap=ctx.facet_cap
                ).all()
            ):
                continue
            parent[rj] = ri
            members[ri] = tris
            cur[ri] = f
            types[ri] = k
            n += 1
            break
    if not n:
        return labels, types, fits, 0
    roots = sorted({root(r) for r in types})
    new_id = {r: i for i, r in enumerate(roots)}
    remap = np.array([new_id[root(r)] for r in range(len(types))])
    new_types = {new_id[r]: types[r] for r in roots}
    new_fits = {}
    for r in roots:
        f = cur[r]
        if f is not None and f.kind == BSPLINE and "split" in f.params:
            g = dict(f.params)
            g["split"] = {**g["split"], "twin": int(remap[g["split"]["twin"]])}
            f = F.Fit(f.kind, g, f.max_resid, f.rms)
        new_fits[new_id[r]] = f
    return remap[labels], new_types, new_fits, n


def _freeform(ctx: _Ctx, table: EdgeTable, tris: np.ndarray, crease_edges: np.ndarray,
              params: SegParams) -> tuple[F.Fit, Any] | None:  # fmt: skip
    """B-spline fit of the triangles ``tris`` accepted like an analytic fit (vertex distance
    within tau, facet-consistent); ``crease_edges`` (edge-table indices) are sharp edges with
    both triangles in ``tris`` (the region is cut open there). ``(Fit, FreeformResult)``."""
    from .freeform import fit_freeform

    vi, inv = np.unique(ctx.T[tris], return_inverse=True)
    crease = np.searchsorted(vi, table.edges[crease_edges]) if len(crease_edges) else None
    res = fit_freeform(ctx.V[vi], inv.reshape(-1, 3), params.tau_mm, crease=crease)
    if res is None or res.max_resid > params.tau_mm:
        return None
    g = {"surface": res.surface}
    if params.facet_check and not F.facet_ok(BSPLINE, g, ctx.V, ctx.T[tris], params.tau_mm,
                                             cap=ctx.facet_cap).all():  # fmt: skip
        return None
    return F.Fit(BSPLINE, g, res.max_resid, res.rms), res


def _freeform_regions(tris: np.ndarray, fit: F.Fit, res: Any, first_label: int):
    """The region(s) of an accepted group B-spline: one, or two on either side of the split
    line of a wrapped region (each with its part of the surface and its twin)."""
    if res.split_u is None:
        return [(tris, BSPLINE, fit)]
    side = res.tri_uv[:, 0] >= res.split_u
    su = float(res.split_u)
    out = []
    for k, sel in enumerate((~side, side)):
        lo, hi = (0.0, min(1.0, su + SPLIT_OVERLAP)) if k == 0 else (max(0.0, su - SPLIT_OVERLAP),
                                                                      1.0)  # fmt: skip
        g = {
            "surface": fit.params["surface"],
            "u_range": (lo, hi),
            "split": {"u": su, "twin": first_label + 1 - k, "side": -1 if k == 0 else 1},
        }
        out.append((tris[sel], BSPLINE, F.Fit(BSPLINE, g, fit.max_resid, fit.rms)))
    return out


def segment(table: EdgeTable, cut: np.ndarray, params: SegParams | None = None, seed: int = 0,
            sharp: np.ndarray | None = None):  # fmt: skip
    """Segment the mesh; returns (labels per triangle, {label: type}, info). ``sharp`` (per
    edge, default ``cut``) marks the creases along which a wrapped region is cut open."""
    params = params or SegParams()
    t0 = time.perf_counter()
    deadline = t0 + params.deadline_s
    ctx = _Ctx(table)
    ctx.facet_cap = params.facet_cap_mm
    rng = np.random.default_rng(seed)
    keep = ~cut
    tri = table.tri[keep]
    g = sp.coo_matrix((np.ones(len(tri)), (tri[:, 0], tri[:, 1])), shape=(ctx.m, ctx.m))
    n_groups, glab = connected_components(g, directed=False)
    labels = np.full(ctx.m, -1, dtype=np.int64)
    types: dict[int, str] = {}
    fits: dict[int, Any] = {}  # the fit each region was accepted with (None: freeform)
    nxt = 0
    n_split = 0
    n_freeform_groups = 0
    timed_out = False
    sharp = cut if sharp is None else sharp
    order = np.argsort(np.bincount(glab, minlength=n_groups))[::-1]
    members = np.argsort(glab, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(glab, minlength=n_groups))])
    for gi in order:
        tris = members[bounds[gi] : bounds[gi + 1]]
        if time.perf_counter() > deadline:
            timed_out = True
            labels[tris] = nxt
            types[nxt] = FREEFORM
            fits[nxt] = None
            nxt += 1
            continue
        fit, ok = _simplest(ctx, tris, params)
        if ok:
            labels[tris] = nxt
            types[nxt] = fit.kind
            fits[nxt] = fit
            nxt += 1
            continue
        n_split += 1
        ff = None
        if params.freeform_fit:
            ing = np.zeros(ctx.m, bool)
            ing[tris] = True
            ce = np.flatnonzero(sharp & ing[table.tri[:, 0]] & ing[table.tri[:, 1]])
            ff = _freeform(ctx, table, tris, ce, params)
        if ff is not None:
            parts = _split_group(ctx, tris, params, rng, deadline, params.split_max_regions)
            if len(parts) >= params.split_max_regions or any(k == FREEFORM for _r, k, _f in parts):
                parts = _freeform_regions(tris, ff[0], ff[1], nxt)
                n_freeform_groups += 1
        else:
            parts = _split_group(ctx, tris, params, rng, deadline)
            if params.freeform_fit:  # leftovers without a fit: one B-spline each, if any fits
                done = []
                for reg, kind, fit in parts:
                    if kind == FREEFORM and time.perf_counter() < deadline:
                        f2 = _freeform(ctx, table, reg, np.zeros(0, int), params)
                        if f2 is not None and f2[1].split_u is None:
                            kind, fit = BSPLINE, f2[0]
                    done.append((reg, kind, fit))
                parts = done
        for reg, kind, fit in parts:
            labels[reg] = nxt
            types[nxt] = kind
            fits[nxt] = fit
            nxt += 1
    n_merged = 0
    if params.merge_across_groups and time.perf_counter() < deadline:
        labels, types, fits, n_merged = _merge_across(ctx, table, labels, types, fits, params,
                                                      deadline)  # fmt: skip
    info = {
        "n_groups": int(n_groups),
        "n_groups_split": n_split,
        "n_groups_freeform": n_freeform_groups,
        "n_merged_across_groups": n_merged,
        "n_regions": len(types),
        "timed_out": timed_out,
        "seconds": time.perf_counter() - t0,
        "fits": fits,
    }
    return labels, types, info
