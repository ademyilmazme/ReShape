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

FREEFORM = "freeform"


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


def _split_group(ctx, tris, params, rng, deadline):
    group_mask = np.zeros(ctx.m, bool)
    group_mask[tris] = True
    assigned = np.zeros(ctx.m, bool)
    regions: list[tuple[np.ndarray, str, Any]] = []
    tau = params.tau_mm
    n_min = params.seed_min_tri
    while len(regions) < params.max_regions_per_group and time.perf_counter() < deadline:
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


def segment(table: EdgeTable, cut: np.ndarray, params: SegParams | None = None, seed: int = 0):
    """Segment the mesh; returns (labels per triangle, {label: type}, info)."""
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
    timed_out = False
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
        for reg, kind, fit in _split_group(ctx, tris, params, rng, deadline):
            labels[reg] = nxt
            types[nxt] = kind
            fits[nxt] = fit
            nxt += 1
    info = {
        "n_groups": int(n_groups),
        "n_groups_split": n_split,
        "n_regions": nxt,
        "timed_out": timed_out,
        "seconds": time.perf_counter() - t0,
        "fits": fits,
    }
    return labels, types, info
