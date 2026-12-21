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
(``split`` in their parameters: the twin region and the line). A tube that no crease opens
(an airfoil whose trailing edge fades) is one region on a surface closed round it
(``recon.tube``), unless its analytic split is all primitives.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from . import workclock
from .absorb import absorb_parts, absorb_regions, leftover_splines
from .groupspline import freeform_fit as _freeform
from .groupspline import freeform_regions as _freeform_regions
from .groupspline import tube_fit as _tube
from .meshgraph import EdgeTable
from .partition import refine as refine_partition

FREEFORM = "freeform"  # no surface fit: the region stays faceted
BSPLINE = "bspline"  # freeform region fitted as a B-spline surface
WORK_BUDGET = 15000.0  # segmentation work per mesh (``workclock`` units; ~55-100 per second)


@dataclass(frozen=True, slots=True)
class SegParams:
    tau_mm: float = 0.01
    seed_min_tri: int = 20  # minimum triangles of a seed patch
    n_seeds: int = 4
    max_regions_per_group: int = 80
    refit_rounds: int = 4
    work_budget: float = WORK_BUDGET  # fitting work (``workclock`` units), not seconds
    facet_cap_mm: float | None = None  # the mesh's faceting error bounds the facet test
    type_order: tuple[str, ...] = F.TYPE_ORDER  # parameter-count order (docs 04 section 7.1B)
    facet_check: bool = True  # facet consistency of docs 02 section 9.3
    freeform_fit: bool = True  # fit regions without an analytic surface as B-splines
    merge_across_groups: bool = True  # adjacent regions on one surface become one region
    split_max_regions: int = 8  # a cleaner analytic split than this beats a group B-spline
    global_select: bool = False  # report 36: the network of least description length
    select_work: float = 6000.0  # its own work budget (``workclock`` units)


LOCAL_SAG_DEG = 60.0  # adjacencies up to this dihedral bound a facet's own chordal error
LOCAL_SAG_FACTOR = 2.0  # as the mesh's global estimate (``facet_cap_mm`` = 2 x sagitta)


class _Ctx:
    def __init__(self, table: EdgeTable, facet_cap: float | None = None):
        self.V, self.T = table.vertices, table.triangles
        self.facet_cap = facet_cap
        self.m = len(self.T)
        self.fn = table.tri_normal
        self.area = table.tri_area
        self.cen = self.V[self.T].mean(axis=1)
        t = table.tri
        rows = np.concatenate([t[:, 0], t[:, 1]])
        cols = np.concatenate([t[:, 1], t[:, 0]])
        self.adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.m, self.m))
        # per facet: how far the surface it stands for may bulge from it, from its own smooth
        # adjacencies (``d_perp * angle / 8``, as ``mesh.stl``'s estimate, whose 15 degree limit
        # leaves out the tightly curved strips of a coarse tessellation: an aerofoil's edges)
        d = self.cen[t[:, 1]] - self.cen[t[:, 0]]
        d_perp = np.linalg.norm(d - (d * table.direction).sum(1, keepdims=True) * table.direction,
                                axis=1)  # fmt: skip
        sag = np.where(table.alpha <= np.radians(LOCAL_SAG_DEG), d_perp * table.alpha / 8.0, 0.0)
        self.local_sag = np.zeros(self.m)
        np.maximum.at(self.local_sag, t[:, 0], sag)
        np.maximum.at(self.local_sag, t[:, 1], sag)

    def cap(self, tris: np.ndarray) -> np.ndarray | None:
        """Per triangle of ``tris``: the bound of the facet test's sag term (``None``: none)."""
        if self.facet_cap is None:
            return None
        return np.maximum(self.facet_cap, LOCAL_SAG_FACTOR * self.local_sag[tris])

    def facet_ok(self, kind: str, g: dict, tris: np.ndarray, tau: float) -> np.ndarray:
        """``fits.facet_ok`` of the triangles ``tris``. A B-spline's sag allowance is each
        facet's own chordal bound (``cap``): its own curvature, where the fit is too smooth,
        would narrow the allowance it is judged by."""
        if kind == BSPLINE and self.facet_cap is not None:
            lim = self.cap(tris) + tau
            return F.facet_distance(kind, g, self.V, self.T[tris], accept_mm=lim) <= lim
        # analytic types keep the mesh's global cap: a larger one per facet lets a sphere
        # through a cone band's two circles pass for the cone (disk_000, 45 degree bands)
        return F.facet_ok(kind, g, self.V, self.T[tris], tau, cap=self.facet_cap)

    def neighbors(self, tris: np.ndarray) -> np.ndarray:
        if len(tris) == 0:
            return tris
        sub = self.adj[tris]
        return np.unique(sub.indices)

    def weights(self, tris: np.ndarray) -> np.ndarray:
        """Per vertex of ``region_data`` (its order): a third of the area of its triangles in
        ``tris`` (the share of the surface it samples)."""
        vi, inv = np.unique(self.T[tris], return_inverse=True)
        return np.bincount(inv.reshape(-1), weights=np.repeat(self.area[tris] / 3.0, 3),
                           minlength=len(vi))  # fmt: skip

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
        ok[ok] = ctx.facet_ok(fit.kind, fit.params, tris[ok], tau)
    return ok


def _simplest(ctx: _Ctx, tris: np.ndarray, params: SegParams):
    """Simplest type (in ``params.type_order``) within tau and facet-consistent; a richer type
    when it fits far closer (``fits.choose``)."""
    _, P, FN, TC, VN = ctx.region_data(tris)
    tau = params.tau_mm

    def accepted(f) -> bool:
        return f.max_resid <= tau and (
            not params.facet_check or ctx.facet_ok(f.kind, f.params, tris, tau).all()
        )

    W = ctx.weights(tris)
    return F.choose(tuple(params.type_order), lambda k: F.fit_type(k, P, FN, TC, VN, W), accepted,
                    tau)  # fmt: skip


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
        nf = F.fit_type(fit.kind, P, FN, TC, VN, ctx.weights(tris))
        if nf is None or nf.max_resid > tau:
            break
        if params.facet_check and not ctx.facet_ok(nf.kind, nf.params, tris, tau).all():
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


MEDIAN_SLACK = 1.5  # an analytic region within this times the B-spline's median is a primitive


def primitive_median(spline_median: float, tau: float) -> float:
    """Median vertex distance below which an analytic region of a group that one B-spline fits
    is a primitive of the part: exact (``fits.EXACT_FRACTION * tau``, a CAD tessellation) or no
    farther from its points than the B-spline is (``MEDIAN_SLACK`` times: the noise of a scanned
    mesh). A region that grew until its distance reached tau on a freeform surface has its
    distances spread up to tau, and a continuously varying curvature must not make new faces.
    The median, not the RMS: a few band triangles of a tangent neighbour, taken while growing,
    raise a primitive's RMS but not its median."""
    return max(F.EXACT_FRACTION * tau, MEDIAN_SLACK * spline_median)


def _median_resid(ctx: _Ctx, tris: np.ndarray, fit: F.Fit) -> float:
    """Area-weighted median vertex distance (a fine band of a neighbour weighs its area)."""
    P = ctx.V[np.unique(ctx.T[tris])]
    r = np.abs(F.residuals(fit.kind, fit.params, P))
    w = ctx.weights(tris)
    order = np.argsort(r)
    cw = np.cumsum(w[order])
    return float(r[order][np.searchsorted(cw, 0.5 * cw[-1])])


def _split_group(ctx, tris, params, rng, deadline, max_regions=None, exact_median=None):
    """Regions of one group by seeded growing of analytic fits. ``exact_median``: the group has
    a B-spline fit; splitting stops (``None``) at the first region whose median vertex distance
    exceeds it (not a primitive of the part but a patch of a freeform surface,
    ``primitive_median``)."""
    max_regions = params.max_regions_per_group if max_regions is None else max_regions
    group_mask = np.zeros(ctx.m, bool)
    group_mask[tris] = True
    assigned = np.zeros(ctx.m, bool)
    regions: list[tuple[np.ndarray, str, Any]] = []
    tau = params.tau_mm
    n_min = params.seed_min_tri
    while len(regions) < max_regions and workclock.now() < deadline:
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
            # with a group B-spline, a region that fits like a primitive comes before a larger
            # one that does not (a seed on a corner of two fillets takes a cone across both)
            exact = exact_median is None or _median_resid(ctx, reg, fit) <= exact_median
            key = (exact, ctx.area[reg].sum())
            if best is None or key > best[0]:
                best = (key, reg, fit)
        if best is None:
            if n_min > 4:
                n_min = max(4, n_min // 3)
                continue
            break
        _, reg, fit = best
        if exact_median is not None and _median_resid(ctx, reg, fit) > exact_median:
            # a seed on a fillet torus takes the simpler cylinder or plane that fits it locally;
            # on the grown region the right type fits exactly: choose again, grow again
            f2, ok2 = _simplest(ctx, reg, params)
            if not ok2 or _median_resid(ctx, reg, f2) > exact_median:
                return None
            reg, fit = _grow(ctx, reg, group_mask, assigned, f2, tau, params)
            if _median_resid(ctx, reg, fit) > exact_median:
                return None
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
    while changed and len(regions) > 1 and workclock.now() < deadline:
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
            f = F.fit_type(ki, P, FN, TC, VN, ctx.weights(tris))
            if (
                f is not None
                and f.max_resid <= tau
                and (not params.facet_check or ctx.facet_ok(ki, f.params, tris, tau).all())
            ):
                regions[i] = (tris, ki, f)
                regions.pop(j)
                changed = True
                break
    return regions


PRIMITIVE_SHARE = 0.5  # exact primitives over this share of a tube's area: no closed surface
MERGE_CAP = 60.0 * np.pi / 180.0  # across a sharper crease only the larger region's own type
MERGE_PASSES = 6


def _merge_across(ctx: _Ctx, table: EdgeTable, labels, types, fits, params: SegParams,
                  deadline: float, tried: set):  # fmt: skip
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
    pairs, inv = np.unique(np.sort(np.stack([a[diff], b[diff]], 1), axis=1), axis=0,
                           return_inverse=True)  # fmt: skip
    # the largest dihedral along each shared boundary: a crease above the tessellation cap is
    # a real edge, never merged (and not fitted)
    crease = np.zeros(len(pairs))
    np.maximum.at(crease, inv.reshape(-1), table.alpha[diff])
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
    for i, j, c in zip(pairs[order, 0], pairs[order, 1], crease[order], strict=True):
        if workclock.now() > deadline:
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
                and not ctx.facet_ok(BSPLINE, g, members[rj], params.tau_mm).all()
            ):  # fmt: skip
                continue
            parent[rj] = ri
            members[ri] = np.concatenate([members[ri], members[rj]])
            n += 1
            continue
        if types[ri] not in F.TYPE_ORDER or types[rj] not in F.TYPE_ORDER:
            continue
        creased = c > MERGE_CAP
        if len(members[rj]) > len(members[ri]):
            ri, rj = rj, ri
        # the regions by their triangles (ids change between passes): an unchanged pair that
        # failed in an earlier pass fails again
        key = (int(members[ri].min()), len(members[ri]), int(members[rj].min()), len(members[rj]))
        if key in tried:
            continue
        tried.add(key)
        tris = np.concatenate([members[ri], members[rj]])
        _, P, FN, TC, VN = ctx.region_data(tris)

        def accepted(f, tris=tris) -> bool:
            return f.max_resid <= params.tau_mm and (
                not params.facet_check
                or ctx.facet_ok(f.kind, f.params, tris, params.tau_mm).all()
            )  # fmt: skip

        # the larger region's type first; else the union's own type among all primitives
        # (the strips of a fillet torus, cut at its facets, are planes and spheres: only the
        # torus fits their union)
        W = ctx.weights(tris)
        f = F.fit_type(types[ri], P, FN, TC, VN, W)
        if creased:  # across a sharp crease: only the larger region's own surface, fitting both
            # (the facets at a cusp of a spindle torus, coarsely tessellated, meet at over 60 deg)
            if f is None or not accepted(f):
                continue
        elif f is None or not accepted(f):
            f, ok = F.choose(F.TYPE_ORDER,
                             lambda k, P=P, FN=FN, TC=TC, VN=VN, W=W: F.fit_type(k, P, FN, TC, VN,
                                                                                  W),
                             accepted, params.tau_mm)  # fmt: skip
            if not ok:
                continue
        parent[rj] = ri
        members[ri] = tris
        cur[ri] = f
        types[ri] = f.kind
        n += 1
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


def _cover(ctx, table, parts, params, deadline):
    """The leftovers of a split: a B-spline each, else with their neighbours (``absorb``)."""
    parts = leftover_splines(ctx, table, parts, params, deadline, _freeform)
    return absorb_parts(ctx, table, parts, params, deadline, _freeform)


def segment(table: EdgeTable, cut: np.ndarray, params: SegParams | None = None, seed: int = 0,
            sharp: np.ndarray | None = None):  # fmt: skip
    """Segment the mesh; returns (labels per triangle, {label: type}, info). ``sharp`` (per
    edge, default ``cut``) marks the creases along which a wrapped region is cut open."""
    params = params or SegParams()
    t0 = time.perf_counter()
    deadline = workclock.now() + params.work_budget
    ctx = _Ctx(table, params.facet_cap_mm)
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
        if workclock.now() > deadline:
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
        ff = tube = None
        if params.freeform_fit:
            ing = np.zeros(ctx.m, bool)
            ing[tris] = True
            ce = np.flatnonzero(sharp & ing[table.tri[:, 0]] & ing[table.tri[:, 1]])
            ff = _freeform(ctx, table, tris, ce, params)
            if ff is None:  # a tube that no crease opens: one surface closed round it
                tube = _tube(ctx, table, tris, params, deadline)
        if tube is not None:
            # its primitives when every region is one (the faces of a rounded box's side band,
            # however many); else the split of a group without a surface (1.2: analytic regions,
            # leftovers one B-spline each) when that covers it (a noisy band, whose primitives
            # are not exact) or exact primitives hold most of it (the closed surface would
            # swallow a part's fillets); else the closed surface (an airfoil: its split is
            # patches of cylinders and leftovers, which left it faceted)
            exact = primitive_median(tube[1].median_resid, params.tau_mm)
            parts = _split_group(ctx, tris, params, rng, deadline, exact_median=exact)
            if parts is None or any(k == FREEFORM for _r, k, _f in parts):
                parts = _cover(ctx, table, _split_group(ctx, tris, params, rng, deadline),
                               params, deadline)  # fmt: skip
                prim = sum(float(ctx.area[r].sum()) for r, k, f in parts
                           if k in F.TYPE_ORDER and _median_resid(ctx, r, f) <= exact)  # fmt: skip
                if (any(k == FREEFORM for _r, k, _f in parts)
                        and prim < PRIMITIVE_SHARE * float(ctx.area[tris].sum())):  # fmt: skip
                    parts = [(tris, BSPLINE, tube[0])]
                    n_freeform_groups += 1
        elif ff is not None:
            # the group is one smooth surface within tau: analytic regions only when they are
            # the part's primitives (each as close as the B-spline, or exact), else that surface
            exact = primitive_median(ff[1].median_resid, params.tau_mm)
            parts = _split_group(ctx, tris, params, rng, deadline, params.split_max_regions,
                                 exact_median=exact)  # fmt: skip
            if (parts is None or len(parts) >= params.split_max_regions
                    or any(k == FREEFORM for _r, k, _f in parts)):  # fmt: skip
                parts = _freeform_regions(tris, ff[0], ff[1], nxt)
                n_freeform_groups += 1
        else:
            parts = _split_group(ctx, tris, params, rng, deadline)
            if params.freeform_fit:
                parts = _cover(ctx, table, parts, params, deadline)
        for reg, kind, fit in parts:
            labels[reg] = nxt
            types[nxt] = kind
            fits[nxt] = fit
            nxt += 1
    n_merged = n_moved = 0
    tried: set = set()
    for rnd in range(2 if params.merge_across_groups else 0):
        # merge, then give the boundary triangles to the surfaces they lie on (``partition``):
        # tilted fits that kept two halves of one face apart are then exact, and merge
        for _ in range(MERGE_PASSES):
            if workclock.now() >= deadline:
                break
            labels, types, fits, k = _merge_across(ctx, table, labels, types, fits, params,
                                                   deadline, tried)  # fmt: skip
            n_merged += k
            if not k:
                break
        if rnd == 0 and workclock.now() < deadline:
            labels, types, fits, moved = refine_partition(ctx, table, labels, types, fits, params,
                                                          MERGE_CAP)  # fmt: skip
            n_moved += moved
            if not moved:
                break
    n_absorbed = 0
    if params.freeform_fit and workclock.now() < deadline:  # pieces across groups
        labels, types, fits, n_absorbed = absorb_regions(ctx, table, labels, types, fits, params,
                                                         deadline, _freeform)  # fmt: skip
    ginfo = None
    if params.global_select:  # report 36: coordinated union refits, least description length
        from .selection import select_network

        until = workclock.now() + params.select_work
        labels, types, fits, ginfo = select_network(ctx, table, labels, types, fits, params,
                                                    sharp, until)  # fmt: skip
    info = {
        "global_select": ginfo,
        "n_groups": int(n_groups),
        "n_groups_split": n_split,
        "n_groups_freeform": n_freeform_groups,
        "n_merged_across_groups": n_merged,
        "n_triangles_reassigned": n_moved,
        "n_regions_absorbed": n_absorbed,
        "n_regions": len(types),
        "timed_out": timed_out,
        "seconds": time.perf_counter() - t0,
        "fits": fits,
    }
    return labels, types, info
