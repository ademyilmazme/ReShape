"""The segmentation of a mesh: regions with one surface each. Stages:

 1. the exact analytic faces of the whole mesh (``exactsplit``);
 2. smooth groups of what they leave: triangles connected over uncut edges (``cut``: sharp and
    tangent ones), each fitted whole with the simplest of plane, sphere, cylinder, cone, torus
    whose vertices are within tau; otherwise split by seeded region growing (``_split_group``),
    leftovers ``freeform`` (``group_regions``);
 3. over all groups: optionally the network of least description length (``selection``), then
    merging, boundary triangles to the surfaces they lie on, the pieces of turned and extruded
    faces (``sweptjoin``), small pieces (``join_groups``).

Freeform regions: a group without an analytic fit is also fitted as one B-spline surface (within
tau and facet-consistent as well). It is used when the group's analytic split is not clean: a
leftover without a fit, or more than ``split_max_regions`` regions (patches approximating a
freeform surface). Leftovers of a split are fitted one by one. A group that wraps around a crease
(a blade cut at its trailing edge) becomes two regions on one surface, split along an
iso-parameter line (``split``: the twin region and the line); a tube that no crease opens is one
region on a surface closed round it (``recon.tube``), unless its split is all primitives. A group
that has neither, nor a clean split, is tried with the scraps that false creases cut off it.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import fits as F
from . import workclock
from .absorb import absorb_parts, absorb_regions, leftover_splines, planar_faces
from .exactsplit import LARGE_MESH, LEVELS, LOOSE, exact_faces
from .gaps import WALL, smooth_groups
from .groupspline import freeform_fit as _freeform
from .groupspline import freeform_regions as _freeform_regions
from .groupspline import tube_fit as _tube
from .groupspline import with_scraps
from .merge import BSPLINE, FREEFORM, MERGE_CAP, MERGE_PASSES, TOLD, merge_across, merge_regions
from .meshctx import MeshCtx as _Ctx
from .meshgraph import EdgeTable
from .misfit import PARAMETERS
from .partition import compact
from .partition import refine as refine_partition
from .precision import ALONG
from .sweptjoin import join_swept
from .walls import folds, wall

WORK_BUDGET = 16500.0  # segmentation work (``workclock`` units; ~55-100 per second) per mesh, or
# per ``LARGE_MESH`` triangles of a larger one: it has more faces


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
    refine: bool | int = True  # ``fits.fit_type``: evaluations of a fit's refinement
    facet_check: bool = True  # facet consistency of docs 02 section 9.3
    freeform_fit: bool = True  # fit regions without an analytic surface as B-splines
    merge_across_groups: bool = True  # adjacent regions on one surface become one region
    split_max_regions: int = 8  # a cleaner analytic split than this beats a group B-spline
    global_select: bool = False  # report 36: the network of least description length
    select_work: float = 6000.0  # its own work budget (``workclock`` units)

    def fit_options(self) -> dict[str, Any]:
        """What ``fits.fit_type`` is asked beyond its defaults."""
        return {} if self.refine is True else {"refine": self.refine}




def _tri_resid_ok(ctx: _Ctx, tris: np.ndarray, fit: F.Fit, tau: float, facet: bool) -> np.ndarray:
    P = ctx.V[ctx.T[tris].ravel()]
    r = np.abs(F.residuals(fit.kind, fit.params, P)).reshape(-1, 3).max(axis=1)
    ok = r <= tau
    if facet and ok.any():
        ok[ok] = ctx.facet_ok(fit.kind, fit.params, tris[ok], tau)
    return ok


LARGE = 20.0  # times the size of its region: a torus with a larger radius shows no tube there


def straightened(ctx: _Ctx, tris: np.ndarray, f: F.Fit, accepted, tau: float, **options) -> F.Fit:
    """``f``; for a torus with a radius of more than ``LARGE`` times the region's size the plane,
    cylinder or cone that comes before it (``fits.choose``), if one does: the tube is straight
    there. On a few facets of a cone of half a degree the fit of a cone has no start that leads to
    it (its apex is far away) and that of a torus 92 m large has; the tangent of the tube in the
    middle of the region is one."""
    if f.kind != "torus":
        return f
    g, data = f.params, ctx.region_data(tris)
    P = data[1]
    if max(abs(g["R"]), g["r"]) <= LARGE * np.linalg.norm(np.ptp(P, axis=0)):
        return f
    a, q = np.asarray(g["a"], float), P - g["c"]
    z = q @ a
    rho, z = float(np.linalg.norm(q - np.outer(z, a), axis=1).mean()), float(z.mean())
    slope = -z / ((rho - float(g["R"])) or 1e-9)  # of the tangent: the radius by the height
    up, foot = a if slope >= 0.0 else -a, np.asarray(g["c"], float) + z * a
    starts = {"plane": (None,), "cylinder": (None, {"p0": foot, "a": a, "R": rho}),
              "cone": (None, {"apex": foot - rho / max(abs(slope), 1e-9) * up, "a": up,
                              "beta": math.atan(abs(slope))})}  # fmt: skip

    def fit_of(kind: str) -> F.Fit | None:
        if kind == f.kind:
            return f
        fits = [F.fit_type(kind, *data[1:], ctx.weights(tris), init=init, **options)
                for init in starts[kind]]  # fmt: skip
        return min((s for s in fits if s is not None), key=lambda s: s.max_resid, default=None)

    s, ok = F.choose((*starts, f.kind), fit_of, accepted, tau, ctx.facets_exact(tris, tau))
    return s if ok else f


def _simplest(ctx: _Ctx, tris: np.ndarray, params: SegParams):
    """Simplest type (in ``params.type_order``) within tau and facet-consistent; a richer type
    when it fits far closer (``fits.choose``), but no torus that is none (``straightened``)."""
    _, P, FN, TC, VN = ctx.region_data(tris)
    tau = params.tau_mm

    def accepted(f) -> bool:
        return f.max_resid <= tau and (
            not params.facet_check or ctx.facet_ok(f.kind, f.params, tris, tau).all()
        )

    W = ctx.weights(tris)
    f, ok = F.choose(tuple(params.type_order),
                     lambda k: F.fit_type(k, P, FN, TC, VN, W, **params.fit_options()), accepted,
                     tau, ctx.facets_exact(tris, tau))  # fmt: skip
    return (straightened(ctx, tris, f, accepted, tau, **params.fit_options()) if ok else f), ok


def _grow(ctx, seed_tris, group_mask, assigned, fit, tau, params):
    """Grow a region from ``seed_tris`` while triangles fit; refit the same type; repeat."""
    region = np.zeros(ctx.m, bool)
    region[seed_tris] = True
    tris = np.unique(seed_tris)
    last_size = -1
    for _ in range(params.refit_rounds + 1):
        while True:
            cand = ctx.neighbors(tris)
            cand = cand[group_mask[cand] & ~assigned[cand] & ~region[cand]]
            if len(cand) == 0:
                break
            ok = _tri_resid_ok(ctx, cand, fit, tau, params.facet_check)
            if not ok.any():
                break
            region[cand[ok]] = True
            tris = np.sort(np.r_[tris, cand[ok]], kind="stable")
        if len(tris) == last_size:
            break
        last_size = len(tris)
        _, P, FN, TC, VN = ctx.region_data(tris)
        nf = F.fit_type(fit.kind, P, FN, TC, VN, ctx.weights(tris), **params.fit_options())
        if nf is None or nf.max_resid > tau:
            break
        if params.facet_check and not ctx.facet_ok(nf.kind, nf.params, tris, tau).all():
            break
        fit = nf
    return tris, fit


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
SHOWN = 12  # spare vertices of a face that shows how exact the vertices of the mesh are


def primitive_median(spline_median: float, tau: float, exact: bool = False) -> float:
    """Median vertex distance below which an analytic region of a group that one B-spline fits
    is a primitive of the part: exact (``fits.EXACT_FRACTION * tau``, a CAD tessellation) or no
    farther from its points than the B-spline is (``MEDIAN_SLACK`` times: the noise of a scanned
    mesh). A region that grew until its distance reached tau on a freeform surface has its
    distances spread up to tau, and a continuously varying curvature must not make new faces.
    The median, not the RMS: a few band triangles of a tangent neighbour, taken while growing,
    raise a primitive's RMS but not its median.

    ``exact``: the mesh shows faces that its vertices lie on (``shows_exact``). A primitive of the
    part is then as exact (``exactsplit.LOOSE``): cylinders and planes with a median of 0.005 mm
    were three to eleven pieces of a film hole 1 mm wide, and one surface held it to 0.0001."""
    return max((LOOSE if exact else F.EXACT_FRACTION) * tau, MEDIAN_SLACK * spline_median)


def shows_exact(ctx: _Ctx, faces, tau: float) -> bool:
    """Do the exact ``faces`` of a mesh show that its vertices lie on the part: has one of them
    ``SHOWN`` more than it needs, all within the narrowest band (``exactsplit.LEVELS``)? In the
    noise of a scan a few are in one plane by chance; and a plane along two coordinate axes is
    flat however the coordinates were rounded."""
    return any(fit.max_resid <= LEVELS[0] * tau
               and len(np.unique(ctx.T[reg])) >= PARAMETERS[kind] + SHOWN
               and not (kind == "plane" and np.abs(fit.params["n"]).max() >= ALONG)
               for reg, kind, fit in faces)  # fmt: skip


def _split_group(ctx, tris, params, rng, deadline, max_regions=None, exact_median=None, rest=0.0):
    """Regions of one group by seeded growing of analytic fits. ``exact_median``: the group has
    a B-spline fit; splitting stops (``None``) as soon as the regions whose median vertex distance
    exceeds it (no primitives of the part but patches of a freeform surface, ``primitive_median``)
    hold more than the share ``rest`` of its area."""
    room = rest * float(ctx.area[tris].sum())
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
            exact = exact_median is None or ctx.median_resid(reg, fit) <= exact_median
            key = (exact, ctx.area[reg].sum())
            if best is None or key > best[0]:
                best = (key, reg, fit)
        if best is None:
            if n_min > 4:
                n_min = max(4, n_min // 3)
                continue
            break
        _, reg, fit = best
        if exact_median is not None and ctx.median_resid(reg, fit) > exact_median:
            # a seed on a fillet torus takes the simpler cylinder or plane that fits it locally;
            # on the grown region the right type fits exactly: choose again, grow again
            f2, ok2 = _simplest(ctx, reg, params)
            if ok2 and ctx.median_resid(reg, f2) <= exact_median:
                reg, fit = _grow(ctx, reg, group_mask, assigned, f2, tau, params)
            if ctx.median_resid(reg, fit) > exact_median:
                room -= float(ctx.area[reg].sum())
                if room < 0.0:
                    return None
        assigned[reg] = True
        regions.append((reg, fit.kind, fit))
        n_min = params.seed_min_tri
    left = np.nonzero(group_mask & ~assigned)[0]
    if len(left):
        for comp in _components(ctx, left):
            regions.append((comp, FREEFORM, None))
    return merge_regions(ctx, regions, params, deadline)


PRIMITIVE_SHARE = 0.5  # exact primitives over this share of a group's area: no freeform surface


def _exact_area(ctx, parts, exact: float) -> float:
    """Area of the analytic regions among ``parts`` whose median distance is within ``exact``."""
    return sum(float(ctx.area[r].sum()) for r, k, f in parts
               if k in F.TYPE_ORDER and ctx.median_resid(r, f) <= exact)  # fmt: skip


def _primitives(ctx, tris, params, rng, deadline, ff, told, rest=0.0):
    """The analytic regions of a group that the freeform surface ``ff`` holds, ``None`` when that
    surface is its face: they count only when they are the part's primitives (each as close as the
    B-spline, or exact: a stricter test on an exact mesh, that may fail over the share ``rest`` of
    the area), or when one of them holds the group as closely as the B-spline."""
    exact = primitive_median(ff[1].median_resid, params.tau_mm, told)
    parts = _split_group(ctx, tris, params, rng, deadline, params.split_max_regions,
                         exact_median=exact, rest=rest)
    if parts is None and told:
        fit, ok = _simplest(ctx, tris, params)
        if ok and fit.max_resid <= ff[0].max_resid:
            return [(tris, fit.kind, fit)]
    # (a triangle left over is no region that counts)
    if (parts is None or sum(len(r) > 1 for r, _k, _f in parts) >= params.split_max_regions
            or any(k == FREEFORM for _r, k, _f in parts)):  # fmt: skip
        return None
    return parts


def _cover(ctx, table, parts, params, deadline):
    """The leftovers of a split: a B-spline each, else with their neighbours (``absorb``)."""
    parts = leftover_splines(ctx, table, parts, params, deadline, _freeform)
    return absorb_parts(ctx, table, parts, params, deadline, _freeform)


@dataclass(frozen=True, slots=True)
class Groups:
    """``group_regions``: the regions within the groups; ``work_left`` of the budget."""

    ctx: _Ctx
    labels: np.ndarray
    types: dict[int, str]
    fits: dict[int, Any]  # the fit each region was accepted with (None: freeform)
    info: dict[str, Any]
    work_left: float
    seconds: float


def group_regions(table: EdgeTable, cut: np.ndarray, params: SegParams, seed: int = 0,
                  sharp: np.ndarray | None = None) -> Groups:  # fmt: skip
    """The mesh's exact faces and the regions of the smooth groups they leave (``cut``: per
    edge, it separates two groups). ``sharp`` (per edge, default ``cut``) marks the creases along
    which a wrapped region is cut open."""
    t0 = time.perf_counter()
    ctx = _Ctx(table, params.facet_cap_mm)
    budget = params.work_budget * max(1.0, ctx.m / LARGE_MESH)
    deadline = workclock.now() + budget
    rng = np.random.default_rng(seed)
    labels = np.full(ctx.m, -1, dtype=np.int64)
    # the exact analytic faces of the whole mesh first; the groups are of what they leave
    known, _left, ctx.exact_mm = exact_faces(ctx, table, np.arange(ctx.m), params, deadline)
    chance = np.zeros(ctx.m, bool)
    for k, (reg, kind, _fit) in enumerate(known):
        labels[reg] = k
        chance[reg] = len(np.unique(ctx.T[reg])) - PARAMETERS[kind] < TOLD
    told = shows_exact(ctx, known, params.tau_mm)
    glab = smooth_groups(table, cut, labels < 0, ctx.facet_cap, ctx.pairs_of)
    n_groups = int(glab.max()) + 1
    types: dict[int, str] = {}
    fits: dict[int, Any] = {}  # the fit each region was accepted with (None: freeform)
    for k, (_reg, kind, fit) in enumerate(known):
        types[k], fits[k] = kind, fit
    nxt = len(known)
    n_split = 0
    n_freeform_groups = 0
    timed_out = False
    sharp = cut if sharp is None else sharp
    order = np.argsort(np.bincount(glab, minlength=n_groups))[::-1]
    members = np.argsort(glab, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(glab, minlength=n_groups))])
    order = order[labels[members[bounds[order]]] < 0]  # (the others are on an exact face)
    # which groups are one simple surface, before the work on any that is not, and with a budget of
    # its own: a few large ones must not use up what thousands of planes need, nor these what the
    # large ones do. A large wall is one closed surface, and what that leaves of it are more groups
    todo, groups = deque(members[bounds[gi] : bounds[gi + 1]] for gi in order), []
    across = ~folds(table, sharp)
    start = workclock.now()
    until = start + budget
    while todo:
        tris = todo.popleft()
        fit, ok = (None, False) if workclock.now() > until else _simplest(ctx, tris, params)
        got = None
        if not ok and params.freeform_fit and len(tris) > WALL and workclock.now() <= until:
            got = wall(ctx, tris, params, across, until)
        if got is None:
            groups.append((tris, fit if ok else None))
            continue
        labels[got[0]] = nxt
        types[nxt], fits[nxt] = BSPLINE, got[1]
        nxt += 1
        n_freeform_groups += 1
        rest = np.setdiff1d(tris, got[0])
        piece = ctx.pieces(rest, across)
        glab[rest] = n_groups + piece
        todo.extend(rest[piece == k] for k in range(int(piece.max(initial=-1)) + 1))
        n_groups = int(glab.max()) + 1
    deadline += workclock.now() - start
    loose = []  # groups whose one surface is not as close as a face of the part
    for tris, fit in groups:
        if fit is not None or workclock.now() > deadline:
            timed_out |= fit is None
            labels[tris] = nxt
            types[nxt] = FREEFORM if fit is None else fit.kind
            fits[nxt] = fit
            nxt += 1
            continue
        n_split += 1
        ff = tube = None
        if params.freeform_fit:
            inner = ctx.inner_edges(tris)
            ff = _freeform(ctx, table, tris, inner[sharp[inner]], params)
            if ff is None:  # a tube that no crease opens: one surface closed round it
                tube = _tube(ctx, table, tris, params, deadline)
        if tube is not None:
            # its primitives when every region is one (the faces of a rounded box's side band,
            # however many); else the split of a group without a surface (1.2: analytic regions,
            # leftovers one B-spline each) when that covers it (a noisy band, whose primitives
            # are not exact; on an exact mesh they are none) or exact primitives hold most of it
            # (the closed surface would swallow a part's fillets); else the closed surface (an
            # airfoil: its split is patches of cylinders and leftovers, which left it faceted)
            exact = primitive_median(tube[1].median_resid, params.tau_mm, told)
            parts = _split_group(ctx, tris, params, rng, deadline, exact_median=exact)
            if parts is None or any(k == FREEFORM for _r, k, _f in parts):
                parts = _cover(ctx, table, _split_group(ctx, tris, params, rng, deadline),
                               params, deadline)  # fmt: skip
                if ((told or any(k == FREEFORM for _r, k, _f in parts))
                        and _exact_area(ctx, parts, exact)
                        < PRIMITIVE_SHARE * float(ctx.area[tris].sum())):  # fmt: skip
                    parts = [(tris, BSPLINE, tube[0])]
                    n_freeform_groups += 1
        elif ff is not None:
            # the group is one smooth surface within tau: its primitives, else that surface
            parts = _primitives(ctx, tris, params, rng, deadline, ff, told)
            if parts is None:
                parts = _freeform_regions(tris, ff[0], ff[1], nxt)
                n_freeform_groups += 1
                if told and ff[0].max_resid > LOOSE * params.tau_mm:
                    loose.append((tris, ff))
        else:
            parts = _split_group(ctx, tris, params, rng, deadline)
            whole = None
            if params.freeform_fit and any(k == FREEFORM for _r, k, _f in parts):
                whole = with_scraps(ctx, table, tris, np.where(labels < 0, glab, n_groups + labels),
                                    (labels >= 0) & ~chance)  # fmt: skip
            one = None if whole is None else (
                _freeform(ctx, table, whole, np.zeros(0, int), params)
                or _tube(ctx, table, whole, params, deadline))  # fmt: skip
            if one is not None:
                exact = primitive_median(one[1].median_resid, params.tau_mm, told)
            if one is not None and (_exact_area(ctx, parts, exact)
                                    < PRIMITIVE_SHARE * float(ctx.area[tris].sum())):  # fmt: skip
                parts = [(whole, BSPLINE, one[0])]
                n_freeform_groups += 1
            elif params.freeform_fit:
                parts = _cover(ctx, table, parts, params, deadline)
        for part in parts:
            faces = planar_faces(ctx, table, part[0], params) if part[1] == FREEFORM else None
            for reg, kind, fit in faces or [part]:
                labels[reg] = nxt
                types[nxt] = kind
                fits[nxt] = fit
                nxt += 1
    # exact primitives of most of such a group's area are its faces (a surface 0.015 mm off had
    # swallowed two exact cylinders and a plane for the small tori between them). To look for them
    # takes the work of many groups: when each has its surface, half of what is left
    until = 0.5 * (workclock.now() + deadline)
    for tris, ff in loose:
        if workclock.now() >= until:
            break
        parts = _primitives(ctx, tris, params, rng, until, ff, told, 1.0 - PRIMITIVE_SHARE)
        n_freeform_groups -= parts is not None
        for reg, kind, fit in parts or ():
            labels[reg] = nxt
            types[nxt], fits[nxt] = kind, fit
            nxt += 1
    labels, types, fits = compact(labels, types, fits)  # (scraps may have been exact faces)
    info = {"n_groups": int(n_groups), "n_groups_split": n_split, "n_exact_faces": len(known),
            "n_groups_freeform": n_freeform_groups, "timed_out": timed_out}  # fmt: skip
    return Groups(ctx, labels, types, fits, info, deadline - workclock.now(),
                  time.perf_counter() - t0)  # fmt: skip


def join_groups(groups: Groups, table: EdgeTable, params: SegParams, sharp: np.ndarray):
    """The segmentation from the regions of its groups (left as they are): ``(labels per
    triangle, {label: type}, info)``."""
    t0 = time.perf_counter()
    deadline = workclock.now() + groups.work_left
    ctx, labels = groups.ctx, groups.labels.copy()
    types, fits = dict(groups.types), dict(groups.fits)
    ginfo = None
    if params.global_select:  # report 36: splits, coordinated union refits, least description
        # length; before the merge and reassignment passes, which then clean up its pieces
        from .selection import select_network

        until = workclock.now() + params.select_work
        labels, types, fits, ginfo = select_network(ctx, table, labels, types, fits, params,
                                                    sharp, until)  # fmt: skip
    n_merged = n_moved = 0
    tried: dict = {}
    for rnd in range(2 if params.merge_across_groups else 0):
        # merge, then give the boundary triangles to the surfaces they lie on (``partition``):
        # tilted fits that kept two halves of one face apart are then exact, and merge
        for _ in range(MERGE_PASSES):
            if workclock.now() >= deadline:
                break
            labels, types, fits, k = merge_across(ctx, table, labels, types, fits, params,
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
    labels, types, fits, n_joined = join_swept(ctx, table, labels, types, fits, params, deadline)
    n_absorbed = 0
    if params.freeform_fit and workclock.now() < deadline:  # pieces across groups
        labels, types, fits, n_absorbed = absorb_regions(ctx, table, labels, types, fits, params,
                                                         deadline, _freeform)  # fmt: skip
    info = {
        **groups.info,
        "global_select": ginfo,
        "n_merged_across_groups": n_merged,
        "n_triangles_reassigned": n_moved,
        "n_regions_absorbed": n_absorbed,
        "n_swept_faces_joined": n_joined,
        "n_regions": len(types),
        "seconds": groups.seconds + time.perf_counter() - t0,
        "fits": fits,
    }
    if errors := vars(ctx).get("fit_errors"):  # groups that a fit failed on (``groupspline``)
        info["fit_errors"] = errors
    return labels, types, info
