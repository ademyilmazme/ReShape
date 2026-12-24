"""Global selection of the surface network (report 36, priorities 2 and 3).

The sequential segmentation (``segment``) commits region by region; a surface it split into
tiles, or a leftover beside the face it belongs to, stays split. This stage takes its regions
as **atoms** and selects the network of connected patches with the smallest description
length that explains the mesh within the fit tolerance:

- **candidates**: every atom as it is, and connected unions of atoms refitted as one surface
  by the production fitters (the simplest analytic type, else a B-spline of the whole union),
  accepted exactly as a region's fit is (vertices within ``tau``, facets consistent). A union
  never crosses a boundary that the data supports (``evidence``: a crease, a tangent
  transition, a classifier-confirmed crease) or a wrapped B-spline's split. Unions grow by
  coordinated merges, the merge that shortens the description most first, refitting each;
- **description length** (bits; report 36, section 2): a surface's parameters at the
  resolution ``tau`` over the part (``log2(1 + D / tau)`` each; a B-spline counts its
  effective degrees of freedom), one face per patch, a boundary per atom pair the network
  keeps (one parameter, unless the data shows smooth continuation across it and its surfaces
  do not determine it: then a free curve, coded along its length at the mesh spacing), and an
  unexplained (faceted) region as the mesh itself; residuals within the tolerance cost
  nothing (every accepted fit is within it). An identified analytic face (within
  ``fits.EXACT_FRACTION`` of the tolerance) joins a union only as an identified analytic
  fit, unless the data shows every boundary crossed to be smooth continuation;
- **selection**: a set partition of the atoms over all candidates (``scipy.optimize.milp``),
  so the result is never worse than the greedy merges nor than the input segmentation, which
  is always feasible.

Nothing is accepted that the production acceptance would refuse; the validation of the solid
is unchanged.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import fits as F
from . import workclock
from .evidence import chain_evidence
from .repair import dissolve

BSPLINE, FREEFORM = "bspline", "freeform"
PARAMS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}
MIN_BSPLINE_PARAMS = 16.0  # a B-spline is stored as at least a bicubic patch (16 poles)
MAX_MERGES = 400  # coordinated merges per mesh (a deterministic bound besides the work clock)
PROTECT = ("supported_g0", "supported_g1")
SPLIT_SEEDS = 12  # seeds per round when an unexplained region is split
UNEXPLAINED_FIXED = 100.0  # an unexplained region's fixed cost (parameters): a partial solid


@dataclass(frozen=True, slots=True)
class Patch:
    atoms: frozenset
    tris: np.ndarray
    kind: str  # analytic kind, BSPLINE, or FREEFORM (no surface: faceted)
    fit: Any  # F.Fit or None
    bits: float = 0.0
    detail: dict = field(default_factory=dict)


def identified(kind: str, fit, tau: float, n_points: int | None = None) -> bool:
    """An analytic fit this far inside the tolerance is taken as the surface
    (``fits.EXACT_FRACTION``): on a CAD or FE mesh its vertices lie on it. ``n_points``: the
    region's vertices; no more than the surface has parameters is no evidence (three points
    are always on a plane, four on a sphere)."""
    return (fit is not None and kind in PARAMS and fit.max_resid <= F.EXACT_FRACTION * tau
            and (n_points is None or n_points > PARAMS[kind]))  # fmt: skip


def _n_points(ctx, tris: np.ndarray) -> int:
    return len(np.unique(ctx.T[tris]))


class _Coder:
    """Description lengths of the mesh's patches (bits)."""

    def __init__(self, ctx, tau: float):
        self.ctx, self.tau = ctx, tau
        V, T = ctx.V, ctx.T
        lo, hi = V.min(axis=0), V.max(axis=0)
        self.beta = math.log2(1.0 + float(np.linalg.norm(hi - lo)) / tau)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        self.h = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)))
        self.unit = self.h * self.h  # correlation area: one sample per mesh cell

    def surface(self, kind: str, fit) -> float:
        if kind in PARAMS:
            return PARAMS[kind] * self.beta
        surf = fit.params["surface"]
        dof = surf.edf if surf.edf > 0 else float(np.prod(surf.poles.shape[:2]))
        # the CAD object is described, not a statistical fit: a heavily smoothed B-spline has
        # about one effective parameter per coordinate, yet it is stored as at least a bicubic
        # patch of 16 poles; a few analytic faces stay cheaper, many tiles do not
        return max(3.0 * dof, MIN_BSPLINE_PARAMS) * self.beta

    def unexplained(self, tris: np.ndarray) -> float:
        """The mesh itself, one vertex per cell, and a fixed cost: any unexplained region,
        however small, makes Mode 1's solid partial (mixed) instead of a complete CAD model."""
        a = float(self.ctx.area[tris].sum())
        return UNEXPLAINED_FIXED * self.beta + 3.0 * self.beta * a / self.unit

    def patch(self, kind: str, fit, tris: np.ndarray) -> tuple[float, dict]:
        """Residuals within the tolerance cost nothing (report 36, 1.2 item 6: every accepted
        fit is within it; they are not structure)."""
        if fit is None or kind == FREEFORM:
            b = self.unexplained(tris)
            return self.beta + b, {"unexplained": b}
        g = self.surface(kind, fit)
        if kind in PARAMS and _n_points(self.ctx, tris) <= PARAMS[kind]:
            # its vertices do not say which surface it is on (a triangle's plane): an unknown
            # patch, not three parameters
            g = MIN_BSPLINE_PARAMS * self.beta
        return self.beta + g, {"surface": g}

    def chain(self, verdict: str, length: float, determined: bool) -> float:
        """A boundary is a free curve, coded along its length, only where the data shows
        smooth continuation across it (``not_supported``) and its two surfaces do not
        determine it; a supported or unresolved boundary, or one between two identified
        analytic surfaces (their intersection or contact), costs one parameter. Uncertainty
        is no evidence of an artificial boundary."""
        if verdict != "not_supported" or determined:
            return self.beta
        return self.beta + (length / self.h) * math.log2(1.0 + self.h / self.tau)


def _fit_union(ctx, table, tris: np.ndarray, sharp: np.ndarray, params, deadline):
    """The production fit of a union: simplest analytic, else a whole-union B-spline (not a
    wrapped one); accepted like a region's fit. ``(kind, Fit)`` or ``None``."""
    from .groupspline import freeform_fit
    from .segment import straightened

    _, P, FN, TC, VN = ctx.region_data(tris)
    W = ctx.weights(tris)
    tau = params.tau_mm

    def accepted(f) -> bool:
        return f.max_resid <= tau and ctx.shows(f.kind, tris) and (
            not params.facet_check or bool(ctx.facet_ok(f.kind, f.params, tris, tau).all())
        )  # fmt: skip

    f, ok = F.choose(tuple(params.type_order), lambda k: F.fit_type(k, P, FN, TC, VN, W),
                     accepted, tau, ctx.facets_exact(tris, tau))  # fmt: skip
    if ok and f is not None:
        f = straightened(ctx, tris, f, accepted, params.tau_mm)
        return f.kind, f
    if not params.freeform_fit or workclock.now() > deadline:
        return None
    ing = np.zeros(ctx.m, bool)
    ing[tris] = True
    ce = np.flatnonzero(sharp & ing[table.tri[:, 0]] & ing[table.tri[:, 1]])
    if len(ce):  # one smooth surface through every vertex and along every facet: no crease
        ff = freeform_fit(ctx, table, tris, ce[:0], params)
        if (ff is not None and ff[1].split_u is None
                and ff[0].max_resid <= F.EXACT_FRACTION * tau
                and ctx.holds_locally(ff[0], tris, tau)):  # fmt: skip
            return BSPLINE, ff[0]
    ff = freeform_fit(ctx, table, tris, ce, params)
    if ff is None or ff[1].split_u is not None or not ctx.holds_locally(ff[0], tris, tau):
        return None
    return BSPLINE, ff[0]


def _refine_atoms(ctx, pairs, labels: np.ndarray, types: dict, fits: dict, params, deadline,
                  coder):  # fmt: skip
    """Split move (report 36, priorities 2 and 6): a B-spline region, or an analytic one that is
    not identified, whose seeded analytic split (the production ``_split_group``) is exact
    piece by piece becomes those pieces as atoms; the region itself stays a candidate, a union
    of them with its own fit. The sequential segmentation discards such a split by fixed rules
    (a leftover, ``split_max_regions``); here the description length decides. Leftovers of such
    a split go to the exact surfaces beside them (``_exact_split``: a plane that swallowed the
    slivers of four other faces as a cone 0.04 mm off is that plane again), else the region
    stays as it was. Returns the refined ``(labels, types, fits)``, the alternatives
    ``[(pieces, tris, kind, fit)]`` and the number of splits with dissolved leftovers."""
    from .segment import _split_group

    rng = np.random.default_rng(0)
    exact = F.EXACT_FRACTION * params.tau_mm
    new_labels = labels.copy()
    new_types, new_fits = dict(types), dict(fits)
    alternatives = []
    nxt = max(types) + 1 if types else 0
    n_exact = 0
    for r in sorted(types):
        f = fits.get(r)
        unexplained = f is None
        if not unexplained and ("split" in f.params or identified(types[r], f, params.tau_mm)
                                or (types[r] not in PARAMS and types[r] != BSPLINE)):  # fmt: skip
            continue
        if workclock.now() > deadline:
            break
        tris = np.flatnonzero(labels == r)
        # an unexplained region: any accepted analytic piece explains mesh the solid would
        # otherwise keep as facets, seeded more densely than the sequential pass (ABC 302: four
        # seeds found nothing in a 1 207-triangle region, twelve found its plane, spheres and
        # torus); a fitted one: only pieces exact enough to be the part's own
        sp = dataclasses.replace(params, n_seeds=SPLIT_SEEDS) if unexplained else params
        parts = _split_group(ctx, tris, sp, rng, deadline,
                             exact_median=None if unexplained else exact)  # fmt: skip
        if not unexplained and (not parts or len(parts) < 2 or parts[0][2] is None):
            core = _exact_core(ctx, tris, params)  # every seed patch held a sliver's triangle
            parts = core and [core, (np.setdiff1d(tris, core[0]), FREEFORM, None)]
        if not parts or len(parts) < 2 or all(fit is None for _r, _k, fit in parts):
            continue
        if not unexplained and any(fit is None for _r, _k, fit in parts):
            # a fitted surface is never traded for facets (prim_sph_torus coarse)
            got = _exact_split(ctx, pairs, new_labels, new_fits, r, parts, nxt, params, coder)
            if got is not None:
                new_labels, added = got
                del new_types[r], new_fits[r]
                for a, fit in added.items():
                    new_types[a], new_fits[a] = fit.kind, fit
                nxt += len(added) + 1
                n_exact += 1
            continue
        ids = []
        for reg, kind, fit in parts:
            new_labels[reg] = nxt
            new_types[nxt] = kind if fit is not None else FREEFORM
            new_fits[nxt] = fit
            ids.append(nxt)
            nxt += 1
        del new_types[r], new_fits[r]
        if not unexplained:
            alternatives.append((frozenset(ids), tris, types[r], f))
    # a later split may have given a piece the slivers beside it: the region as it was then no
    # longer covers its pieces, and is no candidate
    alternatives = [a for a in alternatives
                    if np.array_equal(a[1], np.flatnonzero(np.isin(new_labels, list(a[0]))))]
    return new_labels, new_types, new_fits, alternatives, n_exact


CORE_SHARE = 0.5  # of a region's area, on one exact surface
CORE_ROUNDS = 6


def _exact_core(ctx, tris: np.ndarray, params):
    """The surface that at least ``CORE_SHARE`` of a region's area lies on exactly, although the
    region's own fit is inexact: the planes of its largest triangles, and the trimmed refits of
    its closest triangles (least trimmed squares, each round on the better part of the last).
    ``(triangles, kind, fit)`` or ``None``."""
    from .segment import _simplest

    exact = F.EXACT_FRACTION * params.tau_mm
    area = ctx.area[tris]
    total = float(area.sum())

    def on(kind, g):
        d = np.abs(F.residuals(kind, g, ctx.V[ctx.T[tris]].reshape(-1, 3))).reshape(-1, 3)
        return d.max(axis=1)

    def result(keep):
        f, ok = _simplest(ctx, tris[keep], params)
        if not ok or f.max_resid > exact:
            return None
        keep = on(f.kind, f.params) <= exact
        return (tris[keep], f.kind, f) if area[keep].sum() >= CORE_SHARE * total else None

    for k in np.argsort(-area)[:3]:
        n = ctx.fn[tris[k]]
        keep = on("plane", {"n": n, "d": float(n @ ctx.cen[tris[k]])}) <= exact
        if area[keep].sum() >= CORE_SHARE * total and (out := result(keep)) is not None:
            return out
    f, ok = _simplest(ctx, tris, params)
    for _ in range(CORE_ROUNDS if ok else 0):
        order = np.argsort(on(f.kind, f.params), kind="stable")
        n = int(np.searchsorted(np.cumsum(area[order]), 0.6 * total)) + 1
        keep = np.zeros(len(tris), bool)
        keep[order[:n]] = True
        f, ok = _simplest(ctx, tris[keep], params)
        if not ok:
            return None
        if f.max_resid <= exact:
            return result(keep)
    return None


def _exact_split(ctx, pairs, labels, fits, r: int, parts, nxt: int, params, coder):
    """Region ``r`` as its exact pieces, its leftovers dissolved into them and the identified
    surfaces around it (``repair.dissolve``): ``(labels, {new region: fit})`` when that holds
    all of it at no greater description length, else ``None``."""
    tau = params.tau_mm
    good = [(reg, fit) for reg, _k, fit in parts if fit is not None]
    if (not all(identified(fit.kind, fit, tau, _n_points(ctx, reg)) for reg, fit in good)
            or sum(coder.patch(f.kind, f, reg)[0] for reg, f in good)
            > coder.patch(fits[r].kind, fits[r], np.flatnonzero(labels == r))[0]):  # fmt: skip
        return None
    out = labels.copy()
    added = {}
    for reg, fit in good:
        out[reg] = nxt + len(added)
        added[nxt + len(added)] = fit
    rest = nxt + len(added)
    out[out == r] = rest
    surfaces = {a: (f.kind, f.params) for a, f in {**fits, **added}.items()
                if a != r and f is not None and identified(
                    f.kind, f, tau, _n_points(ctx, np.flatnonzero(out == a)))}  # fmt: skip
    out = dissolve(ctx.V, ctx.T, pairs, out, surfaces, rest, tau, ctx.facet_cap)
    return None if out is None else (out, added)


def _dissolve_slivers(ctx, pairs, labels, types: dict, fits: dict, tau: float):
    """Regions that are no surface of their own (not identified) and that the identified
    surfaces beside them hold go to those, the smallest first: a patch and its boundaries less
    to describe, nothing farther than the tolerance. ``types``, ``fits`` in place."""
    ident = {a: (f.kind, f.params) for a, f in fits.items()
             if f is not None and identified(types[a], f, tau, _n_points(
                 ctx, np.flatnonzero(labels == a)))}  # fmt: skip
    size = np.bincount(labels, weights=ctx.area, minlength=max(types) + 1)
    n = 0
    for r in sorted((a for a in types if a not in ident), key=lambda a: size[a]):
        if fits[r] is not None and "split" in fits[r].params:
            continue
        out = dissolve(ctx.V, ctx.T, pairs, labels, ident, r, tau, ctx.facet_cap)
        if out is None:
            continue
        for a in np.unique(out[labels == r]).tolist():  # its surface as it was, farther off
            P = ctx.V[np.unique(ctx.T[out == a])]
            d = np.abs(F.residuals(*ident[a], P))
            fits[a] = dataclasses.replace(fits[a], max_resid=float(d.max()),
                                          rms=float(np.sqrt(np.mean(d * d))))  # fmt: skip
        labels = out
        del types[r], fits[r]
        n += 1
    keep = sorted(types)
    new_of = {a: k for k, a in enumerate(keep)}
    for k, a in enumerate(keep):  # numbered without gaps, the twins of a wrap with them
        types[k], fits[k] = types.pop(a), _renumbered(fits.pop(a), new_of)
    return np.searchsorted(np.asarray(keep), labels), n


def _renumbered(f, new_of: dict[int, int]):
    """A fit with its wrapped B-spline's twin region renumbered."""
    if f is None or "split" not in f.params:
        return f
    split = f.params["split"]
    return dataclasses.replace(f, params={**f.params, "split": {
        **split, "twin": new_of[split["twin"]]}})  # fmt: skip


def select_network(ctx, table, labels: np.ndarray, types: dict, fits: dict, params,
                   sharp: np.ndarray, deadline: float):  # fmt: skip
    """The selected network: ``(labels, types, fits, info)`` in ``segment``'s conventions."""
    t0 = time.perf_counter()
    tau = params.tau_mm
    before = labels
    coder = _Coder(ctx, tau)
    labels, types, fits, alternatives, n_exact = _refine_atoms(
        ctx, table.tri, labels, types, fits, params, deadline, coder)  # fmt: skip
    ev = chain_evidence(ctx.V, ctx.T, labels, table.tri, table.edges, sharp=sharp,
                        alpha=table.alpha, resolution_mm=0.1 * tau)  # fmt: skip
    pair_cost: dict[tuple[int, int], float] = {}
    protected: set[tuple[int, int]] = set()
    verdicts: dict[str, int] = {}
    count = {a: _n_points(ctx, np.flatnonzero(labels == a)) for a in types}
    ident = {a for a in types if identified(types[a], fits.get(a), tau, count[a])}
    # regions with more vertices than their surface has parameters: a surface of their own
    vouched = {a for a, n in count.items()
               if n > PARAMS.get(types[a], MIN_BSPLINE_PARAMS)}  # fmt: skip
    smooth_only: dict[tuple[int, int], bool] = {}
    for e in ev:
        det = e.pair[0] in ident and e.pair[1] in ident
        pair_cost[e.pair] = pair_cost.get(e.pair, 0.0) + coder.chain(e.verdict, e.length_mm, det)
        verdicts[e.verdict] = verdicts.get(e.verdict, 0) + 1
        smooth_only[e.pair] = smooth_only.get(e.pair, True) and e.verdict == "not_supported"
        # a crease seen only in the angle of the facets (no profile of it: too few samples)
        # beside a piece that is no surface of its own is no evidence against one surface (the
        # exact faces beside such a piece stay protected: ``_keeps_identified``)
        weak = e.n_stations == 0 and not (e.pair[0] in vouched and e.pair[1] in vouched)
        if e.verdict in PROTECT and not weak:
            protected.add(e.pair)
    ident, n_unpredictive = _predictive(ctx, labels, types, fits, ident, tau)
    n_blends = _blends(ctx, labels, types, fits, ident, pair_cost, params)
    split = {r for r, f in fits.items() if f is not None and "split" in getattr(f, "params", {})}
    atoms = sorted(types)
    tris_of = {a: np.flatnonzero(labels == a) for a in atoms}
    patches: list[Patch] = []
    by_atoms: dict[frozenset, int] = {}

    def add(atom_set: frozenset, tris: np.ndarray, kind: str, fit) -> int:
        bits, det = coder.patch(kind, fit, tris)
        internal = sum(c for (a, b), c in pair_cost.items() if a in atom_set and b in atom_set)
        patches.append(Patch(atom_set, tris, kind, fit, bits - internal,
                             {**det, "internal_boundaries": internal}))  # fmt: skip
        by_atoms[atom_set] = len(patches) - 1
        return len(patches) - 1

    for a in atoms:
        f = fits.get(a)
        kind = types[a] if f is not None else FREEFORM
        add(frozenset([a]), tris_of[a], kind, f)
    for pieces, tris, kind, f in alternatives:  # a split region as it was: one candidate
        add(pieces, tris, kind, f)
    # coordinated merges: clusters of atoms, the merge that shortens the description most first
    cluster = {a: frozenset([a]) for a in atoms}
    nbr: dict[int, set[int]] = {a: set() for a in atoms}
    for (a, b) in pair_cost:
        nbr[a].add(b)
        nbr[b].add(a)

    def mergeable(A: frozenset, B: frozenset) -> bool:
        if A & split or B & split:
            return False
        return not _crossed(A, B, nbr) & protected

    tried: dict[frozenset, int | None] = {}
    n_fits = n_merges = 0
    # the whole of each connected cluster of regions that are no identified surface, as one
    # patch: a smooth face in a surface and its slivers fits as a whole, while any few of the
    # slivers only bend it (a bracket's curved cap in seven pieces)
    for U in _clusters([a for a in atoms if a not in ident and a not in split], nbr, protected):
        if workclock.now() > deadline:
            break
        tris = np.concatenate([tris_of[a] for a in sorted(U)])
        res = _fit_union(ctx, table, tris, sharp, params, deadline)
        n_fits += 1
        tried[U] = None if res is None else add(U, tris, *res)
    while n_merges < MAX_MERGES and workclock.now() <= deadline:
        best = None
        for A in set(cluster.values()):
            for x in A:
                for y in nbr[x]:
                    B = cluster[y]
                    if B == A:
                        continue
                    U = A | B
                    if not mergeable(A, B):
                        continue
                    if U not in tried:
                        if workclock.now() > deadline:
                            break
                        tris = np.concatenate([tris_of[a] for a in sorted(U)])
                        res = _fit_union(ctx, table, tris, sharp, params, deadline)
                        n_fits += 1
                        if res is not None and not _keeps_identified(U, res, ident, A, B,
                                                                     smooth_only, nbr, tau):
                            res = None
                        tried[U] = None if res is None else add(U, tris, *res)
                    k = tried[U]
                    if k is None:
                        continue
                    gain = patches[by_atoms[A]].bits + patches[by_atoms[B]].bits - patches[k].bits
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, A, B, U)
        if best is None:
            break
        _, A, B, U = best
        for a in U:
            cluster[a] = U
        n_merges += 1
    sel = _partition(patches, atoms)
    new_labels = np.full_like(labels, -1)
    new_types: dict[int, str] = {}
    new_fits: dict[int, Any] = {}
    new_of = {a: k for k, pi in enumerate(sel) for a in patches[pi].atoms}
    for k, pi in enumerate(sel):
        p = patches[pi]
        new_labels[p.tris] = k
        new_types[k] = p.kind
        new_fits[k] = _renumbered(p.fit, new_of)
    if (new_labels < 0).any():
        raise RuntimeError("the selected network does not cover the mesh")
    new_labels, n_slivers = _dissolve_slivers(ctx, table.tri, new_labels, new_types, new_fits, tau)
    m = int(new_labels.max()) + 1 if len(new_labels) else 0
    pairs = len(np.unique(before.astype(np.int64) * m + new_labels))
    changed = n_blends > 0 or not pairs == len(np.unique(before)) == m
    info = {"changed": changed, "evidence": verdicts, "n_split_regions": len(alternatives),
            "n_unpredictive": n_unpredictive, "n_blends": n_blends,
            "n_exact_splits": n_exact, "n_slivers_dissolved": n_slivers,
            "n_atoms": len(atoms), "n_candidates": len(patches),
            "n_union_fits": n_fits, "n_greedy_merges": n_merges, "n_regions": len(new_types),
            "bits_before": float(sum(patches[by_atoms[frozenset([a])]].bits for a in atoms)),
            "bits_after": float(sum(patches[i].bits for i in sel)),
            "seconds": time.perf_counter() - t0}  # fmt: skip
    return new_labels, new_types, new_fits, info


def _predictive(ctx, labels, types, fits, ident: set, tau: float) -> tuple[set, int]:
    """Identified faces whose fit also predicts its held-out slabs within the tolerance
    (``identify.held_out_error``; a region too small to test keeps its identification)."""
    from .identify import held_out_error

    keep, dropped = set(), 0
    for a in sorted(ident):
        tris = np.flatnonzero(labels == a)
        _, P, FN, TC, VN = ctx.region_data(tris)
        err = held_out_error(types[a], fits[a], P, FN, TC, VN)
        if err is not None and err > tau:
            dropped += 1
            continue
        keep.add(a)
    return keep, dropped


def _blends(ctx, labels, types, fits, ident: set, pair_cost: dict, params) -> int:
    """Conditional identification (``identify.rolling_ball``): a region without an identified
    fit between identified planes or cylinders becomes their rolling-ball blend when it is
    accepted like any fit; one parameter (its radius), cheaper than a free surface. ``types``
    and ``fits`` are updated in place; the number of blends."""
    from .identify import rolling_ball

    tau = params.tau_mm
    nbrs: dict[int, list[int]] = {}
    for a, b in pair_cost:
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    n = 0
    for a in sorted(types):
        if a in ident:
            continue
        held = [(types[b], fits[b].params) for b in sorted(nbrs.get(a, []))
                if b in ident and types[b] in ("plane", "cylinder")]  # fmt: skip
        if len(held) < 2:
            continue
        tris = np.flatnonzero(labels == a)
        _, P, _FN, _TC, _VN = ctx.region_data(tris)
        cur = fits.get(a)
        # never farther from the mesh than an analytic fit it replaces (beyond the exact band)
        limit = tau if cur is None or types[a] not in PARAMS else max(
            cur.max_resid, F.EXACT_FRACTION * tau)  # fmt: skip
        for f in rolling_ball(P, held):
            if f.max_resid > limit:
                break
            if not params.facet_check or bool(ctx.facet_ok(f.kind, f.params, tris, tau).all()):
                types[a], fits[a] = f.kind, f
                n += 1
                break
    return n


def _clusters(members: list[int], nbr: dict, protected: set) -> list[frozenset]:
    """Connected clusters of two or more atoms of ``members`` across unprotected boundaries."""
    left, out = set(members), []
    while left:
        stack, U = [left.pop()], set()
        while stack:
            x = stack.pop()
            U.add(x)
            for y in nbr[x] & left:
                if (min(x, y), max(x, y)) not in protected:
                    left.discard(y)
                    stack.append(y)
        if len(U) > 1:
            out.append(frozenset(U))
    return sorted(out, key=min)


def _crossed(A, B, nbr) -> set[tuple[int, int]]:
    """The boundaries between two clusters of atoms."""
    return {(min(x, y), max(x, y)) for x in A for y in nbr[x] if y in B}


def _keeps_identified(U, res, ident, A, B, smooth_only, nbr, tau) -> bool:
    """An identified analytic face is evidence of a genuine face: a union holding one must be
    an identified analytic fit itself (a leftover absorbed into its exact cylinder, two pieces
    of one plane), unless every boundary it crosses is shown smooth by the data."""
    if not (U & ident):
        return True
    kind, fit = res
    if identified(kind, fit, tau):
        return True
    crossed = _crossed(A, B, nbr)
    return bool(crossed) and all(smooth_only.get(p, False) for p in crossed)


def _partition(patches: list[Patch], atoms: list[int]) -> list[int]:
    """The candidates covering every atom once with the fewest bits (a set partition, exact
    MILP; the singletons alone are always feasible)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    col = {a: i for i, a in enumerate(atoms)}
    rows, cols = [], []
    for j, p in enumerate(patches):
        for a in p.atoms:
            rows.append(col[a])
            cols.append(j)
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(atoms), len(patches)))
    c = np.array([p.bits for p in patches])
    res = milp(c, constraints=LinearConstraint(A, 1, 1), integrality=np.ones(len(patches)),
               bounds=Bounds(0, 1))  # fmt: skip
    if res.x is None:
        return [j for j, p in enumerate(patches) if len(p.atoms) == 1]
    return [j for j in range(len(patches)) if res.x[j] > 0.5]


__all__ = ["Patch", "select_network"]
