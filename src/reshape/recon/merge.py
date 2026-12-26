"""Regions of a segmentation that lie on one surface become one region.

Adjacent regions of one type are joined by a fit of their union (``merge_regions``: pieces of one
smooth group), and all regions of the mesh, across the edges that separated their groups, by the
rules of ``merge_across``. A few triangles beside several regions that hold them within the
tolerance go to the one they are closest to: a needle at the border of a freeform face that is
tangent to a plane is cut off its face by the turn of its normal (64 degrees at 0.014 mm width), and
the plane, 0.029 mm from its tip, made a spike of it 0.4 mm long in an outline that was exact
everywhere else (a box with edge radii 3, 3 and 2 mm). What is not on an exact face, however many
triangles, does not go to it where another neighbour holds it as well as its own ones: 21 slivers of
a wall 0.0012 mm off the plane that meets it at 3 degrees made a notch of 0.02 mm in their common
edge, and NX called both faces self-intersecting (report 44)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import fits as F
from . import workclock
from .meshctx import MeshCtx
from .meshgraph import EdgeTable, members
from .misfit import PARAMETERS
from .partition import GAIN

FREEFORM = "freeform"  # no surface fit: the region stays faceted
BSPLINE = "bspline"  # freeform region fitted as a B-spline surface
TOLD = 3  # spare vertices that tell an exact face from facets that happen to lie on a surface
MERGE_CAP = 60.0 * np.pi / 180.0  # across a sharper crease only the larger region's own type
MERGE_PASSES = 40  # at most: a face takes the exact pieces of itself in ring by ring
SOME = 8  # vertices of a region that are measured first: one off the surface is enough


def merge_regions(ctx, regions, params, deadline):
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


class _Off:
    """How far analytic regions are from the freeform surface beside them; all that are beside one
    are measured at once: a wall has hundreds, and a search costs as much for one."""

    def __init__(self, ctx: MeshCtx, types: dict, fits: dict, pairs: np.ndarray, tris_of: dict,
                 tau: float) -> None:  # fmt: skip
        self.ctx, self.tau = ctx, tau
        self.fits = {r: fits[r].params["surface"] for r, k in types.items() if k == BSPLINE}
        self.near: dict[int, list[np.ndarray]] = {}
        for a, b in pairs.tolist():
            for r, q in ((a, b), (b, a)):
                if (r in self.fits and types[q] in F.TYPE_ORDER
                        and len(tris_of[q]) <= len(tris_of[r])):  # fmt: skip
                    self.near.setdefault(r, []).append(tris_of[q])
        self.seen: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # vertices, their distances

    def far(self, r: int, v: np.ndarray) -> np.ndarray:
        return np.abs(self.fits[r].distance(self.ctx.V[v], accept=self.tau))

    def _measured(self, r: int, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All vertices of the regions beside ``r`` that a few of theirs do not show to be off."""
        own = [np.unique(self.ctx.T[t]) for t in self.near.get(r, [tris])]
        few = [v[:: max(len(v) // SOME, 1)] for v in own]
        d = np.split(self.far(r, np.concatenate(few)), np.cumsum([len(v) for v in few])[:-1])
        v = np.concatenate([a if (x <= self.tau).all() else b
                            for a, b, x in zip(own, few, d, strict=True)])  # fmt: skip
        v = np.unique(v)
        return v, self.far(r, v)

    def __call__(self, r: int, tris: np.ndarray) -> float:
        """Largest distance of the vertices of ``tris`` from the surface of region ``r``, or one
        that is above the tolerance."""
        if r not in self.seen:
            self.seen[r] = self._measured(r, tris)
        v, d = self.seen[r]
        own = np.unique(self.ctx.T[tris])
        at = np.minimum(np.searchsorted(v, own), len(v) - 1)
        known = v[at] == own
        most = float(d[at[known]].max(initial=0.0))
        if most <= self.tau and not known.all():
            most = max(most, float(self.far(r, own[~known]).max()))
        return most


def merge_across(ctx: MeshCtx, table: EdgeTable, labels, types, fits, params: Any,
                  deadline: float, tried: dict):  # fmt: skip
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
    tris_of = members(labels)
    cur = dict(fits)
    off = _Off(ctx, types, fits, pairs, tris_of, params.tau_mm)
    n = 0
    order = np.argsort(size[pairs].sum(axis=1), kind="stable")

    def nearest(r: int, q: int) -> bool:
        """Is no other neighbour of the few triangles of ``r`` much closer to them than ``q``? A
        needle at the border of a freeform face, cut off it by the turn of its normal, is also
        within tau of the plane that face is tangent to. For what is not on the exact face ``q`` a
        neighbour is close enough that holds it as well as its own triangles."""
        tris = tris_of[r]
        P = ctx.V[np.unique(ctx.T[tris])]

        def far(k: int) -> float:
            return float(np.abs(F.residuals(types[k], cur[k].params, P)).max())

        if np.isfinite(ctx.exact_mm[tris]).all():
            return True
        band = float(ctx.exact_mm[tris_of[q]].max())
        off = np.isfinite(band) and far(q) > band
        if not off and len(P) >= PARAMETERS[types[r]] + TOLD:
            return True
        limit = GAIN * far(q)
        beside = {root(int(k)) for k in pairs[(pairs == r).any(axis=1)].ravel()} - {r, q}
        return not any(cur[k] is not None
                       and far(k) < max(limit, cur[k].max_resid if off else 0.0)
                       and ctx.facet_ok(types[k], cur[k].params, tris, params.tau_mm).all()
                       for k in beside)  # fmt: skip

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
            if types[rj] not in F.TYPE_ORDER or len(tris_of[rj]) > len(tris_of[ri]):
                continue
            # (what the surface does not hold it does not hold in a later pass either; it is kept,
            # so that no other surface gets its address)
            surface = cur[ri].params["surface"]
            key = id(surface), hash(np.sort(tris_of[rj]).tobytes())
            if key in tried:
                continue
            if off(ri, tris_of[rj]) > params.tau_mm or (
                params.facet_check
                and not ctx.facet_ok(BSPLINE, cur[ri].params, tris_of[rj], params.tau_mm).all()
            ):  # fmt: skip
                tried[key] = surface
                continue
            parent[rj] = ri
            tris_of[ri] = np.concatenate([tris_of[ri], tris_of[rj]])
            n += 1
            continue
        if types[ri] not in F.TYPE_ORDER or types[rj] not in F.TYPE_ORDER:
            continue
        creased = c > MERGE_CAP
        if len(tris_of[rj]) > len(tris_of[ri]):
            ri, rj = rj, ri
        if not nearest(rj, ri):
            continue
        # the regions by their triangles (ids change between passes): an unchanged pair that
        # failed in an earlier pass fails again
        key = (int(tris_of[ri].min()), len(tris_of[ri]), int(tris_of[rj].min()), len(tris_of[rj]))
        if key in tried:
            continue
        tried[key] = None
        tris = np.concatenate([tris_of[ri], tris_of[rj]])
        _, P, FN, TC, VN = ctx.region_data(tris)

        def accepted(f, tris=tris) -> bool:
            return f.max_resid <= params.tau_mm and ctx.shows(f.kind, tris) and (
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
                             accepted, params.tau_mm,
                             ctx.facets_exact(tris, params.tau_mm))  # fmt: skip
            if not ok:
                continue
        parent[rj] = ri
        tris_of[ri] = tris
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


__all__ = [
    "BSPLINE",
    "FREEFORM",
    "MERGE_CAP",
    "MERGE_PASSES",
    "TOLD",
    "merge_across",
    "merge_regions",
]
