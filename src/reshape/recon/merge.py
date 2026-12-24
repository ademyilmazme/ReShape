"""Regions of a segmentation that lie on one surface become one region.

Adjacent regions of one type are joined by a fit of their union (``merge_regions``: pieces of one
smooth group), and all regions of the mesh, across the edges that separated their groups, by the
rules of ``merge_across``. A few triangles beside several regions that hold them within the
tolerance go to the one they are closest to: a needle at the border of a freeform face that is
tangent to a plane is cut off its face by the turn of its normal (64 degrees at 0.014 mm width), and
the plane, 0.029 mm from its tip, made a spike of it 0.4 mm long in an outline that was exact
everywhere else (a box with edge radii 3, 3 and 2 mm)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import fits as F
from . import workclock
from .meshctx import MeshCtx
from .meshgraph import EdgeTable
from .misfit import PARAMETERS
from .partition import GAIN

FREEFORM = "freeform"  # no surface fit: the region stays faceted
BSPLINE = "bspline"  # freeform region fitted as a B-spline surface
TOLD = 3  # spare vertices that tell an exact face from facets that happen to lie on a surface
MERGE_CAP = 60.0 * np.pi / 180.0  # across a sharper crease only the larger region's own type
MERGE_PASSES = 40  # at most: a face takes the exact pieces of itself in ring by ring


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


def merge_across(ctx: MeshCtx, table: EdgeTable, labels, types, fits, params: Any,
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

    def nearest(r: int, q: int) -> bool:
        """Is no other neighbour of the few triangles of ``r`` much closer to them than ``q``? A
        needle at the border of a freeform face, cut off it by the turn of its normal, is also
        within tau of the plane that face is tangent to."""
        tris = members[r]
        P = ctx.V[np.unique(ctx.T[tris])]
        if len(P) >= PARAMETERS[types[r]] + TOLD or np.isfinite(ctx.exact_mm[tris]).all():
            return True

        def far(k: int) -> float:
            return float(np.abs(F.residuals(types[k], cur[k].params, P)).max())

        limit = GAIN * far(q)
        beside = {root(int(k)) for k in pairs[(pairs == r).any(axis=1)].ravel()} - {r, q}
        return not any(cur[k] is not None and far(k) < limit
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
        if not nearest(rj, ri):
            continue
        # the regions by their triangles (ids change between passes): an unchanged pair that
        # failed in an earlier pass fails again
        key = (int(members[ri].min()), len(members[ri]), int(members[rj].min()), len(members[rj]))
        if key in tried:
            continue
        tried.add(key)
        tris = np.concatenate([members[ri], members[rj]])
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


__all__ = [
    "BSPLINE",
    "FREEFORM",
    "MERGE_CAP",
    "MERGE_PASSES",
    "TOLD",
    "merge_across",
    "merge_regions",
]
