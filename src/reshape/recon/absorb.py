"""Regions without a surface fit, given one (1.3): small pieces a segmentation leaves.

A region that no surface fits on its own is often too small to fit at all: two triangles of a
narrow strip face (a slot's lip) cut off by the tessellation's facet angles, a few triangles
between fillets. Each such region, smallest first:

1. with the unfitted regions next to it (a strip in many pieces): one fit of their union, the
   simplest analytic type (``fits.choose``) or else a B-spline, accepted like any fit;
2. else into a neighbour (the one sharing the longest boundary first) whose surface holds it:
   an analytic neighbour refitted on the union with its own type, a B-spline one as it is
   (vertices within the tolerance, facets consistent).

Nothing is accepted that a fit test rejects; a region nothing holds stays without a fit.

``reunite`` (report 38), for the second network only: the exact faces are cut out of a smooth
group before it is fitted, and what they leave, a band with a hole for each of them, can be out of
reach of one surface that holds the whole group (Fusion 116576: 0.037 mm as a whole, 0.117 mm
with 42 holes; the parameters of the holed band are distorted round every hole).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from . import workclock
from .meshctx import COPLANAR_RAD
from .meshgraph import EdgeTable

FREEFORM, BSPLINE = "freeform", "bspline"
MAX_COMPONENT = 64  # unfitted regions fitted together at most
FACE_EDGE_DEG = 30.0  # planes meeting at less may be the quads of a coarse curved strip


def _adjacency(table: EdgeTable, labels: np.ndarray) -> dict[int, Counter]:
    """Per region: its neighbouring regions and the number of edges shared (-1: outside)."""
    a, b = labels[table.tri[:, 0]], labels[table.tri[:, 1]]
    d = (a != b) & (a >= 0) & (b >= 0)
    out: dict[int, Counter] = {}
    for x, y in zip(a[d].tolist(), b[d].tolist(), strict=True):
        out.setdefault(x, Counter())[y] += 1
        out.setdefault(y, Counter())[x] += 1
    return out


def _accept(ctx, f, tris: np.ndarray, tau: float, facet: bool) -> bool:
    return (
        f is not None
        and f.max_resid <= tau
        and (not facet or ctx.facet_ok(f.kind, f.params, tris, tau).all())
    )


def _fit_union(ctx, table, tris: np.ndarray, params: Any, freeform_fit):
    """The simplest analytic surface of ``tris`` accepted like any fit, else a B-spline."""
    _, P, FN, TC, VN = ctx.region_data(tris)
    W = ctx.weights(tris)
    f, ok = F.choose(F.TYPE_ORDER, lambda k: F.fit_type(k, P, FN, TC, VN, W),
                     lambda g: _accept(ctx, g, tris, params.tau_mm, params.facet_check),
                     params.tau_mm, ctx.facets_exact(tris, params.tau_mm))  # fmt: skip
    if ok:
        return f
    if params.freeform_fit and freeform_fit is not None:
        ff = freeform_fit(ctx, table, tris, np.zeros(0, int), params)
        if ff is not None and ff[1].split_u is None:
            return ff[0]
    return None


def absorb_free(ctx, table: EdgeTable, labels: np.ndarray, kinds: dict, fits: dict,
                params: Any, deadline: float, freeform_fit=None):  # fmt: skip
    """Give the unfitted regions of ``labels`` (``kinds[r] == "freeform"``; label -1: not
    part of this segmentation) a surface (module notes). Returns the labels (merged regions
    take one label; the others are kept), kinds, fits and the number of regions absorbed."""
    labels = labels.copy()
    kinds, fits = dict(kinds), dict(fits)
    tau, facet = params.tau_mm, params.facet_check
    n = 0
    members = {r: np.flatnonzero(labels == r) for r in kinds}
    free = sorted((r for r, k in kinds.items() if k == FREEFORM), key=lambda r: len(members[r]))
    adj = _adjacency(table, labels)
    for r in free:
        if kinds.get(r) != FREEFORM or workclock.now() > deadline:
            continue
        # 1. with the unfitted regions next to it
        comp, todo = {r}, [r]
        while todo and len(comp) < MAX_COMPONENT:
            for nb in adj.get(todo.pop(), ()):
                if nb not in comp and kinds.get(nb) == FREEFORM:
                    comp.add(nb)
                    todo.append(nb)
        if len(comp) > 1:
            tris = np.concatenate([members[c] for c in comp])
            f = _fit_union(ctx, table, tris, params, freeform_fit)
            if f is not None:
                for c in comp - {r}:
                    labels[members[c]] = r
                    members[r] = np.concatenate([members[r], members.pop(c)])
                    kinds.pop(c)
                    fits.pop(c, None)
                    n += 1
                kinds[r], fits[r] = f.kind, f
                adj = _adjacency(table, labels)
                continue
        # 2. into a neighbour whose surface holds it
        for nb, _k in adj.get(r, Counter()).most_common():
            kind = kinds.get(nb)
            if kind is None or kind == FREEFORM:
                continue
            tris = np.concatenate([members[nb], members[r]])
            if kind == BSPLINE:
                g = fits[nb].params
                P = ctx.V[np.unique(ctx.T[members[r]])]
                ok = np.abs(F.residuals(BSPLINE, g, P)).max() <= tau and (
                    not facet or ctx.facet_ok(BSPLINE, g, members[r], tau).all()
                )
                f = fits[nb]
            else:
                _, P, FN, TC, VN = ctx.region_data(tris)
                f = F.fit_type(kind, P, FN, TC, VN, ctx.weights(tris))
                ok = _accept(ctx, f, tris, tau, facet)
            if ok:
                labels[members[r]] = nb
                members[nb] = tris
                members.pop(r)
                kinds.pop(r)
                fits.pop(r, None)
                fits[nb] = f
                n += 1
                adj = _adjacency(table, labels)
                break
    return labels, kinds, fits, n


def planar_faces(ctx, table, tris: np.ndarray, params):
    """A region without a surface, as the planar faces it is made of: its coplanar pieces, each
    with more vertices than a plane needs and exactly on its plane, every two that touch
    meeting at ``FACE_EDGE_DEG`` or more. ``None`` unless that is all of it. (ABC 1496, 2062,
    2316: chamfer faces of two triangles at 45 to 60 degrees, below the classifier's crease
    angle and too few triangles for a seed.)"""
    inside = np.zeros(ctx.m, bool)
    inside[tris] = True
    e = np.flatnonzero(inside[table.tri[:, 0]] & inside[table.tri[:, 1]])
    flat = table.alpha[e] <= COPLANAR_RAD
    if (table.alpha[e][~flat] < np.radians(FACE_EDGE_DEG)).any():
        return None
    at = np.full(ctx.m, -1)
    at[tris] = np.arange(len(tris))
    i, j = at[table.tri[e[flat]]].T
    g = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(tris), len(tris)))
    n, comp = connected_components(g, directed=False)
    out = []
    for k in range(n):
        reg = tris[comp == k]
        _, P, FN, TC, VN = ctx.region_data(reg)
        f = F.fit_type("plane", P, FN, TC, VN, ctx.weights(reg)) if len(P) > 3 else None
        if f is None or f.max_resid > F.EXACT_FRACTION * params.tau_mm:
            return None
        out.append((reg, "plane", f))
    return out


def leftover_splines(ctx, table, parts, params, deadline, freeform_fit):
    """Leftovers of an analytic split without a fit: one B-spline each, if any fits."""
    done = []
    for reg, kind, fit in parts:
        if kind == FREEFORM and workclock.now() < deadline:
            f2 = freeform_fit(ctx, table, reg, np.zeros(0, int), params)
            if f2 is not None and f2[1].split_u is None:
                kind, fit = BSPLINE, f2[0]
        done.append((reg, kind, fit))
    return done


def absorb_parts(ctx, table, parts, params, deadline, freeform_fit):
    """``absorb_free`` on the regions ``parts`` of one group (``(triangles, kind, fit)``)."""
    if not any(k == FREEFORM for _r, k, _f in parts):
        return parts
    lab = np.full(ctx.m, -1, np.int64)
    kinds, fits = {}, {}
    for k, (reg, kind, fit) in enumerate(parts):
        lab[reg], kinds[k], fits[k] = k, kind, fit
    lab, kinds, fits, _n = absorb_free(ctx, table, lab, kinds, fits, params, deadline,
                                       freeform_fit)  # fmt: skip
    return [(np.flatnonzero(lab == k), kinds[k], fits[k]) for k in sorted(kinds)]


def absorb_regions(ctx, table, labels, types, fits, params, deadline, freeform_fit):
    """``absorb_free`` on a whole segmentation; labels renumbered ``0 .. n-1`` (the twin of
    a split freeform region follows its number). Returns labels, types, fits, number absorbed."""
    if not any(k == FREEFORM for k in types.values()):
        return labels, types, fits, 0
    lab, kinds, fts, n = absorb_free(ctx, table, labels, types, fits, params, deadline,
                                     freeform_fit)  # fmt: skip
    if not n:
        return labels, types, fits, 0
    keep = sorted(kinds)
    new_id = {r: i for i, r in enumerate(keep)}
    remap = np.full(max(types) + 1, -1, np.int64)
    for r, i in new_id.items():
        remap[r] = i
    out_types, out_fits = {}, {}
    for r in keep:
        f = fts.get(r)
        if f is not None and f.kind == BSPLINE and "split" in f.params:
            g = dict(f.params)
            g["split"] = {**g["split"], "twin": int(remap[g["split"]["twin"]])}
            f = F.Fit(f.kind, g, f.max_resid, f.rms)
        out_types[new_id[r]], out_fits[new_id[r]] = kinds[r], f
    return remap[lab], out_types, out_fits, n


def reunite(ctx, table, labels, types, fits, params, sharp, smooth, freeform_fit, deadline,
            untried=False):  # fmt: skip
    """Each smooth group (the triangles joined by the edges ``smooth``) that holds a region
    without a surface beside fitted ones, with all of the regions that touch it, as one B-spline
    where that holds them all (accepted like any group's); the unfitted regions beside it join it
    where it holds them. ``untried``: the work budget ended before every group had been fitted,
    so a group of one region is tried too. Returns the labels (numbered without gaps), types,
    fits and the number of groups reunited."""
    if not params.freeform_fit or FREEFORM not in types.values():
        return labels, types, fits, 0
    a, b = table.tri[smooth].T
    g = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(ctx.m, ctx.m))
    group = connected_components(g, directed=False)[1]
    free = np.isin(labels, [r for r, k in types.items() if k == FREEFORM])
    labels, types, fits, n = labels.copy(), dict(types), dict(fits), 0
    for q in np.unique(group[free]).tolist():
        if workclock.now() > deadline:
            break
        regions = np.unique(labels[group == q]).tolist()
        if len(regions) < 2 - untried or any(r not in types for r in regions):
            continue  # one region: already fitted as it is, in vain; or in a group reunited
        inside = np.isin(labels, regions)
        crease = np.flatnonzero(sharp & inside[table.tri].all(axis=1))
        ff = freeform_fit(ctx, table, np.flatnonzero(inside), crease, params)
        if ff is None or ff[1].split_u is not None:
            continue
        for r in regions:
            del types[r], fits[r]
        new = int(labels.max()) + 1
        labels[inside], types[new], fits[new] = new, BSPLINE, ff[0]
        n += 1
    if not n:
        return labels, types, fits, 0
    keep = sorted(types)
    new_id = {r: i for i, r in enumerate(keep)}
    out = {}
    for r in keep:
        f = fits[r]
        if f is not None and "split" in f.params:
            part = f.params["split"]
            f = F.Fit(f.kind, {**f.params, "split": {**part, "twin": new_id[part["twin"]]}},
                      f.max_resid, f.rms)  # fmt: skip
        out[new_id[r]] = f
    labels, types = np.searchsorted(keep, labels), {new_id[r]: types[r] for r in keep}
    # a few triangles cut off beside it by a facet's angle: to the surface where it holds them
    labels, types, out, _k = absorb_regions(ctx, table, labels, types, out, params, deadline,
                                            None)  # fmt: skip
    return labels, types, out, n


__all__ = [
    "absorb_free",
    "absorb_parts",
    "absorb_regions",
    "leftover_splines",
    "planar_faces",
    "reunite",
]
