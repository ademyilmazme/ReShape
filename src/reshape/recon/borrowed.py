"""What an exact face holds of its neighbours (report 39; ``exactsplit``).

**Facets.** Where fillets of unequal radii meet, the corner patch leaves each of them so slowly
that a facet or two of it are within the band as well. They fill the band (3.5e-5 mm where the
fillet's own vertices are 2e-8 mm off), and the fillet and the planes beside it were given up.
Without the few facets farthest off, a face's residual falls to nothing (``own_facets``); that of
a cylinder on an extruded wave falls with the arc that is left.

**Rows.** A torus passes through any three circles about one axis: through the rims of a flat ring
and the next circle of the fillet beside it (ABC 1913), or through the two rims of a short
cylinder and the first circle of the fillet it runs into (Fusion 116576, on both tori beside each
of its four cylinders). A row that is on the neighbour's face as well is the neighbour's
(``shared_rows``), and what is left has to be a face by itself.

**Facets between faces.** The first row of a fillet beside a cylinder can be so narrow that one of
its triangles is in the plane of a strip of the cylinder: a planar facet that neither has whole,
which looked like a plane of the part and cut the cylinder in two (Fusion 116576). Each of its
triangles is on one of the curved faces beside it (``between``); of a planar face's some reach
from one of its neighbours to another.

**Ears.** The line along which a fillet touches a plane goes on beyond the fillet's end, as the
edge of the corner patch there. A triangle of that patch with its corners on the line and on the
fillet's last arc is exactly on both surfaces. With it the fillet ends in a spike instead of an
arc: on a box with edge radii 3, 2 and 1.5 mm those of the two smaller radii had one at each end,
and the box built with them was up to 0.10 mm off. A triangle beyond a smooth border goes where
the border is shorter without it (``ears``). At a true corner that is where it is: the side across
the corner is the longer one.

**Slivers.** The normal of a triangle some thousandths of a millimetre wide is off by the rounding
of its corners. So it is no part of the planar facet beside it, and what lies behind it is none
either; but its corners are on that plane like all others. Such triangles go to the plane
(``whole_planes``). Of the 500 planes of a cooled turbine blade 9800 triangles, 49 mm^2, had been
left; they hung on the walls beside them, or were faces of their own, down to 0.003 mm^2.
"""

from __future__ import annotations

import math

import numpy as np

from . import fits as F

EAR_SMOOTH = math.radians(30.0)  # facets of one smooth surface turn by less, also on a coarse mesh
OWN = 0.8  # of its facets, at least, are a face's own,
FALL = 0.1  # ... and leave this share of the residual, at most, without the others
TRIMS = 4  # fits without the facets farthest from the last one (least trimmed squares)


def _distances(ctx, reg: np.ndarray, fit: F.Fit) -> np.ndarray:
    """Per triangle of ``reg``: its farthest corner from the surface."""
    d = np.abs(F.residuals(fit.kind, fit.params, ctx.V[ctx.T[reg]].reshape(-1, 3)))
    return d.reshape(-1, 3).max(axis=1)


def own_facets(ctx, facet: np.ndarray, reg: np.ndarray, fit: F.Fit, options: dict):
    """A region that fills the band without the facets that make it do so, and its fit:
    ``None`` unless these are few and all of the residual is theirs (module notes). ``facet``:
    the planar facet of each triangle of the mesh; ``options``: of ``fits.fit_type``."""
    ids, of = np.unique(facet[reg], return_inverse=True)
    few, low = int((1.0 - OWN) * len(ids)), FALL * fit.max_resid
    f, kept = fit, np.ones(len(ids), bool)
    for _ in range(TRIMS if few else 0):
        off = np.zeros(len(ids))
        np.maximum.at(off, of, _distances(ctx, reg, f))
        if f.max_resid <= low:  # (some of the few may be its own)
            return reg[(off <= low)[of]], f
        last, kept = kept, np.ones(len(ids), bool)
        kept[np.argsort(off, kind="stable")[-few:]] = False
        t = reg[kept[of]]
        _, P, FN, TC, VN = ctx.region_data(t)
        f = F.fit_type(fit.kind, P, FN, TC, VN, ctx.weights(t), **options)
        if f is None or (kept == last).all():
            break
    return None


def shared_rows(ctx, faces: list, k: int, tau: float) -> np.ndarray:
    """Per triangle of face ``k`` of ``faces`` (``(triangles, kind, fit)``): the neighbouring
    face whose surface it is on as well (-1: none)."""
    reg = faces[k][0]
    beside = ctx.neighbors(reg)
    to = np.full(len(reg), -1)
    for q, (other, _kind, fit) in enumerate(faces):
        if q != k and np.isin(beside, other).any():
            to[(to < 0) & (_distances(ctx, reg, fit) <= tau)] = q
    return to


def between(ctx, facet: np.ndarray, faces: list, free: np.ndarray, tau: float) -> np.ndarray:
    """Per triangle of the mesh: the curved face of ``faces`` it belongs to, for those of the
    ``free`` planar facets that have every triangle on one beside them (-1: all others). A
    plane of the part (``ctx.flat``) that one of them has whole stays: a round disc is on the
    torus of the fillet about it."""
    to, off = np.full(ctx.m, -1), np.full(ctx.m, np.inf)
    size = np.bincount(facet[free], minlength=int(facet.max(initial=-1)) + 1)
    whole = np.zeros(len(size), bool)
    for q, (reg, kind, fit) in enumerate(faces):
        beside = ctx.neighbors(reg)
        beside = beside[free[beside]]
        if kind == "plane" or not len(beside):
            continue
        t = np.flatnonzero(free & np.isin(facet, facet[beside]))
        d = _distances(ctx, t, fit)
        on = np.bincount(facet[t[d <= tau]], minlength=len(size))
        whole |= (on == size) & (on > 0)
        t, d = t[(d <= tau) & (d < off[t])], d[(d <= tau) & (d < off[t])]
        to[t], off[t] = q, d
    open_ = np.zeros(len(size), bool)
    open_[facet[free & (to < 0)]] = True
    to[~free] = -1
    to[free & (open_[facet] | (ctx.flat & whole[facet]))] = -1
    return to


def ears(ctx, table, faces: list, owner: np.ndarray, tau: float) -> np.ndarray:
    """``owner`` (per triangle its face, -1: on none, less: not searched) without the ears of the
    curved faces (module notes). An ear has one side in its face. It goes to what is beyond a
    smooth side of it that is longer than that one: triangles on no face, or a face whose
    surface it is on."""
    owner = owner.copy()
    m = len(owner)
    e = np.concatenate([table.tri, table.tri[:, ::-1]])
    order = np.argsort(e[:, 0], kind="stable")
    other = e[order, 1]
    side = np.tile(table.length, 2)[order]
    smooth = np.tile(table.alpha < EAR_SMOOTH, 2)[order]
    start = np.searchsorted(e[order, 0], np.arange(m + 1))
    curved = np.array([k != "plane" for _r, k, _f in faces] + [False])

    def goes_to(t: int) -> int:
        r, at = owner[t], slice(start[t], start[t + 1])
        q, ln, ok = owner[other[at]], side[at], smooth[at]
        if (q == r).sum() != 1:
            return r
        for k in np.argsort(-ln):
            if ln[k] <= ln[q == r][0]:
                break
            if ok[k] and (q[k] == -1 or (q[k] >= 0 and curved[q[k]] and _distances(
                    ctx, np.array([t]), faces[q[k]][2])[0] <= tau)):  # fmt: skip
                return int(q[k])
        return r

    todo = np.flatnonzero(curved[np.maximum(owner, -1)])
    while len(todo):
        moved = []
        for t in todo.tolist():
            q = goes_to(t)
            if q != owner[t]:
                owner[t] = q
                moved.append(t)
        beside = np.concatenate([other[start[t] : start[t + 1]] for t in moved] or [[]])
        beside = np.unique(beside).astype(np.int64)
        todo = beside[curved[np.maximum(owner[beside], -1)]]
    return owner


def whole_planes(ctx, faces: list, free: np.ndarray, band: float) -> list:
    """``faces`` with those of the ``free`` triangles (per triangle of the mesh) that lie on the
    plane of one beside them, all corners within ``band``, and what lies on it behind these."""
    of, n, d = np.full(ctx.m, -1), np.zeros((len(faces), 3)), np.zeros(len(faces))
    for q, (reg, kind, fit) in enumerate(faces):
        if kind == "plane":
            of[reg], n[q], d[q] = q, fit.params["n"], fit.params["d"]
    before = of.copy()
    i, j = np.concatenate([ctx.tri_pairs, ctx.tri_pairs[:, ::-1]]).T
    i, j = i[free[j]], j[free[j]]
    while True:
        k = np.flatnonzero((of[i] >= 0) & (of[j] < 0))
        q, t = of[i[k]], j[k]
        off = np.abs((ctx.V[ctx.T[t]] * n[q, None]).sum(axis=2) - d[q, None]).max(axis=1)
        k = np.flatnonzero(off <= band)
        if not len(k):
            break
        k = k[np.argsort(-off[k], kind="stable")]  # (of two planes the nearer one is the last)
        of[t[k]] = q[k]
    new = np.flatnonzero(of != before)
    new = new[np.argsort(of[new], kind="stable")]
    out = list(faces)
    for t in np.split(new, np.flatnonzero(np.diff(of[new])) + 1) if len(new) else ():
        reg, kind, fit = faces[of[t[0]]]
        out[of[t[0]]] = np.sort(np.r_[reg, t]), kind, fit
    return out


__all__ = ["between", "ears", "own_facets", "shared_rows", "whole_planes"]
