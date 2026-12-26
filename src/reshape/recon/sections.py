"""Closed freeform regions by sections (R5): a tube (a blade between hub and tip, a duct, a
cooling passage) as one B-spline surface closed in u, built from planar sections across its span.
``recon.tube`` maps the whole region onto a square, and the map folds where a thin trailing edge
meets a cut that is not straight; here the parameters follow from the sections themselves:

1. **Sections** (``slicing``): planes across the span axis cut the region, its openings bridged, in
   closed polylines, each from its anchor on (``anchors``: a trailing edge), oriented so that
   ``Su x Sv`` (u along it, v along the axis) agrees with the facets. The anchor is a **corner** or
   not; corners on most sections: c0, then periodic; else periodic only.
2. **Parameters**: u by arc length from the anchor (u = 0 = 1 on the anchor line, the seam), and
   the corners that the sections share at one u; v by the station.
3. **Loft** (``loft``): the sections on common u knots (equidistributing their curvature; not
   across a c0 seam), one tensor-product least squares of the section points (the poles past
   the end stations extrapolated by the smoothing term); u spans grow until the sections are
   within the target, and a station is added between two where vertices are off the loft by
   more than the tolerance and the facets' sag (on a c0 crease also where the anchor halfway
   is off the seam): the twist and curvature along the span set the stations.
4. **Refit** (``_refit``): the section points lie on the facets, up to their sag inside the
   surface; the vertices lie on it. Least squares of the vertices (at their closest points on
   the loft) and the section points (as facet points) on stations, refined until the
   vertices are within the target; on a c0 surface the anchors hold the seam. Pleats of the
   surface are ironed out (``pleats``). A fit that folds between its data (``_folds``) is no fit.

A region of many vertices is fitted to some of them (``thinned``: ``MOST_DATA``, evenly over it)
and to those of the others that are then beyond the target; judged is always the whole region. (The
walls of a cooled turbine blade have up to 236 000 vertices, most of them round the feet of pins.)

Every threshold derives from the fit tolerance or the data. The caller accepts the result
through the same vertex and facet tests as any other fit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from . import workclock
from .anchors import arc, at
from .bsurface import C0, DEGREE, PERIODIC
from .freeform import FACET_WEIGHT, MARGIN, MAX_POLES, MIN_POINTS, FreeformResult, _solve
from .pleats import ironed, sampled
from .slicing import Section, cut_sections, tube_body
from .tube import BINS, TRUST, _full, _layout, _n_poles

SECTION_SPACING = 8.0  # first stations: a section's mean length / this apart along the span
MAX_ROUNDS = 8  # loft rounds (u spans and stations)
SMOOTH = 1e-4  # second-difference penalty of the fits (as ``tube.fit_tube``)
MOST_DATA = 20_000  # vertices that a fit starts from
GUESSED = 1e-2  # weight of a bridge's points: they hold the surface only where nothing else does
CLOSEST = 4.0  # times the target of a fit: two stations are no closer (between closer ones the
# facets' noise is steeper than the wall, and the surface folds)
SAME_MM = 1e-6  # two distances of one vertex, from two searches, differ by less


def thinned(P: np.ndarray, tri: np.ndarray, most: int = MOST_DATA) -> np.ndarray:
    """The numbers of the vertices that stand for all of them: all when they are at most ``most``,
    else one in each cell of a cubic grid as wide as ``most`` even parts of the surface, the one
    with the largest triangles about it (a rim of many small ones has little to say)."""
    if len(P) <= most:
        return np.arange(len(P))
    t = P[tri]
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    own = np.bincount(tri.ravel(), np.repeat(a, 3), len(P))
    cell = np.floor((P - P.min(axis=0)) / np.sqrt(0.5 * a.sum() / most)).astype(np.int64)
    size = cell.max(axis=0) + 1
    key = (cell[:, 0] * size[1] + cell[:, 1]) * size[2] + cell[:, 2]
    order = np.lexsort((-own, key))
    return np.sort(order[np.r_[True, np.diff(key[order]) != 0]])


# -- loft -------------------------------------------------------------------------------------


def _profile(secs: list[Section], frame: np.ndarray, closure: str) -> np.ndarray:
    """Knot density along u (``BINS`` bins): per unit parameter, a section's length times its
    curvature to the power 3/4 (as ``tube.density``), the 90th percentile over the sections.
    On a c0 surface the turning is not measured across the seam (the seam holds the corner;
    knots crowded at it would leave a sliver of a span there)."""
    g = (np.arange(BINS) + 0.5) / BINS
    rows = []
    for sc in secs:
        Q = sc.xyz @ frame.T
        s, L = arc(Q)
        ue, se = np.r_[sc.u, 1.0], np.r_[s, L]
        x = [np.interp(np.mod(u, 1.0), ue, se) + L * np.floor(u)
             for u in (g - 1.0 / BINS, g, g + 1.0 / BINS)]  # fmt: skip
        w = 0.5 * (x[2] - x[0])  # mm of the section per bin
        p0, p1, p2 = (at(Q, s, L, np.clip(r, 0.0, L) if closure == C0 else r) for r in x)
        a, b = p1 - p0, p2 - p1
        th = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
        kappa = th / np.maximum(w, 1e-300)
        rows.append(BINS * w * (kappa + 1.0 / L) ** 0.75)
    return np.percentile(np.asarray(rows), 90.0, axis=0)


def _data(secs: list[Section], closure: str, vmap):
    """The section points, their (u, v) parameters, how far each may lie inside the surface (one
    of a bridge anywhere) and their weights; on a c0 surface the anchor counts on both sides of the
    seam (u = 0 and u = 1)."""
    X, uv, sag = [], [], []
    for sc in secs:
        v = vmap(sc.h)
        X.append(sc.xyz)
        uv.append(np.c_[sc.u, np.full(len(sc.u), v)])
        sag.append(np.where(sc.real, sc.sag, np.inf))
        if closure == C0:
            X.append(sc.xyz[:1])
            uv.append([[1.0, v]])
            sag.append(sag[-1][:1])
    sag = np.concatenate(sag)
    return np.concatenate(X), np.concatenate(uv), sag, np.where(np.isfinite(sag), 1.0, GUESSED)


def loft(secs: list[Section], closure: str, su: int, vmap, ext: np.ndarray, prof: np.ndarray):
    """The tensor-product least squares surface through the section points (``su`` spans in u
    equidistributing ``prof``; v knots at the inner stations), and the distances of those on the
    wall."""
    X, uv, sag, w = _data(secs, closure, vmap)
    ku = _full(_layout(prof, su), closure)
    vs = np.array([vmap(sc.h) for sc in secs])
    kv = _full(vs[1:-1], "")
    surf = _solve(uv, X, ku, kv, ext, SMOOTH, None, closure, None if w.min() == 1.0 else w)
    if surf is None:
        return None, None
    surf = replace(surf, method="sections", cache={})
    on = np.isfinite(sag)
    return surf, np.abs(surf.newton(X[on], uv[on])[1])


# -- fit --------------------------------------------------------------------------------------


def fit_sections(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray,
                 holes: list[np.ndarray], tol: float, *,
                 accept: Callable[[FreeformResult], bool] | None = None,
                 folded: Callable[[FreeformResult, np.ndarray], None] | None = None,
                 target_share: float = 0.5, max_poles: int = MAX_POLES,
                 deadline: float | None = None, along: tuple[bool, ...] = (False, True),
                 ) -> FreeformResult | None:  # fmt: skip
    """The surface closed in u of a tube region by its sections (see the module notes): c0
    along a crease (a corner at the anchor of most sections), then periodic; else periodic
    only (a seam where the sections show no crease is a kink of the surface the data lack).
    The first fit ``accept`` takes (default: its vertices within ``tol``); ``None`` when the
    sections cannot be cut or anchored or no fit is taken. ``folded`` is told of a fit that folds
    and where: no surface, but it shows which vertices it could not follow, or only with a fold.
    Where an end is not flat and no fit is taken, the sections are cut across the axis that the
    wall runs along (``slicing``; ``along``: the axes that are tried, one after the other)."""
    for ruled in along:
        tb = tube_body(P, tri, end_a, end_b, holes, ruled) if len(P) >= MIN_POINTS else None
        res = None if tb is None else _fitted(tb, P, tri, tol, accept, folded, target_share * tol,
                                              max_poles, deadline)  # fmt: skip
        if res is not None:
            return res
    return None


def _fitted(tb, P, tri, tol, accept, folded, target, max_poles, deadline):
    """``fit_sections`` with the stations of the body ``tb``."""
    probe = cut_sections(tb, np.linspace(tb.lo, tb.hi, 3), tol)
    if probe is None:
        return None
    workclock.spend(workclock.FREEFORM_UNITS)
    outward = probe[1]
    h0, h1 = float((P @ tb.axis).min()), float((P @ tb.axis).max())
    span, perim = h1 - h0, float(np.mean([sc.length for sc in probe[0]]))
    count = max(4, int(np.ceil((tb.hi - tb.lo) / (perim / SECTION_SPACING)))) + 1
    hs = np.linspace(tb.lo, tb.hi, count)
    got = cut_sections(tb, hs, target, outward, spare=(hs > hs[0]) & (hs < hs[-1]))
    if got is None or 2 * len(got[0]) < count:
        return None
    secs = got[0]
    order = [C0, PERIODIC] if 2 * sum(sc.corner for sc in secs) > len(secs) else [PERIODIC]
    ext = np.array([perim, span * (1.0 + 2.0 * MARGIN)])
    some = thinned(P, tri)

    def vmap(h):
        return ((h - h0) / span + MARGIN) / (1.0 + 2.0 * MARGIN)

    for closure in order:
        if deadline is not None and workclock.now() > deadline:
            break
        got = _loft_refined(tb, secs, outward, closure, vmap, ext, P[some], tol, target,
                            max_poles, deadline)  # fmt: skip
        if got is None:
            continue
        secs, surf, su, prof = got
        res = _refit(tb, outward, P, tri, some, secs, surf, su, prof, vmap, ext, target, closure,
                     max_poles, deadline)  # fmt: skip
        if res is None:
            continue
        res = _without_pleats(res, P, tri, target, vmap(h0), vmap(h1))
        if len(at := _folds(res.surface, vmap(h0), vmap(h1))):
            if folded is not None:
                folded(res, at)
        elif accept(res) if accept is not None else res.max_resid <= tol:
            return res
    return None


def _with_more(tb, secs: list[Section], split: np.ndarray, target: float, outward: bool):
    """The sections with one more halfway in each interval ``split`` that is wide enough
    (``CLOSEST``), where the plane there cuts one loop; ``None`` when there is no more to be had."""
    hs = np.array([sc.h for sc in secs])
    split = split[np.diff(hs)[split] >= 2.0 * CLOSEST * target]
    more = 0.5 * (hs[split] + hs[split + 1])
    order = np.argsort(np.r_[hs, more])
    got = cut_sections(tb, np.r_[hs, more][order], target, outward, spare=order >= len(hs))
    return None if got is None or len(got[0]) == len(secs) else got[0]


def _refit(tb, outward, P, tri, some, secs, loft_surf, su, prof, vmap, ext, target, closure,
           max_poles, deadline):  # fmt: skip
    """The surface on stations: least squares of the region's vertices (at their closest
    points on the loft, corrected within ``TRUST``) and the section points (their own
    parameters, as facet points: ``FACET_WEIGHT``; they hold the surface between the vertices
    of long facets, where a fit of the vertices alone waves), v knots at the inner stations.
    Until the vertices are within ``target``, the u spans grow (from the loft's) while section
    points are off by more than that and their section's sag, and a station is added between
    two where a vertex between them is off. On a c0 surface the anchors count as vertices (on
    both sheets, within ``target`` too): a crease has few vertices, they hold the seam on it.
    The data are the vertices ``some``, from the next round on also those found off."""
    uv = np.zeros((len(P), 2))
    uv[some] = loft_surf.closest(P[some])[0]
    hv = P @ tb.axis
    best: FreeformResult | None = None
    stale = 0
    for _ in range(MAX_ROUNDS):
        if deadline is not None and workclock.now() > deadline:
            break
        vs = np.array([vmap(sc.h) for sc in secs])
        if _n_poles(_layout(prof, su), vs[1:-1], closure) > max_poles:
            break
        workclock.spend(workclock.FREEFORM_UNITS)
        X, n = P[some], len(some)
        Xs, uvs, sag, w = _data(secs, closure, vmap)
        wts = np.r_[np.ones(n), w * FACET_WEIGHT**2]
        seam = np.isfinite(sag) & (closure == C0)
        anchors = np.flatnonzero(((uvs[:, 0] == 0.0) | (uvs[:, 0] == 1.0)) & seam)
        wts[n + anchors] = 1.0
        ku, kv = _full(_layout(prof, su), closure), _full(vs[1:-1], "")
        foot, surf = uv[some], None
        for _k in range(3):  # a fit and two parameter corrections (as ``tube.fit_tube``)
            surf = _solve(np.r_[foot, uvs], np.r_[X, Xs], ku, kv, ext, SMOOTH, None, closure, wts)
            if surf is None:
                return best
            foot = surf.newton(X, foot, trust=TRUST)[0]
        surf = replace(surf, method="sections", cache={})
        near, ad = surf.closest(P, accept=target)
        ad = np.abs(ad)
        near[some] = foot
        sd = np.abs(surf.newton(Xs, uvs)[1])
        res = FreeformResult(surf, float(max(ad.max(), sd[anchors].max(initial=0.0))),
                             float(np.sqrt(np.mean(ad * ad))), (su, len(vs) - 1), None,
                             near[tri].mean(axis=1), float(np.median(ad)))  # fmt: skip
        stale = 0 if best is None or res.max_resid < 0.9 * best.max_resid else stale + 1
        if best is None or res.max_resid < best.max_resid:
            best = res
        if res.max_resid <= target or stale > 1:
            break
        off = float((sd - sag).max())
        if more := off > target:
            su = int(np.ceil(su * float(np.clip((off / target) ** 0.25, 1.25, 2.5))))
        hs = np.array([sc.h for sc in secs])
        worst = np.zeros(len(hs) - 1)
        np.maximum.at(worst, np.clip(np.searchsorted(hs, hv) - 1, 0, len(hs) - 2), ad)
        split = np.flatnonzero(worst > target)
        if len(split) and (got := _with_more(tb, secs, split, target, outward)) is not None:
            secs, more = got, True
        if n < len(P):
            new = np.setdiff1d(np.flatnonzero(ad > target), some)
            new = new[np.argsort(-ad[new])][:MOST_DATA]
            uv[new] = near[new]
            some = np.r_[some, new]
        if not more and len(some) == n:
            break
    return best


def _without_pleats(res: FreeformResult, P: np.ndarray, tri: np.ndarray, target: float,
                    v0: float, v1: float) -> FreeformResult:  # fmt: skip
    """``res`` with the pleats of its surface ironed out, unless a vertex would then be farther
    from it than before and than ``target``."""
    surf = ironed(res.surface, v0, v1)
    if surf is None:
        return res
    was = np.abs(res.surface.distance(P, accept=target))
    near, d = surf.closest(P, accept=target)
    d = np.abs(d)
    if (d > np.maximum(was, target) + SAME_MM).any():
        return res
    return replace(res, surface=surf, max_resid=max(res.max_resid, float(d.max())),
                   rms=float(np.sqrt(np.mean(d * d))), tri_uv=near[tri].mean(axis=1),
                   median_resid=float(np.median(d)))  # fmt: skip


def _folds(surf, v0: float, v1: float) -> np.ndarray:
    """The points where the surface folds over the region (v in ``[v0, v1]``): the u or v tangent
    turns back from one sample (``pleats.sampled``) to the next. A fit that holds its vertices and
    facets may still loop between them, and the face built on it then leaves the mesh."""
    _, _, S, Su, Sv = sampled(surf, v0, v1)
    back = np.zeros(S.shape[:2], bool)
    back[1:] = (Su[1:] * Su[:-1]).sum(axis=2) <= 0.0
    back[:, 1:] |= (Sv[:, 1:] * Sv[:, :-1]).sum(axis=2) <= 0.0
    return S[back]


def _loft_refined(tb, secs, outward, closure, vmap, ext, P, tol, target, max_poles, deadline):
    """The loft of ``secs`` refined: u spans until the section points are within ``target``,
    stations halved where vertices between two lie farther from it than ``tol`` plus the sag
    of the two sections' facets (their points lie on the facets: no station brings the loft
    closer), and on a c0 surface along a crease (corners on most sections) where the anchor of
    the station halfway lies farther than ``target`` from the seam (the anchor line, the
    crease, is the seam's only data). ``(the sections used, the loft, its u spans, the u knot
    density)`` or ``None``."""
    prof = _profile(secs, tb.frame, closure)
    su = 4 * (DEGREE + 1)
    best = None
    hv = P @ tb.axis
    for _ in range(MAX_ROUNDS):
        if deadline is not None and workclock.now() > deadline:
            break
        vs = np.array([vmap(sc.h) for sc in secs])
        if _n_poles(_layout(prof, su), vs[1:-1], closure) > max_poles:
            break
        surf, dsec = loft(secs, closure, su, vmap, ext, prof)
        if surf is None:
            break
        workclock.spend(workclock.FREEFORM_UNITS)
        best = (secs, surf, su, prof)
        grow_u = float(dsec.max()) > target
        dv = np.abs(surf.distance(P, accept=tol))  # only whether a vertex is within tol
        hs = np.array([sc.h for sc in secs])
        slot = np.clip(np.searchsorted(hs, hv) - 1, 0, len(hs) - 2)
        worst = np.zeros(len(hs) - 1)
        np.maximum.at(worst, slot, dv)
        sag = np.array([sc.sag for sc in secs])
        split = np.flatnonzero(worst > tol + np.maximum(sag[1:], sag[:-1]))
        if closure == C0 and 2 * sum(sc.corner for sc in secs) > len(secs):
            half = cut_sections(tb, 0.5 * (hs[1:] + hs[:-1]), target, outward)
            if half is not None:
                A = np.array([sc.xyz[0] for sc in half[0]])
                seam = surf.evaluate(np.zeros(len(A)), vmap(np.array([sc.h for sc in half[0]])))
                off = np.linalg.norm(seam - A, axis=1) > target
                split = np.union1d(split, np.flatnonzero(off))
        if not grow_u and not len(split):
            break
        if grow_u:
            su = int(np.ceil(su * float(np.clip((dsec.max() / target) ** 0.25, 1.25, 2.5))))
        if len(split) and (got := _with_more(tb, secs, split, target, outward)) is not None:
            secs = got
            prof = _profile(secs, tb.frame, closure)
        elif not grow_u:
            break
    return best


__all__ = ["fit_sections", "loft", "thinned"]
