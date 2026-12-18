"""Closed freeform regions by sections (R5): a tube (a blade between hub and tip, a duct) as
one B-spline surface closed in u, built from planar sections across its span. ``recon.tube``
maps the whole region onto a square, and the map folds where a thin trailing edge meets a cut
that is not straight; here the parameters follow from the sections themselves:

1. **Span axis** (``span_axis``): the direction in which both end loops are flattest; the
   stations are planes across it, from end to end as far as a plane cuts one loop.
2. **Sections** (``slice_loop``): the exact intersection of a station plane with the region's
   triangles (holes filled with fans for this only): one closed polyline, oriented so that
   ``Su x Sv`` (u along it, v along the axis) agrees with the facets.
3. **Anchor** (``anchor``): the end that turns the most within a sixteenth of the section's
   length (a trailing edge), at the point farthest out along the bisector there (a corner is
   that point for every direction in its normal cone); consecutive sections take the
   candidate nearest the previous anchor. It is a **corner** when, at the spacing of the
   points there, its excess turning (``chord_turning``) exceeds what the facets' sag can
   produce and both sides, extrapolated, reach it within the target (the sides of a round
   meet outside it by about its radius). Corners on most sections: c0, then periodic; else
   periodic only.
4. **Parameters**: u by arc length from the anchor (u = 0 = 1 on the anchor line, the seam);
   v by the station.
5. **Loft** (``loft``): the sections on common u knots (equidistributing their curvature; not
   across a c0 seam), one tensor-product least squares of the section points (the poles past
   the end stations extrapolated by the smoothing term); u spans grow until the sections are
   within the target, and a station is added between two where vertices are off the loft by
   more than the tolerance and the facets' sag (on a c0 crease also where the anchor halfway
   is off the seam): the twist and curvature along the span set the stations.
6. **Refit** (``_refit``): the section points lie on the facets, up to their sag inside the
   surface; the vertices lie on it. Least squares of the vertices (at their closest points on
   the loft) and the section points (as facet points) on stations, refined until the
   vertices are within the target; on a c0 surface the anchors hold the seam. A fit that
   folds between its data (``_regular``) is no fit.

Every threshold derives from the fit tolerance or the data. The caller accepts the result
through the same vertex and facet tests as any other fit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from . import workclock
from .bsurface import C0, DEGREE, PERIODIC
from .freeform import FACET_WEIGHT, MARGIN, MAX_POLES, MIN_POINTS, FreeformResult, _solve
from .meshctx import LOCAL_SAG_DEG
from .tube import BINS, TRUST, _full, _layout, _n_poles

ANCHOR_SHARE = 1.0 / 16.0  # the anchor's scale: this share of the section's length
CANDIDATES = 4  # candidate ends per section (distinct turning maxima)
SECTION_SPACING = 8.0  # first stations: a section's mean length / this apart along the span
MAX_ROUNDS = 8  # loft rounds (u spans and stations)
SMOOTH = 1e-4  # second-difference penalty of the fits (as ``tube.fit_tube``)


@dataclass(frozen=True, slots=True)
class Section:
    h: float  # station along the span axis (mm)
    xyz: np.ndarray  # (k, 3) closed polyline from the anchor on, oriented (see notes)
    u: np.ndarray  # (k,) arc length from the anchor over the section's length, in [0, 1)
    corner: bool  # a corner at the anchor beyond the section's own noise
    length: float  # mm
    sag: float  # the largest sag of the facets it crosses (mm): how far its points may lie in


# -- slicing ----------------------------------------------------------------------------------


def edge_table(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges ``(k, 2)`` of the triangles and, per triangle, its three edge ids (edges
    ``(0, 1)``, ``(1, 2)``, ``(2, 0)``)."""
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    E, inv = np.unique(e, axis=0, return_inverse=True)
    return E, inv.reshape(3, -1).T


def span_axis(P: np.ndarray, end_a: np.ndarray, end_b: np.ndarray) -> np.ndarray | None:
    """Unit span axis from end ``a`` to end ``b``: the direction in which both end loops are
    flattest (least squares over the two loops, each about its own centroid: their common
    normal for planar parallel ends, the mean normal for tilted ones), again without the
    points off by more than thrice the median (a notch of a loop up the side). ``None`` when
    the loops overlap along it (no plane across the span separates them)."""
    A, B = P[end_a], P[end_b]
    keep = [np.ones(len(A), bool), np.ones(len(B), bool)]
    for _ in range(2):  # each loop about the centroid of its kept points
        S = [L - L[k].mean(axis=0) for L, k in zip((A, B), keep, strict=True)]
        axis = np.linalg.svd(np.concatenate([x[k] for x, k in zip(S, keep, strict=True)]),
                             full_matrices=False)[2][2]  # fmt: skip
        r = [np.abs(x @ axis) for x in S]
        lim = 3.0 * float(np.median(np.concatenate(r))) + 1e-12 * float(np.ptp(P))
        keep = [x <= lim for x in r]
    if axis @ (B.mean(axis=0) - A.mean(axis=0)) < 0.0:
        axis = -axis
    if (A @ axis).max() >= (B @ axis).min():
        return None
    return axis


def slice_loop(P: np.ndarray, E: np.ndarray, TE: np.ndarray, axis: np.ndarray, h: float):
    """The section of the triangles by the plane ``x . axis = h`` as one closed polyline:
    ``(points (k, 3), edge ids (k,))``, each point the exact intersection of a mesh edge, in
    the order of the chain (its direction not yet fixed). ``None`` unless the section is one
    closed loop."""
    s = P @ axis - h
    pos = s > 0.0
    cross = pos[E[:, 0]] != pos[E[:, 1]]
    ct = TE[cross[TE].sum(axis=1) == 2]
    if not len(ct):
        return None
    pairs = ct[cross[ct]].reshape(-1, 2)
    ids, counts = np.unique(pairs, return_counts=True)
    if np.any(counts != 2):  # an edge on the region's boundary: the plane leaves the region
        return None
    # the two neighbours of each crossing edge (row k: edge ids[k]) along the section
    nb = pairs[:, ::-1].ravel()[np.argsort(pairs.ravel(), kind="stable")].reshape(-1, 2)
    loop, prev = [int(ids[0])], -1
    for _ in range(len(ids)):
        a, b = nb[np.searchsorted(ids, loop[-1])].tolist()
        nxt = a if a != prev else b
        if nxt == loop[0]:
            break
        prev = loop[-1]
        loop.append(nxt)
    if len(loop) != len(ids):
        return None  # more than one loop
    le = np.asarray(loop, np.int64)
    a, b = E[le, 0], E[le, 1]
    t = s[a] / (s[a] - s[b])
    return P[a] + t[:, None] * (P[b] - P[a]), le


def _edge_data(P: np.ndarray, tri: np.ndarray, E: np.ndarray, TE: np.ndarray):
    """Per edge: the sum of its triangles' area normals, and how far the surface the two
    facets stand for may bulge from them (their dihedral angle times the distance between
    their centroids across the edge, over 8, up to ``LOCAL_SAG_DEG``: ``meshctx``'s
    estimate), the larger of the two facets' worst edges."""
    t = P[tri]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    en = np.zeros((len(E), 3))
    np.add.at(en, TE.T.ravel(), np.tile(fn, (3, 1)))
    order = np.argsort(TE.T.ravel(), kind="stable")  # the edge's triangles, side by side
    flat = TE.T.ravel()[order]
    pair = np.flatnonzero(flat[1:] == flat[:-1])
    inner = flat[pair]
    a, b = order[pair] % len(tri), order[pair + 1] % len(tri)
    un = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    alpha = np.arccos(np.clip((un[a] * un[b]).sum(axis=1), -1.0, 1.0))
    d = t[b].mean(axis=1) - t[a].mean(axis=1)
    u = P[E[inner, 1]] - P[E[inner, 0]]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    sag = np.linalg.norm(d - (d * u).sum(axis=1, keepdims=True) * u, axis=1) * alpha / 8.0
    sag[alpha > np.radians(LOCAL_SAG_DEG)] = 0.0  # a crease, not the chord of a smooth bend
    per_tri = np.zeros(len(tri))
    np.maximum.at(per_tri, a, sag)
    np.maximum.at(per_tri, b, sag)
    noise = np.zeros(len(E))
    noise[inner] = np.maximum(per_tri[a], per_tri[b])
    return en, noise


# -- one section ------------------------------------------------------------------------------


def _arc(Q: np.ndarray) -> tuple[np.ndarray, float]:
    d = np.linalg.norm(np.roll(Q, -1, axis=0) - Q, axis=1)
    return np.r_[0.0, np.cumsum(d)[:-1]], float(d.sum())


def _apart(s: np.ndarray, s0: float, L: float) -> np.ndarray:  # arc distance round a loop
    return np.abs((s - s0 + 0.5 * L) % L - 0.5 * L)


def _at(Q: np.ndarray, s: np.ndarray, L: float, x: np.ndarray) -> np.ndarray:
    """Points of the closed polyline ``Q`` (arc lengths ``s``, length ``L``) at arc lengths
    ``x`` (any real: taken modulo ``L``)."""
    ext = np.r_[s, L]
    Qe = np.concatenate([Q, Q[:1]])
    x = np.mod(x, L)
    return np.stack([np.interp(x, ext, Qe[:, k]) for k in range(Q.shape[1])], 1)


def chord_turning(Q: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray]:
    """Per point of the closed 2D polyline ``Q``: the signed turning of the chords over the
    arc length ``w`` before and after it (``theta``, about ``kappa * w`` on a smooth curve)
    and its excess over the mean turning a window further on each side (about the angle of a
    corner at the point: the curvature's part cancels to first order)."""
    s, L = _arc(Q)

    def theta(c):
        p0, p1, p2 = _at(Q, s, L, c - w), _at(Q, s, L, c), _at(Q, s, L, c + w)
        a, b = p1 - p0, p2 - p1
        return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))

    th = theta(s)
    return th, th - 0.5 * (theta(s - w) + theta(s + w))


def candidates(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The candidate ends of a counter-clockwise section: points of the largest turning at
    the scale ``ANCHOR_SHARE`` of its length, each the largest within that scale of itself
    (at most ``CANDIDATES``, the first the largest); their turning; the scale (mm)."""
    s, L = _arc(Q)
    W = ANCHOR_SHARE * L
    th, _ = chord_turning(Q, W)
    out: list[int] = []
    for i in np.argsort(-th):
        if th[i] <= 0.0 or len(out) == CANDIDATES:
            break
        if all(_apart(s[i], s[j], L) > W for j in out):
            out.append(int(i))
    return np.asarray(out, np.int64), th[out], W


def anchor(Q: np.ndarray, i0: int, W: float, noise: np.ndarray,
           target: float) -> tuple[int, bool]:  # fmt: skip
    """The anchor near the candidate ``i0`` of a counter-clockwise section ``Q``: the point
    within ``W`` of it farthest out along the bisector of the chords of length ``W`` before
    and after it; and whether it is a corner. At the spacing ``w`` of the points about it
    (twice their mean within ``W``):

    * its excess turning exceeds what the facet noise can produce, ``8 d / w`` (``d``: the
      facets' sag there, ``noise`` per point); and
    * each side, extrapolated from its points at ``w``, ``2 w`` and ``3 w`` from the anchor
      (a quadratic), reaches it within ``target`` plus that extrapolation's noise (``7 d``):
      the sides of a round that the points do not resolve meet outside it, by about its
      radius, so a blunt trailing edge is no corner, and a smooth surface holds it better than
      a seam would.
    """
    s, L = _arc(Q)
    p = _at(Q, s, L, np.array([s[i0] - W, s[i0], s[i0] + W]))
    t0 = (p[1] - p[0]) / max(float(np.linalg.norm(p[1] - p[0])), 1e-300)
    t1 = (p[2] - p[1]) / max(float(np.linalg.norm(p[2] - p[1])), 1e-300)
    bis = t0 - t1
    near = np.flatnonzero(_apart(s, s[i0], L) <= W)
    i = int(near[np.argmax(Q[near] @ bis)]) if np.linalg.norm(bis) > 0.0 else i0
    w = 4.0 * W / len(near)
    _, excess = chord_turning(Q, w)
    d = float(noise[_apart(s, s[i], L) <= 3.0 * w].max())
    if excess[i] <= 8.0 * d / w:
        return i, False
    gap = 0.0
    for side in (-1.0, 1.0):  # p(0) = 3 p(w) - 3 p(2w) + p(3w)
        p1, p2, p3 = _at(Q, s, L, s[i] + side * w * np.array([1.0, 2.0, 3.0]))
        gap = max(gap, float(np.linalg.norm(3.0 * p1 - 3.0 * p2 + p3 - Q[i])))
    return i, gap <= target + 7.0 * d


# -- sections of a tube -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Tube:
    P: np.ndarray  # vertices, then one virtual centre per hole
    E: np.ndarray
    TE: np.ndarray
    en: np.ndarray  # per edge: area normal of its triangles
    noise: np.ndarray  # per edge: the facets' sag
    axis: np.ndarray
    frame: np.ndarray  # (2, 3): e1, e2 with e1 x e2 = axis
    lo: float  # stations strictly between lo and hi (mm along the axis)
    hi: float


def _tube(P, tri, end_a, end_b, holes) -> _Tube | None:
    axis = span_axis(P, end_a, end_b)
    if axis is None:
        return None
    n = len(P)
    Pa, fans = [P], []
    for k, hole in enumerate(holes):  # filled with fans (b, a, centre): the loops close
        Pa.append(P[hole].mean(axis=0)[None])
        fans.append(np.c_[np.roll(hole, -1), hole, np.full(len(hole), n + k)])
    Pa = np.concatenate(Pa)
    allt = np.concatenate([tri, *fans]) if fans else tri
    E, TE = edge_table(allt)
    en, noise = _edge_data(Pa, allt, E, TE)
    e1 = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    e1 /= np.linalg.norm(e1)
    ha, hb = P[end_a] @ axis, P[end_b] @ axis
    inset = 1e-6 * float(hb.min() - ha.max())
    # from the first plane past each end loop to the plane through its bulk, as far as planes
    # still cut one loop (a notch of an end loop up the side would keep the stations off it)
    lo = _reach(Pa, E, TE, axis, float(ha.max()) + inset, float(np.median(ha)) + inset)
    hi = _reach(Pa, E, TE, axis, float(hb.min()) - inset, float(np.median(hb)) - inset)
    return _Tube(Pa, E, TE, en, noise, axis, np.stack([e1, np.cross(axis, e1)]), lo, hi)


def _reach(P, E, TE, axis, inner: float, outer: float, steps: int = 20) -> float:
    """The station nearest ``outer`` that still cuts one loop, from ``inner`` (bisection)."""
    if slice_loop(P, E, TE, axis, outer) is not None:
        return outer
    for _ in range(steps):
        mid = 0.5 * (inner + outer)
        inner, outer = (mid, outer) if slice_loop(P, E, TE, axis, mid) is not None else (inner, mid)
    return inner


def _raw(tb: _Tube, h: float, room: float = 0.0):
    """One station: ``(height, points, 2D points, edge ids)`` counter-clockwise about the axis,
    repeated points dropped; at ``h``, or where the plane cuts one loop within a third of
    ``room`` of it (not through a filled hole's fan). ``None`` when there is no such plane."""
    for x in h + room * np.array([0.0, 0.01, -0.01, 0.1, -0.1, 0.3, -0.3]):
        got = slice_loop(tb.P, tb.E, tb.TE, tb.axis, x) if tb.lo <= x <= tb.hi else None
        if got is not None:
            h = float(x)
            break
    if got is None:
        return None
    X, le = got
    Q = X @ tb.frame.T
    step = np.linalg.norm(np.roll(Q, -1, axis=0) - Q, axis=1)
    keep = step > 1e-12 * max(float(step.sum()), 1e-300)
    X, Q, le = X[keep], Q[keep], le[keep]
    if len(X) < DEGREE + 2:
        return None
    area = 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
    if area < 0.0:
        X, Q, le = X[::-1], Q[::-1], le[::-1]
    return h, X, Q, le


def cut_sections(tb: _Tube, heights: np.ndarray, target: float,
                 outward: bool | None = None):  # fmt: skip
    """The sections at the stations ``heights`` (sorted), anchored consistently: the section
    whose largest end turns the most fixes the anchor; each neighbour, outwards from it,
    takes its candidate end nearest the previous anchor. ``(sections, outward)``: ``outward``
    whether the facets face away from the axis (the sections run counter-clockwise about it;
    else clockwise). ``None`` when a station does not cut one loop."""
    gap = np.diff(np.r_[tb.lo, heights, tb.hi]).clip(0.0)
    room = np.minimum(gap[:-1], gap[1:])
    raw = [_raw(tb, float(h), float(r)) for h, r in zip(heights, room, strict=True)]
    if any(r is None for r in raw):
        return None
    heights, raw = [r[0] for r in raw], [r[1:] for r in raw]
    if outward is None:  # the facets' normals against the outer side of the loops
        side = 0.0
        for _X, Q, le in raw:
            t = np.roll(Q, -1, axis=0) - np.roll(Q, 1, axis=0)
            nrm = tb.en[le] @ tb.frame.T
            side += float(np.sum(t[:, 1] * nrm[:, 0] - t[:, 0] * nrm[:, 1]))
        outward = side > 0.0
    cand = [candidates(Q) for _X, Q, _le in raw]
    k0 = int(np.argmax([c[1][0] if len(c[0]) else -np.inf for c in cand]))
    if not len(cand[k0][0]):
        return None
    pick = {k0: int(cand[k0][0][0])}
    for step in (1, -1):
        k = k0 + step
        while 0 <= k < len(raw):
            prev = raw[k - step][1][pick[k - step]]
            idx = cand[k][0]
            if not len(idx):
                return None
            pick[k] = int(idx[np.argmin(np.linalg.norm(raw[k][1][idx] - prev, axis=1))])
            k += step
    out = []
    for k, (X, Q, le) in enumerate(raw):
        i, corner = anchor(Q, pick[k], cand[k][2], tb.noise[le], target)
        if not outward:  # clockwise: u runs the other way, from the same anchor
            X, i = X[::-1], len(X) - 1 - i
        X = np.roll(X, -i, axis=0)
        s, L = _arc(X)
        out.append(Section(float(heights[k]), X, s / L, corner, L, float(tb.noise[le].max())))
    return out, outward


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
        s = sc.u * sc.length
        x = g * sc.length
        w = sc.length / BINS
        reach = [np.clip(x + d, 0.0, sc.length) if closure == C0 else x + d for d in (-w, 0, w)]
        p0, p1, p2 = (_at(Q, s, sc.length, r) for r in reach)
        a, b = p1 - p0, p2 - p1
        th = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
        kappa = th / w
        rows.append(sc.length * (kappa + 1.0 / sc.length) ** 0.75)
    return np.percentile(np.asarray(rows), 90.0, axis=0)


def _data(secs: list[Section], closure: str, vmap) -> tuple[np.ndarray, np.ndarray]:
    """Section points and their (u, v) parameters; on a c0 surface the anchor counts on both
    sides of the seam (u = 0 and u = 1)."""
    X, uv = [], []
    for sc in secs:
        v = vmap(sc.h)
        X.append(sc.xyz)
        uv.append(np.c_[sc.u, np.full(len(sc.u), v)])
        if closure == C0:
            X.append(sc.xyz[:1])
            uv.append([[1.0, v]])
    return np.concatenate(X), np.concatenate(uv)


def loft(secs: list[Section], closure: str, su: int, vmap, ext: np.ndarray, prof: np.ndarray):
    """The tensor-product least squares surface through the section points (``su`` spans in u
    equidistributing ``prof``; v knots at the inner stations), and the points' distances."""
    X, uv = _data(secs, closure, vmap)
    ku = _full(_layout(prof, su), closure)
    vs = np.array([vmap(sc.h) for sc in secs])
    kv = _full(vs[1:-1], "")
    surf = _solve(uv, X, ku, kv, ext, SMOOTH, None, closure)
    if surf is None:
        return None, None
    surf = replace(surf, method="sections", cache={})
    return surf, np.abs(surf.newton(X, uv)[1])


# -- fit --------------------------------------------------------------------------------------


def fit_sections(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray,
                 holes: list[np.ndarray], tol: float, *,
                 accept: Callable[[FreeformResult], bool] | None = None,
                 target_share: float = 0.5, max_poles: int = MAX_POLES,
                 deadline: float | None = None) -> FreeformResult | None:  # fmt: skip
    """The surface closed in u of a tube region by its sections (see the module notes): c0
    along a crease (a corner at the anchor of most sections), then periodic; else periodic
    only (a seam where the sections show no crease is a kink of the surface the data lack).
    The first fit ``accept`` takes (default: its vertices within ``tol``); ``None`` when the
    sections cannot be cut or anchored or no fit is taken."""
    tb = _tube(P, tri, end_a, end_b, holes) if len(P) >= MIN_POINTS else None
    probe = None if tb is None else cut_sections(tb, np.linspace(tb.lo, tb.hi, 3), tol)
    if probe is None:
        return None
    workclock.spend(workclock.FREEFORM_UNITS)
    target, outward = target_share * tol, probe[1]
    h0, h1 = float((P @ tb.axis).min()), float((P @ tb.axis).max())
    span, perim = h1 - h0, float(np.mean([sc.length for sc in probe[0]]))
    count = max(4, int(np.ceil((tb.hi - tb.lo) / (perim / SECTION_SPACING)))) + 1
    got = cut_sections(tb, np.linspace(tb.lo, tb.hi, count), target, outward)
    if got is None:
        return None
    secs = got[0]
    order = [C0, PERIODIC] if 2 * sum(sc.corner for sc in secs) > len(secs) else [PERIODIC]
    ext = np.array([perim, span * (1.0 + 2.0 * MARGIN)])

    def vmap(h):
        return ((h - h0) / span + MARGIN) / (1.0 + 2.0 * MARGIN)

    for closure in order:
        if deadline is not None and workclock.now() > deadline:
            break
        got = _loft_refined(tb, secs, outward, closure, vmap, ext, P, tol, target, max_poles,
                            deadline)  # fmt: skip
        if got is None:
            continue
        secs, surf, su, prof = got
        res = _refit(tb, outward, P, tri, secs, surf, su, prof, vmap, ext, target, closure,
                     max_poles, deadline)  # fmt: skip
        if res is not None and _regular(res.surface, vmap(h0), vmap(h1)):
            if accept(res) if accept is not None else res.max_resid <= tol:
                return res
    return None


def _refit(tb, outward, P, tri, secs, loft_surf, su, prof, vmap, ext, target, closure,
           max_poles, deadline):  # fmt: skip
    """The surface on stations: least squares of the region's vertices (at their closest
    points on the loft, corrected within ``TRUST``) and the section points (their own
    parameters, as facet points: ``FACET_WEIGHT``; they hold the surface between the vertices
    of long facets, where a fit of the vertices alone waves), v knots at the inner stations.
    Until the vertices are within ``target``, the u spans grow (from the loft's) while section
    points are off by more than that and their section's sag, and a station is added between
    two where a vertex between them is off. On a c0 surface the anchors count as vertices (on
    both sheets, within ``target`` too): a crease has few vertices, they hold the seam on it."""
    uv0 = loft_surf.closest(P)[0]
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
        Xs, uvs = _data(secs, closure, vmap)
        wts = np.r_[np.ones(len(P)), np.full(len(Xs), FACET_WEIGHT**2)]
        anchors = np.flatnonzero(((uvs[:, 0] == 0.0) | (uvs[:, 0] == 1.0)) & (closure == C0))
        wts[len(P) + anchors] = 1.0
        ku, kv = _full(_layout(prof, su), closure), _full(vs[1:-1], "")
        uv, surf = uv0, None
        for _k in range(3):  # a fit and two parameter corrections (as ``tube.fit_tube``)
            surf = _solve(np.r_[uv, uvs], np.r_[P, Xs], ku, kv, ext, SMOOTH, None, closure, wts)
            if surf is None:
                return best
            uv = surf.newton(P, uv, trust=TRUST)[0]
        surf = replace(surf, method="sections", cache={})
        ad = np.abs(surf.closest(P, accept=target)[1])
        sd = np.abs(surf.newton(Xs, uvs)[1])
        res = FreeformResult(surf, float(max(ad.max(), sd[anchors].max(initial=0.0))),
                             float(np.sqrt(np.mean(ad * ad))), (su, len(vs) - 1), None,
                             uv[tri].mean(axis=1), float(np.median(ad)))  # fmt: skip
        stale = 0 if best is None or res.max_resid < 0.9 * best.max_resid else stale + 1
        if best is None or res.max_resid < best.max_resid:
            best = res
        if res.max_resid <= target or stale > 1:
            break
        # a section point lies on the facets, up to its section's sag inside the surface
        off = float((sd - np.concatenate([np.full(len(sc.u) + (closure == C0), sc.sag)
                                          for sc in secs])).max())  # fmt: skip
        if off > target:
            su = int(np.ceil(su * float(np.clip((off / target) ** 0.25, 1.25, 2.5))))
        hs = np.array([sc.h for sc in secs])
        worst = np.zeros(len(hs) - 1)
        np.maximum.at(worst, np.clip(np.searchsorted(hs, hv) - 1, 0, len(hs) - 2), ad)
        split = np.flatnonzero(worst > target)
        if len(split):
            got = cut_sections(tb, np.sort(np.r_[hs, 0.5 * (hs[split] + hs[split + 1])]),
                               target, outward)  # fmt: skip
            if got is None:
                break
            secs = got[0]
    return best


def _regular(surf, v0: float, v1: float, per_span: int = 8) -> bool:
    """No fold over the region (v in ``[v0, v1]``): sampled ``per_span`` times per knot span,
    no u or v tangent turns back between neighbouring samples. A fit that holds its vertices
    and facets may still loop between them, and the face built on it then leaves the mesh."""

    def grid(knots, lo, hi):
        k = np.unique(np.clip(knots, lo, hi))
        t = (np.arange(per_span) + 0.5) / per_span
        return (k[:-1, None] + np.diff(k)[:, None] * t[None, :]).ravel()

    u, v = grid(surf.uknots, 0.0, 1.0), grid(surf.vknots, v0, v1)
    U, V = np.meshgrid(u, v, indexing="ij")
    _S, Su, Sv = (x.reshape(len(u), len(v), 3) for x in surf.derivatives(U.ravel(), V.ravel(), 1))
    return bool((Su[1:] * Su[:-1]).sum(axis=2).min() > 0.0
                and (Sv[:, 1:] * Sv[:, :-1]).sum(axis=2).min() > 0.0)  # fmt: skip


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
        if len(split):
            mids = 0.5 * (hs[split] + hs[split + 1])
            got = cut_sections(tb, np.sort(np.r_[hs, mids]), target, outward)
            if got is None:
                break
            secs = got[0]
            prof = _profile(secs, tb.frame, closure)
    return best


__all__ = ["Section", "chord_turning", "cut_sections", "edge_table", "fit_sections", "slice_loop",
           "span_axis"]  # fmt: skip
