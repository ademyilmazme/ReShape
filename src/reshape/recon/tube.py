"""Closed freeform regions: a tube (an airfoil between hub and tip, a duct) as one B-spline
surface closed in u (``bsurface``: periodic, or C0 at a seam that may be a crease).

A B-spline patch parametrises a disk; a tube is not one. The previous way (``freeform``) cut
the region open at its sharp edges and split it into two twin faces at an iso-line; where the
crease does not run from end to end (an airfoil's trailing edge that fades below the
tessellation's facet angles towards the hub) the region could not be parametrised at all.
Here:

1. **Topology** (``tube_topology``): the region is connected, of genus 0, with two or more
   boundary loops: its two ends (``_ends``), the others holes (on an airfoil: islands of a
   few triangles behind false creases; or real holes). A hole is filled with a fan of virtual
   triangles for the parametrisation only; its triangles are not data.
2. **Cut** (``cut_path``): the shortest edge path from one end to the other through the
   inside, an edge's length discounted by its curvature: it follows the tightest ridge (an
   airfoil's trailing edge) where there is one, else takes the shortest way. The ridge is
   then an iso-parameter line, as a tensor-product surface needs it.
3. **Parameters** (``parametrise_tube``): the region cut open along the path is a disk mapped
   onto the unit square, its boundary to the square's (the two sides of the cut to u = 0 and
   u = 1 by arc length, the ends to v = 0 and v = 1 by arc length) and its inside by a
   harmonic map with positive (floored cotangent) weights: one-to-one for a convex boundary
   (Tutte, Floater 1997). The two copies of a cut vertex lie at u = 0 and u = 1: the same
   point on a surface closed in u.
4. **Fit** (``fit_tube``): least squares with parameter correction as ``freeform``, the knots
   refined where the fit is off and in the direction the surface bends there (an airfoil needs
   hundreds of spans round its section and a few along its span), until the vertices are within
   ``target_share * tol`` or the pole budget is spent.

The caller accepts the fit through the same vertex and facet tests as any other.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import dijkstra

from . import workclock
from .bsurface import C0, DEGREE, PERIODIC
from .freeform import (
    MARGIN,
    MAX_POLES,
    MIN_POINTS,
    FreeformResult,
    _facet_points,
    _signed_areas,
    _solve,
    cut_open,
)

RIDGE_PERCENTILE = 95.0  # the cut prefers edges curved like this share of the region's
WEIGHT_FLOOR = 1e-3  # harmonic weights floored at this share of their median (positive)
BULGE = 0.02  # the square's sides bulge out by this (a chord on a straight side would flatten)
MAX_REFINE = 12  # knot refinement rounds of one fit
MAX_STALE = 2  # rounds in a row that do not bring the error down by a tenth end the fit
TRUST = (0.005, 0.02)  # a parameter correction moves a point at most this far (u, v)


@dataclass(frozen=True, slots=True)
class TubeParametrisation:
    uv: np.ndarray  # per vertex of the cut-open region (u in [0, 1], v in [0, 1])
    tri: np.ndarray  # the region's triangles on the cut-open vertices
    orig: np.ndarray  # region vertex of each cut-open vertex
    perimeter: float  # mean length of the two ends (mm)
    span: float  # length of the cut (mm)


# -- topology ---------------------------------------------------------------------------------


def boundary_loops(tri: np.ndarray) -> list[np.ndarray] | None:
    """Boundary loops of a triangle set as vertex cycles in the triangles' orientation;
    ``None`` when it is not an oriented 2-manifold with boundary (a half-edge twice, or a vertex
    where two boundary loops touch)."""
    he = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).astype(np.int64)
    n = int(tri.max()) + 1
    key = he[:, 0] * n + he[:, 1]
    if len(np.unique(key)) != len(key):
        return None
    border = ~np.isin(he[:, 1] * n + he[:, 0], key)
    a, b = he[border, 0], he[border, 1]
    if len(np.unique(a)) != len(a):
        return None
    nxt = dict(zip(a.tolist(), b.tolist(), strict=True))
    loops, seen = [], set()
    for start in a.tolist():
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = nxt.get(v)
            if v is None:
                return None
        if v != start:
            return None
        loops.append(np.asarray(loop, np.int64))
    return loops


def _loop_length(P: np.ndarray, loop: np.ndarray) -> float:
    return float(np.linalg.norm(P[np.roll(loop, -1)] - P[loop], axis=1).sum())


def _ends(P: np.ndarray, tri: np.ndarray, loops: list[np.ndarray]) -> list[int]:
    """The loops in the order of their length, but the two ends first. They are the two longest,
    unless a hole is longer (a slot along the wall, the ragged foot of a rib). An end encloses
    the section of the tube and the wall beside it stands across that, the wall beside a hole
    lies in its plane: where the two that enclose most, each counted as far as the wall stands
    across it, are others, the pair is taken that has more of the wall between its centres."""
    size = [_loop_length(P, lp) for lp in loops]
    order = sorted(range(len(loops)), key=lambda k: -size[k])
    if len(loops) == 2:
        return order
    t = P[tri]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-300)[:, None]
    he = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).astype(np.int64)
    key = he[:, 0] * len(P) + he[:, 1]
    at = np.argsort(key)
    key = key[at]
    across, centre = [], []
    for lp, long in zip(loops, size, strict=True):
        b = np.roll(lp, -1)
        w = np.linalg.norm(P[b] - P[lp], axis=1)
        c = (w[:, None] * (P[lp] + P[b])).sum(axis=0) / max(2.0 * long, 1e-300)
        axis = np.cross(P[lp] - c, P[b] - c).sum(axis=0)
        encloses = float(np.linalg.norm(axis))
        axis /= max(encloses, 1e-300)
        beside = n[at[np.searchsorted(key, lp * len(P) + b)] % len(tri)]
        across.append(encloses * (1.0 - float(np.abs(beside @ axis) @ w) / max(long, 1e-300)))
        centre.append(c)
    other = sorted(range(len(loops)), key=lambda k: -across[k])[:2]
    if set(other) == set(order[:2]):
        return order

    def between(pair: list[int]) -> float:
        a, b = centre[pair[0]], centre[pair[1]]
        s = (t.mean(axis=1) - a) @ (b - a)
        return float(area[(s >= 0.0) & (s <= (b - a) @ (b - a))].sum())

    if between(other) <= between(order[:2]):
        return order
    return other + [k for k in order if k not in other]


def tube_topology(P: np.ndarray, tri: np.ndarray):
    """``(end_a, end_b, holes)`` of a region that is a tube (connected, genus 0, two or more
    boundary loops; ``_ends``), else ``None``."""
    loops = boundary_loops(tri)
    if loops is None or len(loops) < 2:
        return None
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1),
                  axis=0)  # fmt: skip
    chi = len(np.unique(tri)) - len(e) + len(tri)
    if chi != 2 - len(loops):
        return None  # not genus 0 (or not connected)
    order = _ends(P, tri, loops)
    return loops[order[0]], loops[order[1]], [loops[k] for k in order[2:]]


def cut_path(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray,
             holes: list[np.ndarray], ridge: tuple[np.ndarray, np.ndarray] | None = None
             ) -> np.ndarray | None:  # fmt: skip
    """Vertex path from ``end_a`` to ``end_b`` through the inside (no other boundary vertex),
    shortest with each edge's length weighted by ``exp(-k / k95)``: ``ridge`` gives vertex
    pairs and their curvature ``k`` (dihedral angle per width of the two facets), ``k95`` its
    95th percentile. The cut then runs along the tightest ridge between the ends (an
    airfoil's trailing edge), and a tube without one is cut along a shortest line."""
    n = len(P)
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1),
                  axis=0)  # fmt: skip
    where = np.zeros(n, np.int8)  # 0 inside, 1 end a, 2 end b, 3 hole
    where[end_a], where[end_b] = 1, 2
    for h in holes:
        where[h] = 3
    wa, wb = where[e[:, 0]], where[e[:, 1]]
    e = e[((wa == 0) | (wb == 0) | (wa != wb)) & (wa != 3) & (wb != 3)]
    w = np.linalg.norm(P[e[:, 1]] - P[e[:, 0]], axis=1)
    if ridge is not None and len(ridge[0]):
        rp = np.sort(np.asarray(ridge[0], np.int64).reshape(-1, 2), 1)
        rk = np.asarray(ridge[1], float)
        k95 = max(float(np.percentile(rk, RIDGE_PERCENTILE)), 1e-12)
        key = rp[:, 0] * n + rp[:, 1]
        order = np.argsort(key)
        ek = e[:, 0] * n + e[:, 1]
        j = np.clip(np.searchsorted(key[order], ek), 0, len(key) - 1)
        hit = key[order][j] == ek
        k = np.where(hit, rk[order][j], 0.0)
        w = w * np.exp(-k / k95)
    w = np.maximum(w, 1e-12)
    g = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()  # fmt: skip
    dist, pred, _src = dijkstra(g, indices=end_a, min_only=True, return_predecessors=True)
    end = int(end_b[np.argmin(dist[end_b])])
    if not np.isfinite(dist[end]):
        return None
    path = [end]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = np.asarray(path[::-1], np.int64)
    if where[path[0]] != 1 or (where[path[1:-1]] != 0).any():
        return None
    return path


# -- parameters -------------------------------------------------------------------------------


def _cot_weights(Q: np.ndarray, tri: np.ndarray, n: int) -> sp.csr_matrix:
    """Symmetric harmonic weights (half cotangents of the opposite angles), floored positive."""
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = tri[:, k], tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]
        a, b = Q[i] - Q[o], Q[j] - Q[o]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        rows += [i, j]
        cols += [j, i]
        c = 0.5 * np.einsum("ij,ij->i", a, b) / np.maximum(cross, 1e-300)
        vals += [c, c]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()  # fmt: skip
    W.sum_duplicates()
    floor = WEIGHT_FLOOR * float(np.median(np.abs(W.data))) if W.nnz else 1.0
    W.data = np.maximum(W.data, max(floor, 1e-12))
    return W


def parametrise_tube(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray,
                     holes: list[np.ndarray], path: np.ndarray
                     ) -> TubeParametrisation | None:  # fmt: skip
    """Unit-square parameters of the tube cut open along ``path`` (see the module notes);
    ``None`` when the map flips a triangle."""
    n = len(P)
    # holes filled with fans (b, a, centre) on their boundary half-edges a -> b
    Pa, fans = [P], []
    for k, h in enumerate(holes):
        c = n + k
        Pa.append(P[h].mean(axis=0)[None])
        fans.append(np.c_[np.roll(h, -1), h, np.full(len(h), c)])
    Pa = np.concatenate(Pa)
    allt = np.concatenate([tri, *fans]) if fans else tri
    new_tri, orig = cut_open(allt, np.c_[path[:-1], path[1:]])
    # the left copy of a path vertex: in the triangle that holds the half-edge p_i -> p_i+1
    left = set()
    for i in range(len(path) - 1):
        a, b = int(path[i]), int(path[i + 1])
        hit = np.flatnonzero(((allt[:, 0] == a) & (allt[:, 1] == b))
                             | ((allt[:, 1] == a) & (allt[:, 2] == b))
                             | ((allt[:, 2] == a) & (allt[:, 0] == b)))  # fmt: skip
        if len(hit) != 1:
            return None
        t = int(hit[0])
        for x in (a, b):
            left.add(int(new_tri[t][int(np.argmax(allt[t] == x))]))
    nn = len(orig)
    fixed = np.full(nn, False)
    uv = np.zeros((nn, 2))
    seg = np.linalg.norm(np.diff(P[path], axis=0), axis=1)
    span = float(seg.sum())
    s = np.r_[0.0, np.cumsum(seg)] / max(span, 1e-300)
    pos = {int(v): k for k, v in enumerate(path)}
    for c in range(nn):
        k = pos.get(int(orig[c]))
        if k is not None:  # the sides bulge out a little: a strictly convex boundary
            b = BULGE * np.sin(np.pi * s[k])
            uv[c] = (-b if c in left else 1.0 + b, s[k])
            fixed[c] = True
    # the ends: v = 0 / 1, u by arc length from the cut, increasing away from its left side
    for loop, v_end, p_end in ((end_a, 0.0, int(path[0])), (end_b, 1.0, int(path[-1]))):
        k0 = int(np.flatnonzero(loop == p_end)[0])
        lp = np.roll(loop, -k0)
        d = np.linalg.norm(P[np.roll(lp, -1)] - P[lp], axis=1)
        f = np.r_[0.0, np.cumsum(d)[:-1]] / max(float(d.sum()), 1e-300)
        a, b = int(lp[0]), int(lp[1])
        hit = np.flatnonzero(((allt[:, 0] == a) & (allt[:, 1] == b))
                             | ((allt[:, 1] == a) & (allt[:, 2] == b))
                             | ((allt[:, 2] == a) & (allt[:, 0] == b)))  # fmt: skip
        if len(hit) != 1:
            return None
        t = int(hit[0])
        c0 = int(new_tri[t][int(np.argmax(allt[t] == a))])
        up = c0 in left
        where = {int(v): k for k, v in enumerate(lp)}
        for c in np.flatnonzero(np.isin(orig, lp) & ~fixed):
            u = f[where[int(orig[c])]] if up else 1.0 - f[where[int(orig[c])]]
            uv[c] = (u, v_end + (1.0 if v_end else -1.0) * BULGE * np.sin(np.pi * u))
            fixed[c] = True
    free = np.flatnonzero(~fixed)
    if len(free):  # (none: every vertex on an end, triangles from end to end)
        W = _cot_weights(Pa[orig], new_tri, nn)
        L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
        A = L[free][:, free].tocsc()
        rhs = -(L[free][:, np.flatnonzero(fixed)] @ uv[fixed])
        try:
            lu = spla.splu(A)
        except RuntimeError:
            return None
        uv[free] = np.stack([lu.solve(np.ascontiguousarray(rhs[:, k])) for k in range(2)], 1)
    real_t = new_tri[: len(tri)]
    if not np.all(np.isfinite(uv)):
        return None
    sa = _signed_areas(uv, real_t)
    if (sa < 0).sum() > (sa > 0).sum():
        uv[:, 1] = 1.0 - uv[:, 1]
        sa = -sa
    if sa.min() <= 0.0:
        return None
    # back to the unit square by two monotone stretches (orientation kept): u per v, then v
    # per u; the two copies of a cut vertex land on u = 0 and u = 1, the ends on v = 0 and 1
    b = BULGE * np.sin(np.pi * np.clip(uv[:, 1], 0.0, 1.0))
    uv[:, 0] = (uv[:, 0] + b) / (1.0 + 2.0 * b)
    c = BULGE * np.sin(np.pi * np.clip(uv[:, 0], 0.0, 1.0))
    uv[:, 1] = (uv[:, 1] + c) / (1.0 + 2.0 * c)
    uv = np.clip(uv, 0.0, 1.0)  # rounding
    keep = np.flatnonzero(orig < n)
    renum = np.full(nn, -1, np.int64)
    renum[keep] = np.arange(len(keep))
    perim = 0.5 * (_loop_length(P, end_a) + _loop_length(P, end_b))
    return TubeParametrisation(uv[keep], renum[real_t], orig[keep], perim, span)


# -- fit --------------------------------------------------------------------------------------


def _periodic_knots(inner: np.ndarray) -> np.ndarray:
    """Unrolled knot vector of a periodic spline with the knots ``0, inner, 1`` in a period."""
    t = np.r_[0.0, inner, 1.0]
    n = len(t) - 1
    return np.r_[t[n - DEGREE : n] - 1.0, t, t[1 : DEGREE + 1] + 1.0]


def _full(inner: np.ndarray, closure: str) -> np.ndarray:
    if closure == PERIODIC:
        return _periodic_knots(inner)
    return np.r_[np.zeros(DEGREE + 1), inner, np.ones(DEGREE + 1)]


def _n_poles(inner_u: np.ndarray, inner_v: np.ndarray, closure: str) -> int:
    if closure == PERIODIC:
        nu = len(inner_u) + 1
    else:
        nu = len(inner_u) + DEGREE + (0 if closure == C0 else 1)
    return nu * (len(inner_v) + DEGREE + 1)


BINS = 256  # parameter bins of the knot density profiles
UNIFORM_SHARE = 0.15  # share of the knot density spread uniformly (no span without knots)
DENSITY_PERCENTILE = 90.0  # of a direction's density across the other direction


def density(P: np.ndarray, par: TubeParametrisation,
            closure: str = "") -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Knot density profiles along u and v (``BINS`` bins each): per unit parameter, the
    physical speed times the normal curvature in that direction to the power 3/4 (a cubic
    span of length h on curvature k is off by about k^3 h^4: equal error, h ~ k^(-3/4)), the
    ``DENSITY_PERCENTILE`` across the other direction (not the largest: a section's turn
    leaks into the span direction where the map is skewed). Positions and vertex normals are
    interpolated on a regular parameter grid and differenced along its rows and columns
    (gradients of thin triangles mix the two directions). Periodic: also across the seam
    (u = 0 = 1)."""
    from scipy.interpolate import LinearNDInterpolator

    X = P[par.orig]
    t3 = X[par.tri]
    fn = np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0])
    nrm = np.zeros((len(P), 3))
    for k in range(3):
        np.add.at(nrm, par.orig[par.tri[:, k]], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    g = (np.arange(BINS) + 0.5) / BINS
    gu, gv = np.meshgrid(g, g, indexing="ij")
    f = LinearNDInterpolator(par.uv, np.c_[X, nrm[par.orig]])(gu, gv)  # (B, B, 6)
    if not np.all(np.isfinite(f)):
        f = np.where(np.isfinite(f), f, np.nanmean(f, axis=(0, 1)))
    Xg, Ng = f[..., :3], f[..., 3:]
    Ng /= np.maximum(np.linalg.norm(Ng, axis=2, keepdims=True), 1e-300)
    k0 = 1.0 / max(par.perimeter, par.span)
    out = []
    for ax in (0, 1):
        wrap = ax == 0 and closure == PERIODIC
        Xa = np.concatenate([Xg, Xg[:1]]) if wrap else Xg
        Na = np.concatenate([Ng, Ng[:1]]) if wrap else Ng
        dX = np.linalg.norm(np.diff(Xa, axis=ax), axis=2)
        dN = np.linalg.norm(np.diff(Na, axis=ax), axis=2)
        rho = dX * BINS * (dN / np.maximum(dX, 1e-300) + k0) ** 0.75
        prof = np.percentile(rho, DENSITY_PERCENTILE, axis=1 - ax)
        if wrap:  # the difference across the seam belongs to both of its sides
            prof = np.maximum(prof, np.roll(prof, 1))[:BINS]
        else:
            prof = np.r_[prof, prof[-1]]  # BINS values (one difference fewer)
        out.append(prof)
    return out[0], out[1]


def _layout(prof: np.ndarray, spans: int) -> np.ndarray:
    """Interior knots of ``spans`` spans on ``[0, 1]`` equidistributing the density profile
    (``UNIFORM_SHARE`` of it uniform)."""
    rho = (1.0 - UNIFORM_SHARE) * prof / max(float(prof.mean()), 1e-300) + UNIFORM_SHARE
    cdf = np.r_[0.0, np.cumsum(rho)] / float(rho.sum())
    x = np.linspace(0.0, 1.0, BINS + 1)
    inner = np.interp(np.arange(1, spans) / spans, cdf, x)
    if np.any(np.diff(np.r_[0.0, inner, 1.0]) < 1e-6):
        inner = np.linspace(0.0, 1.0, spans + 1)[1:-1]
    return inner


def _nearer_sheet(ad: np.ndarray, orig: np.ndarray, target: float):
    """Per cut-open vertex: the distance of its region vertex to the surface (the nearer of
    its copies) and its weight as data: a copy of a cut vertex held on the far side of the
    seam (its sheet ends there, the vertex lies beyond) is no data. On a c0 surface the cut,
    a zigzag of mesh edges where it does not follow a crease, need not be the seam."""
    best = np.full(int(orig.max()) + 1, np.inf)
    np.minimum.at(best, orig, ad)
    near = best[orig]
    w = (ad <= np.maximum(2.0 * near, near + 0.25 * target)).astype(float)
    return near, w


def fit_tube(P: np.ndarray, par: TubeParametrisation, tol: float, closure: str, *,
             target_share: float = 0.5, smooth: float = 1e-4, corrections: int = 2,
             max_poles: int = MAX_POLES, facet_weight: float = 0.0,
             deadline: float | None = None) -> FreeformResult | None:  # fmt: skip
    """B-spline closed in u (``closure``) through the region's vertices ``P`` at the tube
    parameters ``par``; knots refined until the largest vertex distance is within
    ``target_share * tol``, the pole budget is spent or ``deadline`` (``workclock``) passes."""
    if len(P) < MIN_POINTS or closure not in (C0, PERIODIC):
        return None
    workclock.spend(workclock.FREEFORM_UNITS)
    X = P[par.orig]
    uv0 = np.c_[par.uv[:, 0], (par.uv[:, 1] + MARGIN) / (1.0 + 2.0 * MARGIN)]
    ext = np.array([par.perimeter, par.span * (1.0 + 2.0 * MARGIN)])
    facet_uv = _facet_points(par.tri)
    C = facet_uv(X) if facet_weight else None
    du, dv = density(P, par, closure)
    iu, iv = float(du.mean()), float(dv.mean())  # integrals over the unit parameter
    K = 8.0 / max(iu, iv)
    best: FreeformResult | None = None
    target = target_share * tol
    last, stale = None, 0
    for _ in range(MAX_REFINE):
        su = max(DEGREE + 1, int(np.ceil(K * iu)))
        sv = max(1, int(np.ceil(K * iv)))
        if last == (su, sv):
            K *= 1.3
            continue
        last = (su, sv)
        ku_in, kv_in = _layout(du, su), _layout(dv, sv)
        # the v profile covers the region; the knots spread over the margin linearly
        kv_in = (kv_in + MARGIN) / (1.0 + 2.0 * MARGIN)
        if _n_poles(ku_in, kv_in, closure) > max_poles:
            break
        ku, kv = _full(ku_in, closure), _full(kv_in, "")
        uv = uv0
        uv_c = facet_uv(uv0) if facet_weight else None
        surf, ad, w = None, None, None
        for k in range(corrections + 1):
            if k and facet_weight:
                uv_c = surf.newton(C, uv_c, trust=TRUST)[0]
            surf = _solve(uv, X, ku, kv, ext, smooth,
                          (uv_c, C, facet_weight) if facet_weight else None, closure,
                          w)  # fmt: skip
            if surf is None:
                break
            uv, d = surf.newton(X, uv, trust=TRUST)
            surf = replace(surf, seed_uv=uv, method="tube", cache={})
            ad, w = _nearer_sheet(np.abs(d), par.orig, target)
        if surf is None or ad is None:
            break
        res = FreeformResult(surf, float(ad.max()), float(np.sqrt(np.mean(ad * ad))),
                             (su, sv), None, uv[par.tri].mean(axis=1),
                             float(np.median(ad)))  # fmt: skip
        stale = 0 if best is None or res.max_resid < 0.9 * best.max_resid else stale + 1
        if best is None or res.max_resid < best.max_resid:
            best = res
        if res.max_resid <= target or stale > MAX_STALE:
            break
        if deadline is not None and workclock.now() > deadline:
            break
        # the error of a cubic span goes as h^4: more spans by the fourth root of the excess
        K *= float(np.clip((res.max_resid / target) ** 0.25, 1.25, 2.5))
    return best


__all__ = [
    "RIDGE_PERCENTILE",
    "TubeParametrisation",
    "boundary_loops",
    "cut_path",
    "fit_tube",
    "parametrise_tube",
    "tube_topology",
]
