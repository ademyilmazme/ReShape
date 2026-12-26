"""Freeform (B-spline) surface fit of a mesh region (Mode 1 As-Is, R2 with freeform faces).

A region with no analytic fit is fitted as one bicubic, non-rational, clamped B-spline surface:

1. **Parametrisation** of the region's vertices: the projection onto the best-fit (PCA) plane
   when it is one-to-one on the region (every triangle keeps its orientation and is tilted
   less than ``MAX_TILT_DEG`` from the plane: a height field), else a least-squares conformal
   map (LSCM, Levy et al. 2002) with two pinned vertices. A parametrisation that flips a
   triangle is rejected: no freeform fit.
2. **Domain**: the parameters are turned to their principal axes and scaled to the unit square
   with a margin, so that the surface extends beyond the region (corners and edges where the
   neighbouring surfaces meet it lie inside the domain).
3. **Least squares** for the poles on uniform knots, with a small second-difference penalty
   (the poles without data, in the margin or over a hole, are extrapolated smoothly), then
   parameter correction (every vertex re-projected onto the surface, refit). The knot spacing
   is refined until the largest orthogonal vertex distance is within the requested share of
   the fit tolerance, or the pole budget is spent.

The distance of a point to the surface is the orthogonal distance at its closest point (Newton
from the parameter of the nearest region vertex). The caller accepts the fit through the same
vertex and facet tests as an analytic fit; nothing here relaxes them.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from ..geometry.bspline import basis_ders
from . import workclock
from .bsurface import C0, DEGREE, PERIODIC, FreeformSurface

MAX_TILT_DEG = 80.0  # a PCA projection is accepted only below this triangle tilt
MARGIN = 0.04  # domain margin around the parameters, share of their extent per side
MAX_POLES = 6000
# weight of the triangle centroids and edge midpoints against the vertices: they hold the
# surface to the facets where the vertices leave it free (between the ends of long triangles),
# within the chordal error the facet test allows
FACET_WEIGHT = 0.3
MIN_POINTS = 16


# -- parametrisation -------------------------------------------------------------------------


def _signed_areas(uv: np.ndarray, tri: np.ndarray) -> np.ndarray:
    a, b, c = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    u, v = b - a, c - a
    return 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])


def _pca_uv(P: np.ndarray, tri: np.ndarray) -> np.ndarray | None:
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    e1, e2, e3 = vt
    t = P[tri]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nn = np.linalg.norm(n, axis=1)
    cosv = (n @ e3) / np.maximum(nn, 1e-300)
    if (cosv < 0).sum() > (cosv > 0).sum():
        e2, e3, cosv = -e2, -e3, -cosv
    if cosv.min() < np.cos(np.radians(MAX_TILT_DEG)):
        return None
    return np.stack([(P - c) @ e1, (P - c) @ e2], axis=1)


def _lscm_uv(P: np.ndarray, tri: np.ndarray) -> np.ndarray | None:
    """Least-squares conformal map with two pinned vertices (far apart)."""
    n, m = len(P), len(tri)
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    ex = b - a
    lx = np.linalg.norm(ex, axis=1)
    nrm = np.cross(b - a, c - a)
    area2 = np.linalg.norm(nrm, axis=1)
    good = (lx > 0) & (area2 > 1e-14)
    ex = ex / np.maximum(lx, 1e-300)[:, None]
    ey = np.cross(nrm / np.maximum(area2, 1e-300)[:, None], ex)
    # local coordinates z0 = 0, z1 = (lx, 0), z2 = (x2, y2)
    z = np.zeros((m, 3), complex)
    z[:, 1] = lx
    z[:, 2] = ((c - a) * ex).sum(1) + 1j * ((c - a) * ey).sum(1)
    w = np.stack([z[:, 2] - z[:, 1], z[:, 0] - z[:, 2], z[:, 1] - z[:, 0]], 1)
    w = w / np.sqrt(np.maximum(area2, 1e-300))[:, None]
    w[~good] = 0.0
    rows, cols, vals = [], [], []
    ti = np.arange(m)
    for k in range(3):
        vi = tri[:, k]
        # Re: a_k u_k - b_k v_k ; Im: b_k u_k + a_k v_k
        rows += [2 * ti, 2 * ti, 2 * ti + 1, 2 * ti + 1]
        cols += [vi, n + vi, vi, n + vi]
        vals += [w[:, k].real, -w[:, k].imag, w[:, k].imag, w[:, k].real]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(2 * m, 2 * n))  # fmt: skip
    i0 = int(np.argmin(P @ np.ones(3)))
    i1 = int(np.argmax(np.linalg.norm(P - P[i0], axis=1)))
    if i0 == i1:
        return None
    d = float(np.linalg.norm(P[i1] - P[i0]))
    pinned = np.array([i0, n + i0, i1, n + i1])
    pval = np.array([0.0, 0.0, d, 0.0])
    free = np.setdiff1d(np.arange(2 * n), pinned)
    Af, Ap = A[:, free], A[:, pinned]
    rhs = -(Ap @ pval)
    M = (Af.T @ Af).tocsc()
    try:
        with warnings.catch_warnings():  # (a singular matrix is a warning, with a result of nan)
            warnings.simplefilter("error", spla.MatrixRankWarning)
            x = spla.spsolve(M, Af.T @ rhs)
    except (RuntimeError, spla.MatrixRankWarning):
        return None
    if not np.all(np.isfinite(x)):
        return None
    sol = np.zeros(2 * n)
    sol[free] = x
    sol[pinned] = pval
    return np.stack([sol[:n], sol[n:]], axis=1)


def cut_open(tri: np.ndarray, crease: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate the vertices along ``crease`` (``(k, 2)`` vertex pairs) so that the triangles
    on its two sides no longer share them. Returns the new triangles and, per new vertex, the
    original vertex."""
    m = len(tri)
    he = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).astype(np.int64)
    owner = np.tile(np.arange(m), 3)
    n = int(tri.max()) + 1
    key = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    ck = np.asarray(crease, np.int64).reshape(-1, 2)
    ckey = np.minimum(ck[:, 0], ck[:, 1]) * n + np.maximum(ck[:, 0], ck[:, 1])
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = ks[1:] == ks[:-1]
    i1, i2 = order[:-1][same], order[1:][same]
    keep = ~np.isin(key[i1], ckey)
    i1, i2 = i1[keep], i2[keep]
    t1, t2 = owner[i1], owner[i2]
    rows, cols = [], []
    for x in (he[i1, 0], he[i1, 1]):
        rows.append(3 * t1 + (tri[t1] == x[:, None]).argmax(axis=1))
        cols.append(3 * t2 + (tri[t2] == x[:, None]).argmax(axis=1))
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(3 * m, 3 * m))
    _, lab = connected_components(g, directed=False)
    new_tri = lab.reshape(m, 3).astype(np.int64)  # (callers number pairs of them: a * n + b)
    orig = np.empty(int(lab.max()) + 1, np.int64)
    orig[lab] = tri.ravel()
    return new_tri, orig


@dataclass(frozen=True, slots=True)
class Parametrisation:
    uv: np.ndarray  # per (possibly duplicated) vertex
    tri: np.ndarray  # triangles on the duplicated vertices
    orig: np.ndarray  # original vertex of each duplicated vertex
    method: str


def parametrise(P: np.ndarray, tri: np.ndarray, crease: np.ndarray | None = None
                ) -> Parametrisation | None:  # fmt: skip
    """One-to-one parameters of the region's vertices ``P`` (``tri`` indexes ``P``), oriented
    so that every triangle keeps a positive signed area; the region is first cut open along
    ``crease`` (vertex pairs). ``None`` if no method gives a one-to-one map."""
    orig = np.arange(len(P))
    if crease is not None and len(crease):
        tri, orig = cut_open(tri, crease)
    Q = P[orig]
    for method, fn in (("pca", _pca_uv), ("lscm", _lscm_uv)):
        uv = fn(Q, tri)
        if uv is None:
            continue
        s = _signed_areas(uv, tri)
        if (s < 0).sum() > (s > 0).sum():
            uv[:, 1] = -uv[:, 1]
            s = -s
        if s.min() > 0:
            return Parametrisation(uv, tri, orig, method)
    return None


def _wrap_axis(par: Parametrisation) -> tuple[np.ndarray, np.ndarray] | None:
    """When the cut opened the region wide (a surface wrapped around, cut at a crease, e.g. a
    blade cut at its trailing edge): the direction across the opening and, per duplicated
    vertex group, the copies. ``None`` for slits that stay closed."""
    orig, uv = par.orig, par.uv
    order = np.argsort(orig, kind="stable")
    so = orig[order]
    starts = np.flatnonzero(np.r_[True, so[1:] != so[:-1]])
    counts = np.diff(np.r_[starts, len(so)])
    multi = starts[counts > 1]
    if not len(multi):
        return None
    first = order[multi]
    ext = float(np.ptp(uv, axis=0).max())
    disp, pairs = [], []
    for s0, c in zip(multi, counts[counts > 1], strict=True):
        idx = order[s0 : s0 + c]
        d = uv[idx[1:]] - uv[idx[0]]
        j = int(np.argmax(np.linalg.norm(d, axis=1)))
        disp.append(d[j])
        pairs.append((idx[0], idx[1 + j]))
    disp = np.asarray(disp)
    wide = np.linalg.norm(disp, axis=1) > 0.25 * ext
    del first
    if not wide.any():
        return None
    D = disp[wide]
    _, _, vt = np.linalg.svd(np.r_[D, -D], full_matrices=False)
    return vt[0], np.asarray(pairs)[wide]


def _box(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = q.min(axis=0), q.max(axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    lo, hi = lo - MARGIN * ext, hi + MARGIN * ext
    return (q - lo) / (hi - lo), hi - lo


def _normalise(uv: np.ndarray, axis: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Parameters turned to ``axis`` (default: their principal axes) and scaled into the unit
    square with a margin; returns them and the physical extents of the domain."""
    c = uv.mean(axis=0)
    if axis is None:
        _, _, vt = np.linalg.svd(uv - c, full_matrices=False)
    else:
        a = axis / np.linalg.norm(axis)
        vt = np.array([a, [-a[1], a[0]]])
    return _box((uv - c) @ vt.T)


# -- least squares ---------------------------------------------------------------------------


def _knots(spans: int, x: np.ndarray, density: float = 0.6) -> np.ndarray:
    """Clamped knots with ``spans`` spans on ``[0, 1]``: equal shares of a blend of the
    uniform and the data distribution of ``x`` (a tessellation is denser where the surface
    bends, so the knots follow the curvature)."""
    t = np.linspace(0.0, 1.0, 4097)
    xs = np.sort(x)
    ecdf = np.searchsorted(xs, t, side="right") / max(len(xs), 1)
    cdf = (1.0 - density) * t + density * ecdf
    inner = np.interp(np.arange(1, spans) / spans, cdf, t)
    inner = np.maximum.accumulate(inner)
    if np.any(np.diff(np.r_[0.0, inner, 1.0]) < 1e-6):
        inner = np.linspace(0.0, 1.0, spans + 1)[1:-1]
    return np.concatenate([np.zeros(DEGREE + 1), inner, np.ones(DEGREE + 1)])


def umap(nu: int, closure: str = "") -> np.ndarray:
    """Per pole column of the (unrolled) u basis, the column solved for: a closed surface
    shares columns (periodic: the last ``p`` are the first ``p``; c0: the last is the first)."""
    out = np.arange(nu)
    if closure == PERIODIC:
        return out % (nu - DEGREE)
    if closure == C0:
        out[-1] = 0
    return out


def _design(uv: np.ndarray, ku: np.ndarray, kv: np.ndarray, nv: int,
            closure: str = "") -> sp.csr_matrix:  # fmt: skip
    u = np.mod(uv[:, 0], 1.0) if closure == PERIODIC else uv[:, 0]
    su, du = basis_ders(u, ku, DEGREE, 0)
    sv, dv = basis_ders(uv[:, 1], kv, DEGREE, 0)
    m = len(uv)
    nu = len(ku) - DEGREE - 1
    cmap = umap(nu, closure)
    iu = cmap[(su - DEGREE)[:, None] + np.arange(DEGREE + 1)[None, :]]
    iv = (sv - DEGREE)[:, None] + np.arange(DEGREE + 1)[None, :]
    cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(m, -1)
    vals = (du[0].T[:, :, None] * dv[0].T[:, None, :]).reshape(m, -1)
    rows = np.repeat(np.arange(m), cols.shape[1])
    ns = int(cmap.max()) + 1
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(m, ns * nv))


def _second_differences(nu: int, nv: int, hu: float, hv: float,
                        closure: str = "") -> sp.csr_matrix:  # fmt: skip
    """Second differences of the pole grid along u, along v and mixed, scaled to physical
    second derivatives (mean pole spacing ``hu``, ``hv``); on a closed surface over the
    unrolled grid (periodic: also across the seam; c0: not across it)."""
    cmap = umap(nu, closure)
    ns = int(cmap.max()) + 1
    idx = cmap[:, None] * nv + np.arange(nv)[None, :]
    blocks = []

    def rows(stencil, scale):
        cs, ws = zip(*stencil, strict=True)
        k = cs[0].size
        r = np.repeat(np.arange(k), len(cs))
        c = np.stack([x.ravel() for x in cs], 1).ravel()
        w = np.tile(np.array(ws, float), k) * scale
        return sp.csr_matrix((w, (r, c)), shape=(k, ns * nv))

    if nu >= 3:
        blocks.append(rows([(idx[:-2], 1), (idx[1:-1], -2), (idx[2:], 1)], 1.0 / hu**2))
    if nv >= 3:
        blocks.append(rows([(idx[:, :-2], 1), (idx[:, 1:-1], -2), (idx[:, 2:], 1)], 1.0 / hv**2))
    if nu >= 2 and nv >= 2:
        s = np.sqrt(2.0) / (hu * hv)
        blocks.append(rows([(idx[:-1, :-1], 1), (idx[1:, :-1], -1), (idx[:-1, 1:], -1),
                            (idx[1:, 1:], 1)], s))  # fmt: skip
    return sp.vstack(blocks).tocsr()


def _facet_points(tri: np.ndarray):
    """The points the facet test checks (centroids and edge midpoints) as averages of vertex
    rows: a function of per-vertex rows (positions or parameters)."""
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1),
                  axis=0)  # fmt: skip

    def of(rows: np.ndarray) -> np.ndarray:
        return np.concatenate([rows[tri].mean(axis=1), rows[e].mean(axis=1)])

    return of


def _solve(uv, X, ku, kv, ext, smooth: float, facets=None, closure: str = "",
           weights: np.ndarray | None = None) -> FreeformSurface | None:  # fmt: skip
    """Least squares B-spline of the points ``X`` at ``uv`` with a second-difference penalty;
    ``facets`` ``(uv, points, weight)``: the triangle centroids and edge midpoints;
    ``closure``: closed in u (``bsurface``); ``weights``: per point (default 1)."""
    nu, nv = len(ku) - DEGREE - 1, len(kv) - DEGREE - 1
    cmap = umap(nu, closure)
    ns = int(cmap.max()) + 1
    B = _design(uv, ku, kv, nv, closure)
    hu, hv = ext[0] / (nu - DEGREE), ext[1] / (nv - DEGREE)
    D = _second_differences(nu, nv, hu, hv, closure)
    # penalty weight: ``smooth`` times the mean data weight per pole, the differences being
    # physical second derivatives times the squared spacing (dimensionless)
    lam = smooth * (hu * hv) ** 2 * len(X) / (ns * nv)
    BW = B if weights is None else sp.diags(weights) @ B
    M = BW.T @ B + lam * (D.T @ D)
    # solved for the poles less the data's centroid: exact (the basis is a partition of unity
    # and the penalty is blind to a translation), and the rounding no longer scales with the
    # distance of the region from the origin (data-free poles at a small ``smooth``)
    c0 = X.mean(axis=0)
    rhs = BW.T @ (X - c0)
    if facets is not None:
        Bc = _design(facets[0], ku, kv, nv, closure)
        M = M + facets[2] ** 2 * (Bc.T @ Bc)
        rhs = rhs + facets[2] ** 2 * (Bc.T @ (facets[1] - c0))
    solve = _factor(M.tocsc(), ns, nv, closure)
    if solve is None:
        return None
    sol = np.stack([solve(np.ascontiguousarray(rhs[:, k])) for k in range(3)], 1)
    if not np.all(np.isfinite(sol)):
        return None
    poles = sol.reshape(ns, nv, 3)[cmap] + c0
    return FreeformSurface(poles, ku, kv, X, uv, "", closure=closure,
                           edf=_edf(solve, (BW.T @ B).tocsr()))  # fmt: skip


def _factor(M: sp.csc_matrix, ns: int, nv: int, closure: str):
    """``solve(rhs)`` with the normal matrix ``M`` (unknowns ``iu * nv + iv``), or ``None``.

    Open surfaces: sparse LU. Closed in u: the matrix is symmetric positive definite and
    banded in the better of two orders, u varying fastest (the seam then couples columns
    within one v row: bandwidth about ``4 ns``) or v fastest with the u columns folded (0,
    ns - 1, 1, ns - 2, ...: the seam's neighbours are then near, about ``8 nv``); it is
    factored in that order without pivoting, the fill confined to the band. The fill-reducing
    order with partial pivoting took from one second to a minute at 4000 poles on the wrapped
    grid. A factorisation that fails (or a singular one, without pivots) falls back to it."""
    if closure:
        grid = np.arange(ns * nv).reshape(ns, nv)  # old index of (iu, iv)
        fold = np.empty(ns, np.int64)  # the u columns in the order 0, ns - 1, 1, ns - 2, ...
        fold[0::2] = np.arange(ns)[: (ns + 1) // 2]
        fold[1::2] = np.arange(ns)[::-1][: ns // 2]
        best = None
        for order in (grid.T.ravel(), grid[fold].ravel()):  # new index -> old
            C = M[order][:, order].tocsc()
            r, c = C.nonzero()
            if best is None or np.abs(c - r).max() < best[0]:
                best = (int(np.abs(c - r).max()), order, C)
        _b, order, C = best
        try:
            lu = spla.splu(C, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                           options={"SymmetricMode": True})  # fmt: skip
        except RuntimeError:
            lu = None
        if lu is not None and np.all(np.isfinite(lu.solve(np.ones(ns * nv)))):

            def banded(rhs: np.ndarray) -> np.ndarray:
                out = np.empty_like(rhs)
                out[order] = lu.solve(np.ascontiguousarray(rhs[order]))
                return out

            return banded
    try:
        return spla.splu(M).solve
    except RuntimeError:
        return None


def _edf(solve, G, probes: int = 8) -> float:
    """Effective degrees of freedom of a penalised least-squares fit, tr((G + P)^-1 G) with
    G the data's normal matrix (Hutchinson's estimate with +-1 probes, seeded): what a
    smoothing spline really spends of its poles, for a description length."""
    rng = np.random.default_rng(0)
    n = G.shape[0]
    tr = 0.0
    for _ in range(probes):
        z = rng.choice((-1.0, 1.0), n)
        tr += float(z @ solve(np.ascontiguousarray(G @ z)))
    return max(tr / probes, 1.0)


@dataclass(frozen=True, slots=True)
class FreeformResult:
    surface: FreeformSurface
    max_resid: float
    rms: float
    spans: tuple[int, int]
    split_u: float | None  # the region wraps: split it into two faces at this u (iso-line)
    tri_uv: np.ndarray  # per region triangle: the parameters of its centroid
    median_resid: float = 0.0  # median vertex distance (the noise level of a good fit)


MDL_SMOOTH = 1e-7  # penalty weight of a fit judged by description length


def fit_freeform(
    P: np.ndarray,
    tri: np.ndarray,
    tol: float,
    *,
    crease: np.ndarray | None = None,
    target_share: float = 0.5,
    smooth: float = 1e-4,
    corrections: int = 2,
    max_poles: int = MAX_POLES,
    facet_weight: float = 0.0,
    mdl_sigma0: float | None = None,
    maps: dict[bool, Parametrisation | None] | None = None,
) -> FreeformResult | None:
    """B-spline fit of a region: ``P`` its vertices, ``tri`` its triangles (indices into
    ``P``), ``crease`` vertex pairs of sharp edges inside the region (it is cut open there).
    Refines the knots until the largest vertex distance is within ``target_share * tol`` (or
    the pole budget is spent); returns the best fit, or ``None`` when the region cannot be
    parametrised one-to-one (or a wrapped region cannot be split cleanly). ``facet_weight``:
    the facets' centroids and edge midpoints are data too, at that weight (``FACET_WEIGHT``).
    ``mdl_sigma0`` (mm, the data's quantisation): refine on past the target while the
    description length ``2 N ln(rms / sigma0) + 3 n_poles ln N`` falls, and return the accepted
    fit of least description length (the complexity the data supports, not the first within
    the tolerance). ``maps``: the parameters found so far, by whether the region was cut open,
    for several calls with one region and one ``crease``."""
    if len(P) < MIN_POINTS or len(tri) < 4:
        return None
    workclock.spend(workclock.FREEFORM_UNITS)
    if mdl_sigma0 is not None:  # complexity is charged by its effective degrees of freedom:
        smooth = min(smooth, MDL_SMOOTH)  # the penalty only keeps the system regular
    cut, maps = crease is not None and len(crease) > 0, {} if maps is None else maps
    if cut not in maps:
        maps[cut] = parametrise(P, tri, crease)
    if (par := maps[cut]) is None:
        return None
    wrap = _wrap_axis(par) if cut else None
    uv0, ext = _normalise(par.uv, None if wrap is None else wrap[0])
    split_u = None
    if wrap is not None:
        pu = uv0[wrap[1], 0]  # (k, 2): both copies of every widely opened crease vertex
        lo, hi = pu.min(axis=1), pu.max(axis=1)
        split_u = float(0.5 * (lo.mean() + hi.mean()))
        if not (lo.max() < split_u - 0.05 and hi.min() > split_u + 0.05):
            return None  # the opening is not across one direction: no clean split
    X = P[par.orig]
    facet_uv = _facet_points(par.tri)  # the facets between the vertices (long triangles)
    C = facet_uv(X)
    longest = float(max(ext))
    best: FreeformResult | None = None
    best_dl: float | None = None
    for div in (6, 10, 16, 24, 34, 46, 60, 76):
        h = longest / div
        su, sv = max(2, int(np.ceil(ext[0] / h))), max(2, int(np.ceil(ext[1] / h)))
        if (su + DEGREE) * (sv + DEGREE) > max_poles:
            break
        ku, kv = _knots(su, uv0[:, 0]), _knots(sv, uv0[:, 1])
        uv, uv_c = uv0, facet_uv(uv0)
        surf = None
        for k in range(corrections + 1):
            if k and facet_weight:
                # the facet points at their own closest parameters (their vertices' mean is off
                # where the parametrisation stretches: a leading edge, a long triangle)
                uv_c = surf.newton(C, uv_c)[0]
            surf = _solve(
                uv, X, ku, kv, ext, smooth, (uv_c, C, facet_weight) if facet_weight else None
            )
            if surf is None:
                break
            uv, d = surf.newton(X, uv)
            surf = replace(surf, seed_uv=uv, method=par.method, cache={})
        if surf is None:
            continue
        ad = np.abs(d)
        tuv = uv[par.tri].mean(axis=1)
        res = FreeformResult(surf, float(ad.max()), float(np.sqrt(np.mean(ad * ad))), (su, sv),
                             split_u, tuv, float(np.median(ad)))  # fmt: skip
        if mdl_sigma0 is not None:  # least description length among the accepted fits
            n = len(X)
            dl = 2 * n * np.log(max(res.rms, mdl_sigma0) / mdl_sigma0) \
                + 3 * surf.edf * np.log(n)  # fmt: skip
            if res.max_resid <= tol and (best_dl is None or dl < best_dl):
                best, best_dl = res, dl
            elif best is None or (best_dl is None and res.max_resid < best.max_resid):
                best = res
            elif best_dl is not None and dl > best_dl:
                break  # longer than the best accepted fit: finer grids only add poles
            continue
        if best is None or res.max_resid < best.max_resid:
            best = res
        if res.max_resid <= target_share * tol:
            break
    return best


__all__ = ["FreeformResult", "FreeformSurface", "cut_open", "fit_freeform", "parametrise", "umap"]
