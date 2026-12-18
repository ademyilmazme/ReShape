"""Shared numerics of the Mode 3 morph: pole ties, design rows, artificial samples and the
lexicographic least squares of the edge-first scheme (Gaun et al. 2014, Secs. 2-4).

Gaun solves the edge curves first and then the inner control points with the edge control
points moved to the right-hand side (Eq. 38). On a trimmed B-Rep face an edge is a trimming
curve, not an isoparametric boundary, so "the edge control points" are not a subset of the
unknowns. ``lexlsq`` is the general form of the same priority: the shared-boundary equations
``C x = d`` are solved first in the least-squares sense (truncated SVD), the data rows then
fit the rest in the null space of ``C`` (Gaun's inner problem). On an isoparametric boundary
whose control row the constraints determine, this is exactly Eq. (38). It is the limit of a
penalty weight going to infinity, computed without the weight (the previous joint solve used
soft G0 / G1 penalty rows of weight 10 / 1 and smoothing rows, which left gaps of up to
0.036 mm on SimJEB edges between morphed faces; report 29).

Truncated SVD (Gaun Eq. 20) replaces the normal equations. Tall data blocks are reduced to
their R factor by a chunked QR (``r_factor``), so a face never needs its dense design matrix.
No displacement is ever negated or reversed: the data rows are the given ``U``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from ..geometry.bspline import Patch, distinct_spans, greville

RCOND = 1e-8  # fallback TSVD cut (rows unknown); the data stage uses ``gaun_rcond``
FLT_EPSILON = 2.0**-23  # single-precision machine epsilon (C ``FLT_EPSILON``), Gaun Eq. 20
RCOND_C = 1e-6  # TSVD cut of the shared-boundary stage: a pole whose influence on the boundary
#               is below 1e-6 of the strongest is left to the data stage instead of being
#               driven to a large value to meet the boundary
CLAMP_FLOOR_MM = 1e-3  # least widening of the local affine field's clamp (``local_affine_field``)
QR_CHUNK = 4096  # rows per block of the chunked QR (``r_factor``)


def pole_ties(patch: Patch, tol: float = 1e-9) -> np.ndarray:
    """Reduced index per pole: seam rows that coincide and collapsed rows move together."""
    nu, nv = patch.nu, patch.nv
    P = patch.poles
    parent = np.arange(nu * nv)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if nu > 1 and np.abs(P[0] - P[-1]).max() < tol:
        for j in range(nv):
            union(j, (nu - 1) * nv + j)
    if nv > 1 and np.abs(P[:, 0] - P[:, -1]).max() < tol:
        for i in range(nu):
            union(i * nv, i * nv + nv - 1)
    for i in range(nu):
        if nv > 1 and np.ptp(P[i], axis=0).max() < tol:
            for j in range(1, nv):
                union(i * nv, i * nv + j)
    for j in range(nv):
        if nu > 1 and np.ptp(P[:, j], axis=0).max() < tol:
            for i in range(1, nu):
                union(j, i * nv + j)
    roots = np.array([find(a) for a in range(nu * nv)])
    return np.unique(roots, return_inverse=True)[1].ravel()


def tie_matrix(red: np.ndarray) -> sp.csr_array:
    n = len(red)
    return sp.csr_array((np.ones(n), (np.arange(n), red)), shape=(n, int(red.max()) + 1))


def design(patch: Patch, uv: np.ndarray) -> sp.csr_array:
    rows, cols, (vals,) = patch.design_coo(uv[:, 0], uv[:, 1])
    return sp.csr_array((vals, (rows, cols)), shape=(len(uv), patch.n_poles))


def lengths(patch: Patch) -> tuple[float, float]:
    """Longest control-polygon length along u and along v (mm)."""
    P = patch.poles
    lu = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max() if patch.nu > 1 else 0.0
    lv = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(axis=1).max() if patch.nv > 1 else 0.0
    return float(max(lu, 1e-9)), float(max(lv, 1e-9))


def artificial_samples(
    patch: Patch,
    uv: np.ndarray,
    U: np.ndarray,
    ambient: Callable[[np.ndarray], np.ndarray] | None = None,
):
    """Artificial displacement samples where the face has no data (Gaun Sec. 4, Eqs. 39-55):
    at the Greville points of the poles whose knot cell holds no training node (Gaun puts one
    node at the centre of an empty patch; a patch can hold several free poles at degree >= 2
    or with multiple knots, and the Greville points make each of them determined:
    Schoenberg-Whitney). Values: linear interpolation over the Delaunay triangulation of the
    face's own data in length-scaled (u, v) (Gaun's barycentric interpolation); outside its hull
    the local affine field of the nearest training nodes in 3D (``ambient``, Gaun's
    extrapolation; P5.2, SimJEB 576: copies of the nearest node missed a held-out node by 0.065
    mm), else the nearest sample. A face without any node takes every Greville point from
    ``ambient``. Flagged in the report: they are not data."""
    u0, u1 = patch.u_range
    v0, v1 = patch.v_range
    ku, kv = distinct_spans(patch.uknots, u0, u1), distinct_spans(patch.vknots, v0, v1)
    gu = np.clip(greville(patch.uknots, patch.p), u0, u1)
    gv = np.clip(greville(patch.vknots, patch.q), v0, v1)
    g = np.array(np.meshgrid(gu, gv, indexing="ij")).reshape(2, -1).T
    gcu = np.clip(np.searchsorted(ku, g[:, 0], side="right") - 1, 0, len(ku) - 2)
    gcv = np.clip(np.searchsorted(kv, g[:, 1], side="right") - 1, 0, len(kv) - 2)
    if len(uv) == 0:
        if ambient is None:
            return np.zeros((0, 2)), np.zeros((0, 3))
        cen = np.unique(g, axis=0)
        return cen, ambient(patch.evaluate(cen[:, 0], cen[:, 1]))
    cu = np.clip(np.searchsorted(ku, uv[:, 0], side="right") - 1, 0, len(ku) - 2)
    cv = np.clip(np.searchsorted(kv, uv[:, 1], side="right") - 1, 0, len(kv) - 2)
    occupied = np.zeros((len(ku) - 1, len(kv) - 1), bool)
    occupied[cu, cv] = True
    cen = np.unique(g[~occupied[gcu, gcv]], axis=0)
    if len(cen) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3))
    lu, lv = lengths(patch)
    sc = np.array([lu / max(u1 - u0, 1e-300), lv / max(v1 - v0, 1e-300)])
    pts = uv * sc
    vals = NearestNDInterpolator(pts, U)(cen * sc)
    good = np.zeros(len(cen), bool)
    if len(uv) >= 4:
        try:
            lin = LinearNDInterpolator(pts, U)(cen * sc)
            good = np.all(np.isfinite(lin), axis=1)
            vals[good] = lin[good]
        except Exception:  # noqa: BLE001 - collinear samples (qhull); nearest values stay
            pass
    if ambient is not None and not good.all():
        out = ~good
        vals[out] = ambient(patch.evaluate(cen[out, 0], cen[out, 1]))
    return cen, np.asarray(vals, float).reshape(-1, 3)


def local_affine_field(P: np.ndarray, V: np.ndarray, k: int = 16) -> Callable:
    """``f(Q)``: per query point, the value at ``Q`` of the least-squares affine fit of ``V``
    over the ``k`` nearest points ``P``, centred at their centroid (truncated solve: directions
    in which the neighbours spread less than 1e-3 of their extent carry no gradient, so the
    field is constant off a plane of coplanar neighbours; collinear ones are widened to
    ``4 k``), clamped to the neighbours' value range widened by its own width (at
    least ``CLAMP_FLOOR_MM``) on each
    side: an extrapolation to a pole or cell centre beyond the neighbours stays affine, a wild
    one is bounded (an unclamped first version gave 6680 mm on SimJEB 576). Reproduces an affine
    field exactly where the neighbours span it."""
    from scipy.spatial import cKDTree

    tree = cKDTree(P)
    k = int(min(k, len(P)))
    k_wide = int(min(4 * k, len(P)))

    def f(Q: np.ndarray) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 3)
        if not len(Q):
            return np.zeros((0, 3))
        _, nb = tree.query(Q, k=k)
        nb = np.asarray(nb).reshape(len(Q), k)
        out = np.empty((len(Q), 3))
        for i, q in enumerate(Q):
            idx = nb[i]
            sv = np.linalg.svd(P[idx] - P[idx].mean(axis=0), compute_uv=False)
            if sv[1] < 1e-3 * sv[0] and k_wide > k:  # collinear neighbours (along an edge)
                idx = np.asarray(tree.query(q, k=k_wide)[1]).ravel()
            c = P[idx].mean(axis=0)  # centred: the intercept never mixes with the gradient
            d = P[idx] - c
            scale = max(float(np.abs(d).max()), 1e-12)
            Vn = V[idx]
            g = np.linalg.lstsq(d / scale, Vn - Vn.mean(axis=0), rcond=1e-3)[0]
            val = Vn.mean(axis=0) + ((q - c) / scale) @ g
            lo, hi = Vn.min(axis=0), Vn.max(axis=0)
            w = np.maximum(hi - lo, CLAMP_FLOOR_MM)
            out[i] = np.clip(val, lo - w, hi + w)
        return out

    return f


def gaun_rcond(n_rows: int) -> float:
    """Gaun Eq. (20) truncation relative to ``sigma_1``: ``(s - 1) FLT_EPSILON`` for ``s``
    data rows. (The paper quotes FLT_EPSILON as "about 1e-8", which matches no standard
    epsilon; C's FLT_EPSILON, 2^-23, is used.) It removes the directions a sparse or uneven
    node set cannot determine, which otherwise make the surface oscillate between the nodes
    (a flange cylinder fitted to 0.004 mm at its nodes missed a held-out node by 0.038 mm with
    a 1e-8 cut)."""
    return max(RCOND, (max(int(n_rows), 1) - 1) * FLT_EPSILON)


def lstsq_tsvd(A: np.ndarray, B: np.ndarray, rcond: float = RCOND):
    """Truncated-SVD least squares without normal equations (QR first for tall systems)."""
    m, n = A.shape
    if n == 0:
        return np.zeros((0, B.shape[1])), {"rank": 0, "n": 0}
    if m > 2 * n:
        Q, A = sla.qr(A, mode="economic")
        B = Q.T @ B
    us, s, vt = sla.svd(A, full_matrices=False)
    keep = s > rcond * s[0] if s[0] > 0 else np.zeros_like(s, bool)
    x = vt[keep].T @ ((us[:, keep].T @ B) / s[keep, None])
    cond = float(s[0] / s[keep][-1]) if keep.any() else float("inf")
    return x, {"solver": "tsvd", "rank": int(keep.sum()), "n": n, "cond": cond, "rcond": rcond}


def r_factor(A: sp.csr_array, B: np.ndarray, chunk: int = QR_CHUNK) -> tuple[np.ndarray,
                                                                          np.ndarray]:
    """``(R, Q^T B)`` of a tall sparse ``A`` by a chunked QR (``[R_prev; A_chunk] = Q R``):
    ``min |A x - B|`` equals ``min |R x - Q^T B|`` up to a constant, with memory ``n^2`` instead
    of ``m n``."""
    n = A.shape[1]
    R, QB = np.zeros((0, n)), np.zeros((0, B.shape[1]))
    for i in range(0, A.shape[0], chunk):
        M = np.vstack([R, A[i : i + chunk].toarray()])
        Bm = np.vstack([QB, B[i : i + chunk]])
        if M.shape[0] <= n:
            R, QB = M, Bm
            continue
        q, R = sla.qr(M, mode="economic")
        QB = q.T @ Bm
    return R, QB


def null_split(C: np.ndarray, rcond: float = RCOND_C) -> tuple[np.ndarray, np.ndarray,
                                                              np.ndarray, np.ndarray, int]:
    """SVD pieces of the constraint matrix: ``(U_r, s_r, V_r, N, rank)`` with ``N`` an
    orthonormal basis of the (numerical) null space."""
    m, n = C.shape
    if m == 0:
        return np.zeros((0, 0)), np.zeros(0), np.zeros((n, 0)), np.eye(n), 0
    u, s, vt = sla.svd(C, full_matrices=m < n)
    cut = rcond * s[0] if len(s) and s[0] > 0 else np.inf
    r = int((s > cut).sum())
    return u[:, :r], s[:r], vt[:r].T, vt[r:].T, r


def _levels_and_data(x, N, levels, R, QB, rcond_c, rcond, info):
    """Levels after the first, then the data, in the null space ``N`` (``lexlsq``)."""
    for C, d in levels:
        if not len(C) or not N.shape[1]:
            info["levels"].append({"rows": int(len(C)), "rank": 0})
            continue
        CN = C @ N
        u, sv, vt = sla.svd(CN, full_matrices=CN.shape[0] < CN.shape[1])
        r = int((sv > rcond_c * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
        if r:
            x = x + N @ (vt[:r].T @ ((u[:, :r].T @ (d - C @ x)) / sv[:r, None]))
        N = N @ vt[r:].T
        info["levels"].append({"rows": int(len(C)), "rank": r, "numerical_rank": r})
    info["free"] = int(N.shape[1])
    if N.shape[1] and R.shape[0]:
        y, di = lstsq_tsvd(R @ N, QB - R @ x, rcond)
        x = x + N @ y
        info["data_rank"] = di["rank"]
        info["data_cond"] = di["cond"]
    return x


def lexlsq(levels, R: np.ndarray, QB: np.ndarray, *, disc: float | None = None,
           n_rows: int | None = None, rcond_c: float = RCOND_C,
           rcond: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Edge-first least squares over priority levels ``[(C_1, d_1), (C_2, d_2), ...]``: level 1
    is solved in the least-squares sense by truncated SVD, each next level in the null space
    left by the previous ones, and the data ``min |R x - Q^T B|`` last, in the remaining null
    space (Gaun's inner problem, Eq. 38). ``d_i`` and ``QB`` have one column per coordinate
    (decoupled, Gaun Eq. 17).

    ``disc`` (mm) sets the truncation of level 1 by the discrepancy principle on the *final*
    solution: the smallest number of its singular directions (strongest first) such that every
    point of level 1 is within ``disc`` after the data stage (at most the numerical rank;
    searched from the rank the boundary needs on its own). On a trimmed face the boundary equations reach poles whose basis barely touches the
    trimming curve: spending those near-singular directions on residuals already below the
    tolerance drives such poles to large values (a flange face with bolt holes: 1.4 mm), while
    leaving strong directions to the data lets the nodes pull the boundary off the shared edge.
    Without ``disc`` the cut is ``rcond_c``. The data stage is truncated by Gaun's rule for
    ``n_rows`` data rows (``gaun_rcond``) unless ``rcond`` is given."""
    if rcond is None:
        rcond = gaun_rcond(n_rows) if n_rows else RCOND
    n = R.shape[1]
    ncol = QB.shape[1]
    info: dict[str, Any] = {"n": n}
    if not levels or not len(levels[0][0]):
        info["levels"] = [{"rows": 0, "rank": 0}]
        x = _levels_and_data(np.zeros((n, ncol)), np.eye(n), levels[1:], R, QB, rcond_c, rcond,
                             info)  # fmt: skip
        return x, info
    C1, d1 = levels[0]
    u, sv, vt = sla.svd(C1, full_matrices=C1.shape[0] < C1.shape[1])
    r_max = int((sv > rcond_c * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
    coef = u[:, :r_max].T @ d1

    def solve(r: int) -> tuple[np.ndarray, dict[str, Any], float]:
        inf: dict[str, Any] = {"n": n, "levels": [{"rows": int(len(C1)), "rank": r,
                                                    "numerical_rank": r_max}]}  # fmt: skip
        x0 = vt[:r].T @ (coef[:r] / sv[:r, None]) if r else np.zeros((n, ncol))
        x1 = _levels_and_data(x0, vt[r:].T, levels[1:], R, QB, rcond_c, rcond, inf)
        worst = float(np.linalg.norm(C1 @ x1 - d1, axis=1).max())
        return x1, inf, worst

    if disc is None:
        x, info, _ = solve(r_max)
        return x, info
    # start at the rank the boundary needs on its own (cheap), then step towards the full rank
    # only while the data pull the boundary out of ``disc``: the data agree with the boundary
    # almost everywhere (the edges are fitted to the same nodes), so one or two solves suffice
    res0 = d1.copy()
    r = 0
    if np.linalg.norm(res0, axis=1).max(initial=0.0) > disc:
        for r in range(1, r_max + 1):
            res0 -= np.outer(u[:, r - 1], coef[r - 1])
            if np.linalg.norm(res0, axis=1).max(initial=0.0) <= disc:
                break
    best = solve(r)
    while best[2] > disc and r < r_max:
        r = min(r_max, r + max(1, (r_max - r + 1) // 2))
        best = solve(r)
    best[1]["discrepancy_mm"] = best[2]
    return best[0], best[1]

__all__ = [
    "artificial_samples",
    "design",
    "lengths",
    "lexlsq",
    "gaun_rcond",
    "local_affine_field",
    "lstsq_tsvd",
    "null_split",
    "pole_ties",
    "r_factor",
    "tie_matrix",
]
