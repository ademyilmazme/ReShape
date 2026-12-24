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

from ..geometry.bspline import Patch, greville
from ..geometry.nets import POLE_TIE_MM, PoleTies, design, pole_ties, second_differences
from .large import LARGE, damped_lsq

RCOND = 1e-8  # fallback TSVD cut (rows unknown); the data stage uses ``gaun_rcond``
FLT_EPSILON = 2.0**-23  # single-precision machine epsilon (C ``FLT_EPSILON``), Gaun Eq. 20
RCOND_C = 1e-6  # TSVD cut of the shared-boundary stage: a pole whose influence on the boundary
#               is below 1e-6 of the strongest is left to the data stage instead of being
#               driven to a large value to meet the boundary
CLAMP_FLOOR_MM = 1e-3  # least widening of the local affine field's clamp (``local_affine_field``)
QR_CHUNK = 4096  # rows per block of the chunked QR (``r_factor``)
COVERAGE = 0.5  # a pole is determined by the data if one point sees half its basis peak
PRIOR_ROUNDS = 12  # iterations of the prior (``pole_prior``)
SUPPORT = 1.2  # of the squared distance of the farthest neighbour: where the weights end
CORRECTIONS = 2  # of the values the local field goes through (``local_affine_field``)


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
    """Artificial displacement samples for the poles the face's data do not determine (Gaun
    Sec. 4, Eqs. 39-55): at the Greville point of every pole that no data point sees with at
    least half of its basis function's peak (``COVERAGE``). Gaun puts one node at the centre of
    an empty knot patch; a pole whose patches hold data only at their far edge is just as
    undetermined (a 1-row system is never truncated, its basis value near zero amplifies the
    data), and an empty patch is the extreme case. Values: the local field of the nearest
    training nodes in 3D (``ambient``). Without it (no caller of the package) they are Gaun's
    barycentric interpolation of the face's own data in length-scaled (u, v), and the nearest
    sample outside their hull. That interpolation was used wherever the hull reached until report
    39, but the hull of a trimmed face spans its notches and holes: on an L-shaped face such rows
    were up to 3.5 mm wrong and pulled the surface 0.2 mm off its nodes. Flagged in the report:
    they are not data."""
    u0, u1 = patch.u_range
    v0, v1 = patch.v_range
    gu = np.clip(greville(patch.uknots, patch.p), u0, u1)
    gv = np.clip(greville(patch.vknots, patch.q), v0, v1)
    g = np.array(np.meshgrid(gu, gv, indexing="ij")).reshape(2, -1).T  # pole order i * nv + j
    if len(uv):
        n = patch.n_poles
        peak = design(patch, g).toarray()[np.arange(n), np.arange(n)]
        cover = design(patch, uv).max(axis=0).toarray().ravel()
        g = g[cover < COVERAGE * peak]
    cen = np.unique(g, axis=0)
    if ambient is not None and len(cen):
        return cen, ambient(patch.evaluate(cen[:, 0], cen[:, 1]))
    if not len(cen) or not len(uv):
        return np.zeros((0, 2)), np.zeros((0, 3))
    lu, lv = lengths(patch)
    sc = np.array([lu / max(u1 - u0, 1e-300), lv / max(v1 - v0, 1e-300)])
    pts = uv * sc
    vals = NearestNDInterpolator(pts, U)(cen * sc)
    if len(uv) >= 4:
        try:
            lin = LinearNDInterpolator(pts, U)(cen * sc)
            good = np.all(np.isfinite(lin), axis=1)
            vals[good] = lin[good]
        except Exception:  # noqa: BLE001 - collinear samples (qhull); nearest values stay
            pass
    return cen, np.asarray(vals, float).reshape(-1, 3)


def boundary_poles(patch: Patch, ties: PoleTies, C_red: np.ndarray) -> np.ndarray:
    """The edge control points of a trimmed face (Gaun Eq. 32 generalised): the unknowns
    that some boundary collocation point sees with at least ``COVERAGE`` of the peak of their
    basis function (its largest value at the poles' Greville points)."""
    if not len(C_red):
        return np.zeros(ties.n, bool)
    gu = np.clip(greville(patch.uknots, patch.p), *patch.u_range)
    gv = np.clip(greville(patch.vknots, patch.q), *patch.v_range)
    g = np.array(np.meshgrid(gu, gv, indexing="ij")).reshape(2, -1).T
    peak = (design(patch, g) @ ties.matrix).toarray().max(axis=0)
    return np.abs(C_red).max(axis=0) >= COVERAGE * peak


def local_affine_field(P: np.ndarray, V: np.ndarray, k: int = 16) -> Callable:
    """``f(Q)``: per query point, the value at ``Q`` of the weighted least-squares affine fit over
    the ``k`` nearest points ``P``. The weights fall to nearly zero at the farthest of them, so the
    field stays smooth where the neighbours change. One such fit flattens every wave: with equal
    weights, until report 39, it was up to 0.57 mm off at the points themselves for a wave of 3 mm
    over 20 of their spacings. The fits therefore go through corrected values ``W``
    (``W += V - f(P)``, ``CORRECTIONS`` times): between the points of three waves the error fell
    from 0.19, 0.088 and 0.0053 mm RMS to 0.022, 0.011 and 0.0007 mm. Directions in which the
    neighbours spread less than 1e-3 of their extent carry no gradient, so the field is constant
    off a plane of coplanar neighbours; collinear ones are widened to ``4 k``. The value is clamped
    to the neighbours' range widened by its own width (at least ``CLAMP_FLOOR_MM``) on each side: an
    extrapolation to a pole or cell centre beyond the neighbours stays affine, a wild one is bounded
    (an unclamped first version gave 6680 mm on SimJEB 576). Reproduces an affine field exactly
    where the neighbours span it.

    ``f.gradient(Q)`` ``(m, 3, 3)``: the slope of these fits, ``d f_i / d x_j``."""
    from scipy.spatial import cKDTree

    tree = cKDTree(P)
    k = int(min(k, len(P)))
    k_wide = int(min(4 * k, len(P)))

    def stencil(Q: np.ndarray, n: int, slope: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per point its ``n`` neighbours, what each value counts (for the ``slope`` of the fit:
        in each direction), and if they are collinear."""
        r, near = tree.query(Q, k=n)
        r2, near = np.asarray(r).reshape(len(Q), n) ** 2, np.asarray(near).reshape(len(Q), n)
        w = (1.0 - r2 / np.maximum(SUPPORT * r2[:, -1:], 1e-300)) ** 2
        w /= w.sum(axis=1, keepdims=True)
        c = np.einsum("mn,mni->mi", w, P[near])  # centred: no intercept mixes with the gradient
        d = P[near] - c[:, None]
        scale = np.maximum(np.abs(d).max(axis=(1, 2)), 1e-12)[:, None]
        d /= scale[:, None]
        wd = w[:, :, None] * d
        lam, E = np.linalg.eigh(np.swapaxes(wd, 1, 2) @ d)
        inv = np.where(lam > 1e-6 * lam[:, -1:], 1.0 / np.maximum(lam, 1e-300), 0.0)
        if slope:
            a = (wd @ E) @ (np.swapaxes(E, 1, 2) * (inv / scale)[:, :, None])
        else:
            a = w + np.einsum("mnj,mij,mi,mj->mn", wd @ E, E, (Q - c) / scale, inv, optimize=True)
        return near, a, lam[:, 1] < 1e-6 * lam[:, 2]

    def stencils(Q: np.ndarray, slope: bool = False
                 ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:  # fmt: skip
        """``(rows, neighbours, weights)``, with ``k_wide`` neighbours where ``k`` are collinear."""
        near, a, flat = stencil(Q, k, slope)
        if k_wide == k or not flat.any():  # else neighbours along an edge
            return [(np.arange(len(Q)), near, a)]
        rest, line = np.flatnonzero(~flat), np.flatnonzero(flat)
        return [(rest, near[rest], a[rest]), (line, *stencil(Q[line], k_wide, slope)[:2])]

    def values(parts: list, W: np.ndarray) -> np.ndarray:
        out = np.zeros((sum(len(rows) for rows, *_ in parts), 3))
        for rows, near, a in parts:
            Vn = V[near]
            lo, hi = Vn.min(axis=1), Vn.max(axis=1)
            w = np.maximum(hi - lo, CLAMP_FLOOR_MM)
            out[rows] = np.clip(np.einsum("mn,mnk->mk", a, W[near]), lo - w, hi + w)
        return out

    W = V = np.asarray(V, float)
    at_points = stencils(P)
    for _ in range(CORRECTIONS):
        W = W + (V - values(at_points, W))
    del at_points

    def f(Q: np.ndarray) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 3)
        return values(stencils(Q), W) if len(Q) else np.zeros((0, 3))

    def gradient(Q: np.ndarray) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 3)
        out = np.zeros((len(Q), 3, 3))
        for rows, near, b in stencils(Q, True) if len(Q) else ():
            out[rows] = np.einsum("mnj,mni->mij", b, W[near])
        return out

    f.gradient = gradient  # type: ignore[attr-defined]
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


def _data_stage(A: np.ndarray, B: np.ndarray, rcond: float, n_rows: int | None,
                data_disc: float | None) -> tuple[np.ndarray, dict[str, Any]]:
    """Truncated SVD of the data stage. With ``data_disc`` the rank is the smallest whose RMS
    residual over the ``n_rows`` data rows is within ``data_disc`` (Morozov's discrepancy
    principle), never above the truncation rule's rank: directions the data barely determine
    are spent only if the fit needs them (SimJEB 121, an edge with 2 nodes and 4 artificial
    samples on 5 free poles, condition 7e5: Gaun's (s - 1) FLT_EPSILON with s = 6 cuts nothing
    and the poles moved by 1.2 m)."""
    m, n = A.shape
    if n == 0:
        return np.zeros((0, B.shape[1])), {"rank": 0, "n": 0, "cond": 1.0}
    if data_disc is None or not n_rows:
        return lstsq_tsvd(A, B, rcond)
    if m > 2 * n:
        Q, A = sla.qr(A, mode="economic")
        B = Q.T @ B
    us, sv, vt = sla.svd(A, full_matrices=False)
    r_max = int((sv > rcond * sv[0]).sum()) if sv[0] > 0 else 0
    coef = us[:, :r_max].T @ B
    left = float((B**2).sum())
    budget = n_rows * data_disc**2
    r = 0
    while r < r_max and left > budget:
        left -= float((coef[r] ** 2).sum())
        r += 1
    x = vt[:r].T @ (coef[:r] / sv[:r, None])
    cond = float(sv[0] / sv[r - 1]) if r else 1.0
    return x, {"solver": "tsvd_discrepancy", "rank": r, "numerical_rank": r_max, "n": n,
               "cond": cond, "rcond": rcond}  # fmt: skip


def _levels_and_data(x, N, levels, R, QB, rcond_c, rcond, info, n_rows=None, data_disc=None):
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
        y, di = _data_stage(R @ N, QB - R @ x, rcond, n_rows, data_disc)
        x = x + N @ y
        info["data_rank"] = di["rank"]
        info["data_cond"] = di["cond"]
    return x


def lexlsq(levels, R: np.ndarray, QB: np.ndarray, *, cols1: np.ndarray | None = None,
           n_rows: int | None = None, rcond_c: float = RCOND_C, rcond: float | None = None,
           data_disc: float | None = None,
           prior: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Edge-first least squares over priority levels ``[(C_1, d_1), (C_2, d_2), ...]``: level 1
    is solved in the least-squares sense by truncated SVD, each next level in the null space
    left by the previous ones, and the data ``min |R x - Q^T B|`` last, in the remaining null
    space (Gaun's inner problem, Eq. 38). ``d_i`` and ``QB`` have one column per coordinate
    (decoupled, Gaun Eq. 17).

    ``cols1`` (bool per unknown) restricts level 1 to the unknowns it determines: Gaun solves
    the edge control points from the edges and moves them to the right-hand side of the inner
    problem (Eqs. 32-38). On a trimmed face "the edge control points" are the poles the
    boundary sees (``boundary_poles``); a pole that barely touches the boundary is left to the
    data, so the boundary never drives it to a large value through a near-singular direction
    (SimJEB 9 face 215: interior poles moved by 1 m). The data stage is truncated by Gaun's
    rule for ``n_rows`` data rows (``gaun_rcond``) unless ``rcond`` is given, and with
    ``data_disc`` by the discrepancy principle within that rank (``_data_stage``).

    ``prior`` (n x ncol): the solution is ``prior + correction``; a direction neither the
    boundary nor the data determine keeps the prior instead of the truncated SVD's zero (Gaun
    Sec. 4's interpolated displacements, taken at the poles: ``pole_prior``). A pole with zero
    displacement next to a boundary that moves drags the boundary back."""
    if rcond is None:
        rcond = gaun_rcond(n_rows) if n_rows else RCOND
    n = R.shape[1]
    ncol = QB.shape[1]
    info: dict[str, Any] = {"n": n, "levels": []}
    x0 = np.zeros((n, ncol)) if prior is None else np.asarray(prior, float)
    if prior is not None:
        levels = [(lv[0], lv[1] - lv[0] @ x0, *lv[2:]) for lv in levels]
        QB = QB - R @ x0
    x = np.zeros((n, ncol))
    N = np.eye(n)
    if levels and len(levels[0][0]) and cols1 is not None and not np.all(cols1):
        C1, d1 = levels[0]
        b, i = np.flatnonzero(cols1), np.flatnonzero(~cols1)
        if len(b):
            u, sv, vt = sla.svd(C1[:, b], full_matrices=len(C1) < len(b))
            r = int((sv > rcond_c * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
            x[b] = vt[:r].T @ ((u[:, :r].T @ d1) / sv[:r, None])
            Nb = np.zeros((n, len(b) - r))
            Nb[b] = vt[r:].T
        else:
            r, Nb = 0, np.zeros((n, 0))
        Ni = np.zeros((n, len(i)))
        Ni[i, np.arange(len(i))] = 1.0
        N = np.hstack([Nb, Ni])
        info["levels"].append({"rows": int(len(C1)), "rank": r, "boundary_poles": int(len(b))})
        levels = levels[1:]
    x = _levels_and_data(x, N, levels, R, QB, rcond_c, rcond, info, n_rows, data_disc)
    return x0 + x, info


def lsqi(A, B, C, d, *, prior, fit_sigma: float, bnd_disc: float, n_rows: int,
         lam_max: float = 1e12, S=None, fit_lim: float | None = None,
         n_fit: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
    """Least squares with an inequality constraint (Golub and Van Loan, LSQI) for a trimmed
    face: the data ``A x ~ B`` fitted
    subject to every boundary collocation point ``|C x - d|_j <= bnd_disc``. Solved through the
    Lagrangian: ``min |A x - B|^2 / sigma^2 + lam |C x - d|^2`` with the
    multiplier ``lam`` raised (x10) until the constraint holds, up to ``lam_max`` (the
    lexicographic limit: boundary first). An untrimmed boundary whose pole row the boundary
    determines is met exactly in that limit (Gaun Eq. 38); on a trimming curve the boundary
    fixes only the surface's trace along it, which no choice of "edge control points" captures
    (SimJEB 9 face 215, 279). Directions nothing determines keep ``prior`` (corrections are
    solved). ``S`` (second differences of the poles): the corrections are asked to be smooth
    with the same sigma as the data, so a second difference of the correction as large as the
    fitting budget costs as much as a data residual of that size. Gaun has no such term: his
    faces carry 3-10 nodes per control point; SimJEB faces may carry 7 nodes in all, and their
    surfaces oscillated between them (22 face 673: 0.005 mm at the nodes, 0.69 mm at held-out
    ones). Dense data override it. Truncation: Gaun's rule for the stacked rows.

    When no multiplier meets the constraint (the face's net cannot follow the boundary within
    ``bnd_disc``), the lexicographic limit spends every pole on a boundary it misses anyway and
    leaves the data to whatever remains (SimJEB 148 face 306 at 0.05 mm: a 3 x 3 net, data
    misfit 0.77 mm at the cap against 0.048 mm at 0.10 mm, and a larger boundary residual
    between the collocation points). Then, given ``fit_lim`` and the ``n_fit`` data rows (the
    first rows of ``A``), the multiplier tried whose worst error in units of its budget,
    ``max(max_i |A_i x - B_i| / fit_lim, boundary / bnd_disc)``, is smallest is returned: the
    measure ``faces.solve_face`` judges a face by (the data residual at fixed (u, v) bounds
    Eq. 21 from above). Every budget scales with the target and so does every multiplier
    (``lam sigma^2`` is the same at each rung), so on the same net a tighter target tries the
    same solutions as a looser one, the one the looser target keeps included."""
    n = C.shape[1] if len(C) else A.shape[1]
    x0 = np.zeros((n, 3)) if prior is None else np.asarray(prior, float)
    A_fit = sp.csr_array(A)[:n_fit] if fit_lim and n_fit else None
    B_fit = B[:n_fit] if A_fit is not None else None
    if S is not None and S.shape[0]:  # smooth corrections to the prior (sparse data)
        A = sp.vstack([sp.csr_array(A), sp.csr_array(S)], format="csr")
        B = np.vstack([B, S @ x0])
    Ad = sp.csr_array(A) / fit_sigma
    Bd = (B - A @ x0) / fit_sigma
    dd = d - (C @ x0 if len(C) else np.zeros((0, 3)))
    rc = gaun_rcond(n_rows + len(C))
    lam = 1.0 / bnd_disc**2  # the boundary budget as the boundary's sigma
    steps = []
    # the multiplier-independent rows are reduced once and so are the boundary rows; a rung stacks
    # the two triangles: [R0; sqrt(lam) Rc] has the singular values and the least-squares solution
    # of [Ad; sqrt(lam) C] (orthogonal invariance)
    # (a large net keeps its sparse rows: ``morph.large``)
    big, Cs = n >= LARGE, sp.csr_array(C)
    none = np.zeros((0, n)), np.zeros((0, 3))
    R0, QB0 = (Ad, Bd) if big else r_factor(Ad, Bd) if A.shape[0] else none
    Rc, QBc = r_factor(Cs, dd) if len(C) and not big else none
    while True:
        s = np.sqrt(lam)
        if big:
            dx, di = damped_lsq([(R0, QB0), (s * Cs, s * dd)], rc), {"rank": n, "cond": 1.0 / rc}
        else:
            R, QB = r_factor(sp.csr_array(np.vstack([R0, s * Rc])), np.vstack([QB0, s * QBc]))
            dx, di = lstsq_tsvd(R, QB, rc)
        worst = float(np.linalg.norm(C @ dx - dd, axis=1).max()) if len(C) else 0.0
        steps.append((lam, dx, di, worst))
        if worst <= bnd_disc or lam >= lam_max:
            break
        lam *= 10.0
    extra: dict[str, Any] = {}
    if worst > bnd_disc and A_fit is not None and len(steps) > 1:

        def score(step) -> float:
            fit = float(np.linalg.norm(A_fit @ (x0 + step[1]) - B_fit, axis=1).max())
            return max(fit / fit_lim, step[3] / bnd_disc)

        best = min(steps, key=score)
        extra = {"boundary_infeasible": True, "multiplier_cap_score": score(steps[-1]),
                 "selected_score": score(best)}  # fmt: skip
        lam, dx, di, worst = best
    return x0 + dx, {"n": n, "multiplier": lam, "rounds": len(steps), "boundary_max_mm": worst,
                     "rank": di["rank"], "cond": di["cond"], **extra,
                     "R": R0 * fit_sigma}  # fmt: skip

def pole_prior(points: np.ndarray, B, ambient, ties: PoleTies) -> np.ndarray | None:
    """Prior displacements of the unknown poles (``ties``): the local affine field of the training
    nodes, as a spline on the same net. ``points``: the nominal points at the poles' Greville
    parameters, ``B``: the (rational) basis there, one row per pole.

    A linear map of the poles maps the curve or surface exactly, but the poles of an arc lie off
    it, and what the field does at the points is not what it does at the poles: taken for the
    poles directly (until report 39), a quarter circle turned by 0.7 degrees missed its nodes by
    0.018 mm. The spline has to take the field's values at the points. Solving for that amplifies
    the differences between neighbouring points by up to ``2^p`` on a net of degree ``p``. The
    iteration ``x += F - B x`` (``B`` is positive and its rows sum to 1) reaches the smooth part
    of the field first, and amplifies nothing more than ``PRIOR_ROUNDS`` times. What it leaves of
    the linear map of an arc of 90 degrees is 0.002 of the move, of one of 120 degrees 0.008 (the
    weights of its poles differ by 2), and it is only where the solve starts from."""
    if ambient is None:
        return None
    F = ambient(points)
    x = ties.reduce(F)
    for _ in range(PRIOR_ROUNDS):
        x += ties.reduce(F - B @ (ties.matrix @ x))
    return x


__all__ = [
    "POLE_TIE_MM",
    "artificial_samples",
    "boundary_poles",
    "design",
    "lengths",
    "lexlsq",
    "gaun_rcond",
    "local_affine_field",
    "lsqi",
    "lstsq_tsvd",
    "pole_prior",
    "pole_ties",
    "r_factor",
    "second_differences",
]
