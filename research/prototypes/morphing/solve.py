"""Linear least-squares helpers: ties, truncated SVD, lsmr, artificial displacement samples."""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse.linalg import lsmr

from .nurbs import Patch


def pole_ties(patch: Patch, tol: float = 1e-9) -> np.ndarray:
    """Map ``(nu*nv,)`` pole index to a reduced index.

    Poles that coincide in a closing direction of a closed or periodic surface (seam) and the
    poles of a collapsed row (cone apex, sphere pole) are tied so that they keep moving
    together; otherwise the data would open a seam gap or tear the apex.
    """
    nu, nv = patch.nu, patch.nv
    P, W = patch.poles, patch.weights
    parent = np.arange(nu * nv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # seam: pole i coincides with pole i' for the closure shifts nu-1 (clamped) or nu-p
    for shift in {nu - 1, nu - patch.p}:
        if shift <= 0:
            continue
        for i in range(0, nu - shift):
            if np.abs(P[i] - P[i + shift]).max() < tol and np.abs(W[i] - W[i + shift]).max() < tol:
                for j in range(nv):
                    union(i * nv + j, (i + shift) * nv + j)
    for shift in {nv - 1, nv - patch.q}:
        if shift <= 0:
            continue
        for j in range(0, nv - shift):
            if (
                np.abs(P[:, j] - P[:, j + shift]).max() < tol
                and np.abs(W[:, j] - W[:, j + shift]).max() < tol
            ):
                for i in range(nu):
                    union(i * nv + j, i * nv + j + shift)
    # collapsed rows / columns
    for i in range(nu):
        if nv > 1 and np.ptp(P[i], axis=0).max() < tol:
            for j in range(1, nv):
                union(i * nv, i * nv + j)
    for j in range(nv):
        if nu > 1 and np.ptp(P[:, j], axis=0).max() < tol:
            for i in range(1, nu):
                union(j, i * nv + j)
    roots = np.array([find(a) for a in range(nu * nv)])
    _, red = np.unique(roots, return_inverse=True)
    return red


def tie_matrix(red: np.ndarray) -> sp.csr_array:
    """Selection matrix ``M (n_poles, n_red)``: full pole displacement = M @ reduced."""
    n = len(red)
    return sp.csr_array((np.ones(n), (np.arange(n), red)), shape=(n, int(red.max()) + 1))


def lstsq_tsvd(A: np.ndarray, B: np.ndarray, rcond: float) -> tuple[np.ndarray, dict]:
    """Truncated-SVD least squares ``min |A x - B|`` (no normal equations).

    Singular values below ``rcond * sigma_max`` are dropped (Gaun Eq. 20). For tall systems a
    QR factorisation reduces the SVD to the square factor.
    """
    m, n = A.shape
    if n == 0:
        return np.zeros((0, B.shape[1])), {"rank": 0, "n": 0, "cond": 1.0}
    if m > 2 * n:
        Q, Rm = sla.qr(A, mode="economic")
        B = Q.T @ B
        A = Rm
    Us, s, Vt = sla.svd(A, full_matrices=False)
    keep = s > rcond * s[0]
    x = Vt[keep].T @ ((Us[:, keep].T @ B) / s[keep, None])
    return x, {"rank": int(keep.sum()), "n": n, "cond": float(s[0] / s[keep][-1])}


def lstsq_lsmr(A: sp.csr_array, B: np.ndarray, damp: float) -> tuple[np.ndarray, dict]:
    """Damped sparse least squares by lsmr for each right-hand side column."""
    n = A.shape[1]
    X = np.zeros((n, B.shape[1]))
    its = 0
    for c in range(B.shape[1]):
        r = lsmr(A, B[:, c], damp=damp, atol=1e-13, btol=1e-13, maxiter=20000)
        X[:, c] = r[0]
        its = max(its, int(r[2]))
    return X, {"iterations": its}


def lstsq_normal_sparse(A: sp.csr_array, B: np.ndarray, ridge: float) -> tuple[np.ndarray, dict]:
    """Regularised normal equations ``(A^T A + ridge I) x = A^T B`` by sparse LU.

    Squares the condition number, so it is only used for the joint problem of large models,
    where the smoothing rows make the system well posed (as in Baumgaertner's approach).
    """
    from scipy.sparse.linalg import splu

    AtA = (A.T @ A).tocsc()
    n = AtA.shape[0]
    eps = ridge * AtA.diagonal().mean()
    lu = splu(AtA + eps * sp.identity(n, format="csc"))
    return lu.solve(A.T @ B), {"n": n, "ridge_abs": float(eps)}


def solve_ls(A, B, solver: str, rcond: float, damp: float):
    """Dispatch: ``A`` sparse (m, n)."""
    if solver == "normal":
        x, info = lstsq_normal_sparse(sp.csr_array(A), B, max(damp, 1e-12))
    elif solver == "tsvd":
        x, info = lstsq_tsvd(A.toarray() if sp.issparse(A) else A, B, rcond)
    elif solver == "lsmr":
        x, info = lstsq_lsmr(sp.csr_array(A), B, damp)
    elif solver == "normal":
        pass
    else:
        raise ValueError(solver)
    return x, info


def artificial_samples(
    patch: Patch, uv: np.ndarray, U: np.ndarray, lengths: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Samples for knot cells without data (simplified Gaun Eqs. 39-55).

    The centre of every empty knot cell gets a displacement interpolated linearly over the
    Delaunay triangulation of the real samples in length-scaled (u, v) space, or the nearest
    real sample outside their hull (extrapolation). Gaun interpolates barycentrically over the
    three nearest foot points in 3D; this is the planar-parameter analogue.
    """
    u0, u1 = patch.u_range
    v0, v1 = patch.v_range
    ku = np.unique(
        np.round(patch.uknots[(patch.uknots >= u0 - 1e-12) & (patch.uknots <= u1 + 1e-12)], 14)
    )
    kv = np.unique(
        np.round(patch.vknots[(patch.vknots >= v0 - 1e-12) & (patch.vknots <= v1 + 1e-12)], 14)
    )
    cu = np.clip(np.searchsorted(ku, uv[:, 0], side="right") - 1, 0, len(ku) - 2)
    cv = np.clip(np.searchsorted(kv, uv[:, 1], side="right") - 1, 0, len(kv) - 2)
    occupied = np.zeros((len(ku) - 1, len(kv) - 1), bool)
    occupied[cu, cv] = True
    iu, iv = np.nonzero(~occupied)
    if len(iu) == 0 or len(uv) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3))
    cen = np.c_[0.5 * (ku[iu] + ku[iu + 1]), 0.5 * (kv[iv] + kv[iv + 1])]
    sc = np.array([lengths[0] / (u1 - u0), lengths[1] / (v1 - v0)])
    pts = uv * sc
    near = NearestNDInterpolator(pts, U)
    vals = near(cen * sc)
    if len(uv) >= 4:
        try:
            lin = LinearNDInterpolator(pts, U)(cen * sc)
            good = np.all(np.isfinite(lin), axis=1)
            vals[good] = lin[good]
        except Exception:  # collinear samples
            pass
    return cen, vals


def smoothing_rows(patch: Patch) -> sp.csr_array:
    """Second differences of the control-point displacements along both index directions.

    Rows ``dP[i-1] - 2 dP[i] + dP[i+1]`` (u) and the same in v: a membrane-free bending-like
    penalty on the control net. It is not part of Gaun's method (which only truncates the
    SVD); it makes under-determined faces well posed (cf. Baumgaertner's regularisation).
    """
    nu, nv = patch.nu, patch.nv
    idx = np.arange(nu * nv).reshape(nu, nv)
    rows, cols, vals = [], [], []
    r = 0
    for i in range(1, nu - 1):
        for j in range(nv):
            rows += [r, r, r]
            cols += [idx[i - 1, j], idx[i, j], idx[i + 1, j]]
            vals += [1.0, -2.0, 1.0]
            r += 1
    for i in range(nu):
        for j in range(1, nv - 1):
            rows += [r, r, r]
            cols += [idx[i, j - 1], idx[i, j], idx[i, j + 1]]
            vals += [1.0, -2.0, 1.0]
            r += 1
    return sp.csr_array((vals, (rows, cols)), shape=(r, nu * nv))
