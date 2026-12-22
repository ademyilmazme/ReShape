"""Smallest correction of a pole net that keeps points within given distances (report 39).

``min |R x|^2  subject to  |C_i x - r_i| <= eps_i``: a second-order cone program with one cone per
point. Two weighted least-squares iterations solve it without a cone solver:

- **primal** (``bounded_fit``): least squares with the rows divided by ``eps_i``; the weights of
  the points still outside their distance grow until all are inside. The result is the correction
  that satisfies the constraints, not an approximate one with a penalty left over;
- **lower bound** (``reach``): for any weights ``l_i >= 0`` with sum one,
  ``min_x sum l_i v_i^2 <= min_x max_i v_i^2`` with ``v_i = |C_i x - r_i| / eps_i``. The left side
  is one least-squares solve, and Lawson's update ``l_i <- l_i v_i`` raises it towards the right. A
  bound above one says that *no* choice of the poles reaches the points: the net, not the
  solver, is the limit, and only more degrees of freedom help.

The bound is evaluated in floating point and steers the refinement; it is not evidence for a
validation criterion.

``C`` may be a sparse matrix (a large net: 16 poles act on a point, whatever the net). The weighted
systems are then assembled from the nonzeros and only their factor is dense: one round costs
``16^2 m + n^3 / 3`` operations instead of ``m n^2`` (SimJEB 220, face 210: 50 000 points)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, qr, solve_triangular
from scipy.sparse import issparse

RCOND = 1e-12  # rank cut of the bound's systems (rows already in units of their distance)
PRIMAL_ROUNDS = 10  # weight updates of the primal iteration
STALL = 0.9  # it stops early when a round leaves more than this share of the violation
LAWSON_ROUNDS = 6  # weight updates of the bound
INSIDE = 1.0  # a point is within its distance
AIM = 0.9  # the weights of points beyond this share of their distance grow


@dataclass(frozen=True, slots=True, eq=False)
class BoundedFit:
    x: np.ndarray  # (n, 3)
    violation: float  # max |C_i x - r_i| / eps_i (<= 1: every point is within its distance)
    rounds: int


class Metric:
    """``|R x|^2`` given by its Gram matrix. In ``y = R x`` the size of the correction is ``|y|``
    and every weighted system is the identity plus a semi-definite term, so it factors by
    Cholesky however unequal the distances are."""

    __slots__ = ("L", "gram")

    def __init__(self, gram: np.ndarray) -> None:
        self.gram = gram
        self.L = np.linalg.cholesky(gram)  # gram = L L^T, R = L^T

    def rows(self, C: np.ndarray) -> np.ndarray:
        """``C R^-1``."""
        return solve_triangular(self.L, C.T, lower=True, check_finite=False).T

    def forth(self, b: np.ndarray) -> np.ndarray:
        """``R^-T b``: ``back(forth(b))`` solves ``gram x = b``."""
        return solve_triangular(self.L, b, lower=True, check_finite=False)

    def back(self, y: np.ndarray) -> np.ndarray:
        """``R^-1 y``."""
        return solve_triangular(self.L, y, lower=True, trans="T", check_finite=False)


def _weighted(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``min |M y - b|^2 + |y|^2``. The weights of the rows differ by up to 1e5 and more, so the
    normal equations get one step of refinement; where they are too ill-conditioned to factor,
    orthogonal factorisation (rows sorted by size, columns pivoted) does not square them."""
    G = M.T @ M
    G[np.diag_indices_from(G)] += 1.0
    try:
        F = cho_factor(G, lower=True, check_finite=False)
    except LinAlgError:
        order = np.argsort(-np.linalg.norm(M, axis=1), kind="stable")
        A = np.vstack([M[order], np.eye(M.shape[1])])
        rhs = np.vstack([b[order], np.zeros((M.shape[1], b.shape[1]))])
        Q, T, piv = qr(A, mode="economic", pivoting=True, check_finite=False)
        y = np.empty((M.shape[1], b.shape[1]))
        y[piv] = solve_triangular(T, Q.T @ rhs, check_finite=False)
        return y
    y = cho_solve(F, M.T @ b, check_finite=False)
    return y + cho_solve(F, M.T @ (b - M @ y) - y, check_finite=False)


def _normal(C, w: np.ndarray, r: np.ndarray, gram: np.ndarray) -> np.ndarray:
    """``min |w (C x - r)|^2 + x' gram x`` for a sparse ``C``: normal equations scaled to a unit
    diagonal, with two steps of refinement on the residual of the unsquared rows."""
    A = C.multiply(w[:, None]).tocsr()
    b = w[:, None] * r
    H = (A.T @ A).toarray() + gram
    s = 1.0 / np.sqrt(H.diagonal())
    H *= s[:, None] * s[None]
    H[np.diag_indices_from(H)] += 1e-15 * len(H)  # rounding of the assembled matrix
    F = cho_factor(H, lower=True, overwrite_a=True, check_finite=False)
    x = np.zeros((C.shape[1], r.shape[1]))
    for _ in range(3):
        g = A.T @ (b - A @ x) - gram @ x
        x = x + s[:, None] * cho_solve(F, s[:, None] * g, check_finite=False)
    return x


def bounded_fit(
    C: Any,
    r: np.ndarray,
    eps: np.ndarray,
    metric: Metric,
    rounds: int = PRIMAL_ROUNDS,
    stall: float = STALL,
) -> BoundedFit:
    """The least correction in ``metric`` that brings the points within ``eps`` (module
    docstring), or the best one found before the iteration stalls."""
    x = np.zeros((C.shape[1], r.shape[1]))
    best = BoundedFit(x, float((np.linalg.norm(r, axis=1) / eps).max(initial=0.0)), 0)
    if best.violation <= INSIDE:
        return best
    sparse = issparse(C)
    B = None if sparse else metric.rows(C)
    w = 1.0 / eps
    last = np.inf
    for i in range(rounds):
        if sparse:
            x = _normal(C, w, r, metric.gram)
        else:
            x = metric.back(_weighted(B * w[:, None], w[:, None] * r))
        v = np.linalg.norm(C @ x - r, axis=1) / eps
        worst = float(v.max())
        if worst < best.violation:
            best = BoundedFit(x, worst, i + 1)
        if worst <= INSIDE or worst > stall * last:
            break
        last = worst
        w = w * np.clip(v / AIM, 1.0, 30.0)
    return best


def _least(A, b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``min |s (A x - b)|``."""
    if not issparse(A):
        return np.linalg.lstsq(s * A, s * b, rcond=RCOND)[0]
    M = A.multiply(s).tocsr()
    size = float((M.multiply(M)).sum(axis=0).max())
    return _normal(M, np.ones(len(b)), s * b, 1e-13 * size * np.eye(A.shape[1]))


def reach(C: Any, r: np.ndarray, eps: np.ndarray, rounds: int = LAWSON_ROUNDS) -> float:
    """Lower bound of ``min_x max_i |C_i x - r_i| / eps_i``: above one, no correction of this net
    reaches the points."""
    if not len(r):
        return 0.0
    A = C.multiply(1.0 / eps[:, None]).tocsr() if issparse(C) else C / eps[:, None]
    b = r / eps[:, None]
    lam = np.full(len(r), 1.0 / len(r))
    best = 0.0
    for _ in range(rounds):
        s = np.sqrt(lam)[:, None]
        x = _least(A, b, s)
        v = np.linalg.norm(A @ x - b, axis=1)
        best = max(best, float(np.sqrt(np.sum(lam * v**2))))
        if best > INSIDE or not v.any():
            break
        lam = lam * v
        lam = lam / lam.sum()
    return best


def rank(C: Any, eps: np.ndarray, rcond: float = 1e-8) -> int:
    """Numerical rank of the boundary restriction: the directions of the net that move a point
    of the boundary by a share of its distance."""
    if not C.shape[0] or not C.shape[1]:
        return 0
    if issparse(C):  # squares of the singular values: directions below 1e-7 are not told apart
        A = C.multiply(1.0 / eps[:, None]).tocsr()
        q = np.linalg.eigvalsh((A.T @ A).toarray())
        return int(np.sum(q > max(rcond, 1e-7) ** 2 * q[-1])) if q[-1] > 0 else 0
    s = np.linalg.svd(C / eps[:, None], compute_uv=False)
    return int(np.sum(s > rcond * s[0])) if s[0] > 0 else 0


__all__ = ["BoundedFit", "Metric", "bounded_fit", "rank", "reach"]
