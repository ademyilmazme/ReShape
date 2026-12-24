"""Small correction of a pole net that keeps points within given distances (report 39).

``min |R x|^2  subject to  |C_i x - r_i| <= eps_i``: a second-order cone program with one cone per
point. Three weighted least-squares iterations treat it without a cone solver:

- **primal** (``bounded_fit``): least squares with the rows divided by ``eps_i``; the weights of
  the points still outside their distance grow until all are inside. The result satisfies the
  constraints, with no penalty left over. It is not the minimiser: a point that the least
  correction would leave alone keeps its first weight and is drawn towards its target. Measured on
  14 problems the cost is 2.3 times the least one in the median, 1.1 to 1.4 times where the
  prediction misses by several distances. The bound of the next paragraph holds in every round: it
  tells when a correction that meets all distances would cost more than ``most``, and there the
  iteration ends;
- **least change** (``lessen``): at the minimiser ``gram x + sum l_i C_i' (C_i x - r_i) = 0`` with
  ``l_i >= 0``, zero for every point inside its distance: it is the weighted solution whose
  weights have died out there. ``l_i <- l_i v_i^2`` (``v_i^4`` outside, where it is slow), from the
  weights the first iteration ends with, lets them and raises the others until ``v_i = 1``. An
  iterate is outside by a little; the segment to it from the best point inside holds a cheaper
  one that is inside (the set is convex), so every round ends with a correction that meets all
  constraints. The value ``x' gram x + sum l_i (|C_i x - r_i|^2 - eps_i^2)`` of the weighted
  solution is a lower bound of the least cost (weak duality) and ends the iteration;
- **lower bound** (``reach``): for any weights ``l_i >= 0`` with sum one,
  ``min_x sum l_i v_i^2 <= min_x max_i v_i^2`` with ``v_i = |C_i x - r_i| / eps_i``. The left side
  is one least-squares solve, and Lawson's update ``l_i <- l_i v_i`` raises it towards the right. A
  bound above one says that *no* choice of the poles reaches the points: the net, not the
  solver, is the limit, and only more degrees of freedom help. The factors of a large net need a
  ridge ``p``, and the solution is that of ``sum l_i v_i^2 + p |x|^2``. Less ``p X^2`` this least
  value is a bound for every ``x`` with ``|x| <= X``: for all corrections that move the poles by
  less than ``WAY`` times the largest gap in the mean.

The bound is evaluated in floating point and steers the refinement; it is not evidence for a
validation criterion.

``C`` may be a sparse matrix (a large net: 16 poles act on a point, whatever the net). The weighted
systems are then assembled from the nonzeros and factored inside their band, in the order of the
poles that makes it narrow: about four rows of the net. A round costs ``16^2 m + n b^2`` operations
for a band ``b`` instead of ``m n^2`` (SimJEB 220, face 210: 50 000 points; Fusion 116576: half of
the assembly was the ``n^3 / 3`` of dense factors). From one round of the primal iteration to the
next three to thirteen points in a hundred get a new weight, a larger one: the matrix of the round
before is kept and what these points add to it is added (``_Weighted``)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.linalg import (
    LinAlgError,
    cho_factor,
    cho_solve,
    cho_solve_banded,
    cholesky_banded,
    qr,
    solve_triangular,
)
from scipy.sparse import csr_matrix, identity, issparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

RCOND = 1e-12  # rank cut of the bound's systems (rows already in units of their distance)
PRIMAL_ROUNDS = 10  # weight updates of the primal iteration
PATIENCE = 6  # it stops early after this many rounds in a row that find nothing better: the
# largest violation rises now and then on its way down
LAWSON_ROUNDS = 6  # weight updates of the bound
RIDGE = 1e-13  # ... of its systems on a large net, as a share of their largest entry
WAY = 10.0  # ... which holds for corrections up to this size (in largest gaps)
INSIDE = 1.0  # a point is within its distance
ROUNDING = 1e-7  # a point moved up to its distance stays inside by this share
AIM = 0.9  # the weights of points beyond this share of their distance grow
LEAST_ROUNDS = 8  # weight updates towards the least change ...
LEAST_GAP = 0.1  # ... which end this close above its lower bound (share of the cost)
REFINEMENTS = 2  # steps on the residual of the unsquared equations, unless the first ...
SETTLED = 1e-6  # ... changes less than this share: the next would change its square


@dataclass(frozen=True, slots=True, eq=False)
class BoundedFit:
    x: np.ndarray  # (n, 3)
    violation: float  # max |C_i x - r_i| / eps_i (<= 1: every point is within its distance)
    rounds: int  # until ``x`` was found
    w: np.ndarray  # the weights ``x`` was found with; where a point is outside, those to go on with
    stuck: bool = False  # going on would not help


class Metric:
    """``|R x|^2`` given by its Gram matrix, dense or sparse as the equations are. In ``y = R x``
    the size of the correction is ``|y|`` and every weighted system of dense rows is the identity
    plus a semi-definite term, so it factors by Cholesky however unequal the distances are."""

    __slots__ = ("_L", "gram")

    def __init__(self, gram: Any) -> None:
        self.gram = gram
        self._L: np.ndarray | None = None

    @property
    def L(self) -> np.ndarray:
        """``gram = L L^T``, ``R = L^T``."""
        if self._L is None:
            self._L = np.linalg.cholesky(self.gram.toarray() if issparse(self.gram) else self.gram)
        return self._L

    def solve(self, b: np.ndarray) -> np.ndarray:
        """``x`` with ``gram x = b``."""
        if issparse(self.gram):
            band = _Band(self.gram)
            return band.factor(band.lower(self.gram))(b)
        return self.back(solve_triangular(self.L, b, lower=True, check_finite=False))

    def cost(self, x: np.ndarray) -> float:
        """``|R x|^2``."""
        return float(np.sum(x * (self.gram @ x)))

    def rows(self, C: np.ndarray) -> np.ndarray:
        """``C R^-1``."""
        return solve_triangular(self.L, C.T, lower=True, check_finite=False).T

    def back(self, y: np.ndarray) -> np.ndarray:
        """``R^-1 y``."""
        return solve_triangular(self.L, y, lower=True, trans="T", check_finite=False)


class _Band:
    """Symmetric matrices with the nonzeros of ``pattern``, kept inside their band: the unknowns
    in the order that puts these close to the diagonal."""

    def __init__(self, pattern) -> None:
        self.order = reverse_cuthill_mckee(pattern.tocsr(), symmetric_mode=True)
        self.place = np.empty_like(self.order)
        self.place[self.order] = np.arange(len(self.order))
        at = pattern.tocoo()
        self.width = int((self.place[at.row] - self.place[at.col]).max()) + 1

    def lower(self, H) -> np.ndarray:
        """The lower triangle of ``H``, one diagonal in a row."""
        H = H.tocoo()
        i, j = self.place[H.row], self.place[H.col]
        low = i >= j
        band = np.zeros((self.width, H.shape[0]))
        band[(i - j)[low], j[low]] = H.data[low]
        return band

    def factor(self, band: np.ndarray):
        """``b -> x`` with ``H x = b``, up to the rounding of the matrix."""
        F = band.copy()
        F[0] *= 1.0 + 1e-15 * len(self.order)
        F = cholesky_banded(F, lower=True, overwrite_ab=True, check_finite=False)

        def solve(b: np.ndarray) -> np.ndarray:
            x = np.empty_like(b)
            x[self.order] = cho_solve_banded((F, True), b[self.order], overwrite_b=True,
                                             check_finite=False)  # fmt: skip
            return x

        return solve


def _squares(C, w2: np.ndarray):
    """``C' diag(w2) C`` of sparse rows."""
    A = csr_matrix((C.data * np.repeat(w2, np.diff(C.indptr)), C.indices, C.indptr), shape=C.shape)
    return C.T @ A


def _refined(solve, C, w2: np.ndarray, r: np.ndarray, gram=None) -> tuple[np.ndarray, np.ndarray]:
    """``x`` with the least ``|w (C x - r)|^2 + x' gram x`` and ``C x - r`` there. ``solve``: with
    the factors of the normal equations (``gram``: the identity where there is none). Weights
    differ by 1e5 and more, so steps of refinement follow on the unsquared rows."""
    w2 = w2[:, None]
    x = solve(C.T @ (w2 * r))
    miss = C @ x - r
    for _ in range(REFINEMENTS):
        dx = solve(-(C.T @ (w2 * miss)) - (x if gram is None else gram @ x))
        x = x + dx
        miss = C @ x - r
        if np.abs(dx).max() <= SETTLED * np.abs(x).max():
            break
    return x, miss


def _orthogonal(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``min |M y - b|^2 + |y|^2`` without squares (rows sorted by size, columns pivoted)."""
    order = np.argsort(-np.linalg.norm(M, axis=1), kind="stable")
    A = np.vstack([M[order], np.eye(M.shape[1])])
    rhs = np.vstack([b[order], np.zeros((M.shape[1], b.shape[1]))])
    Q, T, piv = qr(A, mode="economic", pivoting=True, check_finite=False)
    y = np.empty((M.shape[1], b.shape[1]))
    y[piv] = solve_triangular(T, Q.T @ rhs, check_finite=False)
    return y


class _Weighted:
    """``w -> (x, C x - r)`` with the least ``|w (C x - r)|^2 + x' gram x``, for one set of weights
    after the other. While weights only grow, what has grown is added to the normal matrix of the
    call before; it is summed anew where one has fallen, so that nothing cancels."""

    def __init__(self, C, r: np.ndarray, metric: Metric) -> None:
        self.r, self.metric = r, metric
        self.band = self.gram = None
        self.w2 = self.H = np.zeros(0)
        if issparse(C):
            self.C, self.gram = C.tocsr(), csr_matrix(metric.gram)
            self.band = _Band(self.C.T @ self.C + self.gram)
        else:
            self.C = metric.rows(C)

    def _assemble(self, w2: np.ndarray) -> None:
        if len(self.H) and (w2 >= self.w2).all():
            rows = np.flatnonzero(w2 > self.w2)
            C, by = self.C[rows], w2[rows] - self.w2[rows]
        else:
            C, by = self.C, w2
            self.H = np.eye(C.shape[1]) if self.band is None else self.band.lower(self.gram)
        if self.band is None:
            C = C * np.sqrt(by)[:, None]
            self.H += C.T @ C
        else:
            self.H += self.band.lower(_squares(C, by))
        self.w2 = w2

    def __call__(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._assemble(w * w)
        if self.band is not None:
            return _refined(self.band.factor(self.H), self.C, self.w2, self.r, self.gram)
        try:
            F = cho_factor(self.H, lower=True, check_finite=False)
        except LinAlgError:
            y = _orthogonal(self.C * w[:, None], w[:, None] * self.r)
            return self.metric.back(y), self.C @ y - self.r
        y, miss = _refined(lambda b: cho_solve((F[0], True), b, check_finite=False),
                           self.C, self.w2, self.r)  # fmt: skip
        return self.metric.back(y), miss


def bounded_fit(
    C: Any,
    r: np.ndarray,
    eps: np.ndarray,
    metric: Metric,
    rounds: int = PRIMAL_ROUNDS,
    w: np.ndarray | None = None,
    most: float = np.inf,
) -> BoundedFit:
    """A small correction in ``metric`` that brings the points within ``eps`` (module docstring),
    or the best one found when the iteration no longer finds a better one, or when every one that
    does would cost more than ``most``. ``w``: weights to start from."""
    w = 1.0 / eps if w is None else w
    x = np.zeros((C.shape[1], r.shape[1]))
    best = BoundedFit(x, float((np.linalg.norm(r, axis=1) / eps).max(initial=0.0)), 0, w)
    if best.violation <= INSIDE:
        return best
    solve, stuck = _Weighted(C, r, metric), False
    for i in range(rounds):
        x, miss = solve(w)
        v = np.linalg.norm(miss, axis=1) / eps
        worst = float(v.max())
        if worst < best.violation:
            best = BoundedFit(x, worst, i + 1, w)
        if worst <= INSIDE:
            return best
        least = metric.cost(x) + float(np.sum((w * eps) ** 2 * (v**2 - 1.0)))
        w = w * np.clip(v / AIM, 1.0, 30.0)
        if stuck := i + 1 - best.rounds >= PATIENCE or least > most:
            break
    return replace(best, w=w, stuck=stuck)


def _towards(a: np.ndarray, b: np.ndarray) -> float:
    """The largest share of the way from ``a``, whose rows are shorter than one, to ``b`` on
    which they all are."""
    d = b - a
    qa, qb = np.einsum("ij,ij->i", d, d), np.einsum("ij,ij->i", a, d)
    qc = np.minimum(np.einsum("ij,ij->i", a, a) - (INSIDE - ROUNDING) ** 2, 0.0)
    out = qa + 2.0 * qb + qc > 0.0
    if not out.any():
        return 1.0
    qa, qb, qc = qa[out], qb[out], qc[out]
    root = np.sqrt(qb**2 - qa * qc)  # (the form of the solution that does not cancel)
    up = qb > 0.0
    return float(np.min(np.where(up, -qc, root - qb) / np.where(up, qb + root, qa)))


def lessen(C: Any, r: np.ndarray, eps: np.ndarray, metric: Metric, x: np.ndarray, w: np.ndarray,
           rounds: int = LEAST_ROUNDS) -> np.ndarray:  # fmt: skip
    """``x``, which meets every constraint, brought closer to the least correction that does
    (module docstring): the result meets them all and costs no more. ``w``: the weights ``x`` was
    found with (zero is allowed: a point that had no say)."""
    solve, a, cost = _Weighted(C, r, metric), (C @ x - r) / eps[:, None], metric.cost
    least, lower = cost(x), 0.0
    w = np.maximum(w, 1e-3 / eps)
    for i in range(rounds + 1):
        y, miss = solve(w) if i else (np.zeros_like(x), -r)  # (no correction is the cheapest)
        b = miss / eps[:, None]
        share = _towards(a, b)
        near = x + share * (y - x)
        if (c := cost(near)) < least:
            x, a, least = near, a + share * (b - a), c
        if i:
            v = np.linalg.norm(b, axis=1)
            lower = max(lower, cost(y) + float(np.sum((w * eps) ** 2 * (v**2 - 1.0))))
            w = w * np.clip(np.where(v > INSIDE, v * v, v), 1e-3, 30.0)
        if least - lower <= LEAST_GAP * least:
            break
    return x


def _least(A, b: np.ndarray, lam: np.ndarray, band: _Band | None, size: float):
    """``A x - b`` with the least ``sum lam_i |A_i x - b_i|^2``, and a value that this sum does not
    fall below (with a ``band``: for no ``x`` with ``|x| <= size``)."""
    if band is None:
        s = np.sqrt(lam)[:, None]
        miss = A @ np.linalg.lstsq(s * A, s * b, rcond=RCOND)[0] - b
        return miss, float(lam @ np.sum(miss**2, axis=1))
    H = band.lower(_squares(A, lam))
    ridge = RIDGE * H[0].max()
    H[0] += ridge
    x, miss = _refined(band.factor(H), A, lam, b, ridge * identity(A.shape[1], format="csr"))
    return miss, float(lam @ np.sum(miss**2, axis=1) + ridge * (np.sum(x * x) - size**2))


def _touched(C):
    """The columns of ``C`` that are not empty: the poles that move any of its points."""
    return C.tocsr()[:, np.unique(C.tocsr().indices)] if issparse(C) else C


def reach(C: Any, r: np.ndarray, eps: np.ndarray, rounds: int = LAWSON_ROUNDS) -> float:
    """Lower bound of ``min_x max_i |C_i x - r_i| / eps_i``: above one, no correction of this net
    reaches the points (module docstring)."""
    if not len(r):
        return 0.0
    C = _touched(C)
    A = C.multiply(1.0 / eps[:, None]).tocsr() if issparse(C) else C / eps[:, None]
    band = _Band(A.T @ A) if issparse(C) else None
    b = r / eps[:, None]
    lam = np.full(len(r), 1.0 / len(r))
    best, size = 0.0, WAY * np.sqrt(C.shape[1]) * float(np.linalg.norm(r, axis=1).max())
    for _ in range(rounds):
        miss, value = _least(A, b, lam, band, size)
        v = np.linalg.norm(miss, axis=1)
        best = max(best, float(np.sqrt(max(value, 0.0))))
        if best > INSIDE or not v.any():
            break
        lam = lam * v
        lam = lam / lam.sum()
    return best


def rank(C: Any, eps: np.ndarray, rcond: float = 1e-8) -> int:
    """Numerical rank of the boundary restriction: the directions of the net that move a point
    of the boundary by a share of its distance."""
    C = _touched(C)
    if not C.shape[0] or not C.shape[1]:
        return 0
    if issparse(C):  # squares of the singular values: directions below 1e-7 are not told apart
        A = C.multiply(1.0 / eps[:, None]).tocsr()
        q = np.linalg.eigvalsh((A.T @ A).toarray())
        return int(np.sum(q > max(rcond, 1e-7) ** 2 * q[-1])) if q[-1] > 0 else 0
    s = np.linalg.svd(C / eps[:, None], compute_uv=False)
    return int(np.sum(s > rcond * s[0])) if s[0] > 0 else 0


__all__ = ["BoundedFit", "Metric", "bounded_fit", "lessen", "rank", "reach"]
