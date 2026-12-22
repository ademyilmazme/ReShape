"""Least squares on large pole nets (report 39).

``solve.lsqi`` and ``solve.lexlsq`` use dense orthogonal factorisations: exact about rank, and
``O(n^3)``. A face with 63 x 63 poles (SimJEB 268) took 46 s per solve and 530 s in all. A pole
only acts within its own knot spans, so the normal equations of such a net are sparse. They are
damped at the level at which the dense solve truncates (``rcond`` times the largest singular
value), and the damping is taken back by iterating on the residual (iterated Tikhonov): directions
above the cut converge to the least-squares solution, those far below it keep the prior. The
squared condition is then at most ``rcond^-2``, some 1e7."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

LARGE = 800  # poles from which the sparse solve is used
ITERATIONS = 4  # a direction at k times the cut is solved to (1 + k^2)^-4: 1e-4 at k = 3


def damped_lsq(rows: Sequence[tuple[sp.csr_array, np.ndarray]], rcond: float) -> np.ndarray:
    """``min sum |A_i x - b_i|^2``; directions below ``rcond`` of the largest singular value stay
    (nearly) zero."""
    A = sp.vstack([a for a, _ in rows], format="csr")
    b = np.vstack([v for _, v in rows])
    H = (A.T @ A).tocsc()
    # Gershgorin: an upper bound of the largest eigenvalue, tight for a non-negative basis
    top = float(np.abs(H).sum(axis=0).max()) if H.nnz else 1.0
    lu = splu(H + sp.eye_array(H.shape[0], format="csc") * (rcond**2 * top),
              diag_pivot_thresh=0.0, options={"SymmetricMode": True},
              permc_spec="MMD_AT_PLUS_A")  # fmt: skip
    x = np.zeros((A.shape[1], b.shape[1]))
    for _ in range(ITERATIONS):
        x += lu.solve(A.T @ (b - A @ x))
    return x


__all__ = ["LARGE", "damped_lsq"]
