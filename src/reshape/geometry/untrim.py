"""Untrim numerics (``kernel.edit_untrim``): the interior poles of a boundary-conforming
B-spline surface fitted to points of the face it replaces, its boundary poles held. OCC-free.

The surface starts as the Coons patch of the face's four sides, whose boundary pole rows are the
sides themselves (exact). Its interior poles ``x`` minimise

    || A_i x - (Y - A_b x_b) ||^2 + mu || R (x, x_b) ||^2

(``A``: the basis rows at the sample parameters, split into interior and boundary columns;
``Y``: the samples' feet on the old face; ``R``: the square-root rows of the exact thin-plate
energy, ``geometry.energy``, a light regularisation for interior poles with little data; ``mu``
relative to the data's scale). One sparse normal-equation solve.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve

from .energy import thin_plate_rows
from .fairing import pole_rows

SMOOTH = 1e-6  # the regularisation's weight relative to the data rows' scale


def fit_interior(poles: np.ndarray, U, V, p: int, q: int, uv: np.ndarray, targets: np.ndarray,
                 extents: tuple[float, float]) -> np.ndarray:  # fmt: skip
    """``poles`` (nu, nv, 3) with the interior ones refitted to ``targets`` at ``uv`` (see the
    module notes); the boundary rows and columns stay."""
    nu, nv = poles.shape[:2]
    flat = poles.reshape(-1, 3)
    on_edge = np.zeros((nu, nv), bool)
    on_edge[[0, -1], :] = True
    on_edge[:, [0, -1]] = True
    b = np.flatnonzero(on_edge.ravel())
    i = np.flatnonzero(~on_edge.ravel())
    if not len(i):
        return poles
    A = pole_rows(uv, U, V, p, q, nv)
    R = thin_plate_rows(U, V, p, q, *extents)
    Ai, Ab, Ri, Rb = A[:, i], A[:, b], R[:, i], R[:, b]
    N = (Ai.T @ Ai).tocsr()
    mu = SMOOTH * float(N.diagonal().mean()) / max(float((Ri.T @ Ri).diagonal().mean()), 1e-300)
    lhs = (N + mu * (Ri.T @ Ri)).tocsc()
    rhs = Ai.T @ (targets - Ab @ flat[b]) - mu * (Ri.T @ (Rb @ flat[b]))
    sol = spsolve(lhs, rhs)
    out = flat.copy()
    out[i] = np.asarray(sol).reshape(-1, 3)
    return out.reshape(nu, nv, 3)


__all__ = ["fit_interior"]
