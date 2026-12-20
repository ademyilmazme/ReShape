"""Fair Face numerics (``kernel.edit_fair``): the poles of a B-spline surface faired within a
budget, its boundary held. OCC-free; the caller measures the change of shape (``gap``).

The new poles are ``P + D`` with the displacement ``D`` minimising

    integral |D|^2 dA + lam * E(S + D)

(``E``: the exact thin-plate energy of ``geometry.energy`` on the surface's physical extents,
the first term its exact mass matrix), with ``D = 0`` at points along the face's boundary
(collocation rows, held by a stiff penalty and measured afterwards): one sparse solve
``(M + lam K + w B^T B) D = -lam K P`` per ``lam``. ``lam`` grows geometrically and the largest
whose change of shape stays within the budget is kept. A pole may slide along the surface (the
energy also evens out the parameterisation): that moves no shape and costs no budget, so the
change is measured by the caller as the distance from the new surface to the old one.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .bspline import basis_ders
from .energy import gram, thin_plate

LAMBDAS = 10.0 ** np.arange(-6, 7)  # fairing weights tried, relative to tr(M) / tr(K)
HOLD = 1e8  # penalty of the held boundary relative to the mass matrix's scale


def pole_rows(uv: np.ndarray, U, V, p: int, q: int, nv: int) -> sp.csr_array:
    """Basis values of the poles (index ``i * nv + j``) at ``uv``, one row per point."""
    su, du = basis_ders(uv[:, 0], U, p, 0)
    sv, dv = basis_ders(uv[:, 1], V, q, 0)
    iu = (su - p)[:, None] + np.arange(p + 1)[None, :]
    iv = (sv - q)[:, None] + np.arange(q + 1)[None, :]
    cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(len(uv), -1)
    vals = (du[0].T[:, :, None] * dv[0].T[:, None, :]).reshape(len(uv), -1)
    n = (len(U) - p - 1) * nv
    return sp.csr_array((vals.ravel(), (np.repeat(np.arange(len(uv)), cols.shape[1]),
                                        cols.ravel())), shape=(len(uv), n))  # fmt: skip


def fair_poles(P: np.ndarray, U, V, p: int, q: int, nv: int, bnd: np.ndarray,
               inside: np.ndarray, ext_u: float, ext_v: float, box: tuple, budget_mm: float,
               gap: Callable[[np.ndarray], float]) -> tuple[np.ndarray | None, dict]:  # fmt: skip
    """The faired poles ``(n, 3)`` and ``info`` (energy before and after, change, boundary
    residual, weight), or ``(None, info)`` with a reason. ``bnd``, ``inside``: parameter points
    on the boundary (held) and inside the face (measured); ``box``: ``(u0, u1, v0, v1)`` of the
    face; ``gap(X)``: the largest distance from the points ``X`` to the old surface."""
    u0, u1, v0, v1 = box
    if len(inside) == 0 or len(bnd) == 0 or ext_u <= 0.0 or ext_v <= 0.0:
        return None, {"reason": "the face has no measurable inside"}
    a_u, a_v = ext_u / (u1 - u0), ext_v / (v1 - v0)
    M = sp.csr_array(a_u * a_v * sp.kron(gram(U, p, 0), gram(V, q, 0)))
    K = thin_plate(U, V, p, q, ext_u, ext_v, u_range=(U[p], U[-p - 1]),
                   v_range=(V[q], V[-q - 1]))  # fmt: skip
    B = pole_rows(np.array(bnd), U, V, p, q, nv)
    R = pole_rows(inside, U, V, p, q, nv)
    scale = float(M.diagonal().mean())
    w = HOLD * scale / max(float((B.T @ B).diagonal().mean()), 1e-300)
    ref = float(M.diagonal().sum()) / max(float(K.diagonal().sum()), 1e-300)
    e0 = float(np.einsum("ij,ij->", P, K @ P))
    best, info = None, {"energy_before": e0, "reason": "no weight keeps the face within budget"}
    BB = (B.T @ B).tocsr()
    for lam in LAMBDAS * ref:
        try:
            D = splu((M + lam * K + w * BB).tocsc()).solve(-lam * (K @ P))
        except RuntimeError:
            break
        # the shape's change: new surface points inside the face to the old surface (a pole
        # sliding along the surface re-parameterises it and costs nothing)
        moved = gap(R @ (P + D))
        held = float(np.linalg.norm(B @ D, axis=1).max())
        if moved > budget_mm or held > 1e-3 * budget_mm:
            break
        best, Pn = lam, P + D
        info = {"energy_before": e0, "energy_after": float(np.einsum("ij,ij->", Pn, K @ Pn)),
                "moved_mm": moved, "boundary_mm": held, "weight": float(lam / ref)}  # fmt: skip
        poles = Pn
    if best is None:
        return None, info
    return poles, info


__all__ = ["fair_poles", "pole_rows"]
