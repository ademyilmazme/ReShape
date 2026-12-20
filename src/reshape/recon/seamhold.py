"""A fitted open freeform patch held to points of a seam curve (``edit.seamfit``, the shared
seam of a two-sided merge; report 33 item 28): a smooth pole correction by penalised least
squares, its own vertices kept, each seam sample weighted ``SEAM_WEIGHT`` against a vertex,
second differences of the poles as the smoothness (as ``recon.freeform``)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..geometry.bspline import basis_ders

SEAM_WEIGHT = 100.0  # weight of a seam sample against a vertex of the side
SMOOTH = 1e-4  # second-difference weight of the correction (as ``recon.freeform``)
ROUNDS = 2  # correction rounds (the seam samples re-projected between them)
HOLD_FROM = 0.1  # a side is held to the seam where it is farther (share of the tolerance)


def _design(surf, uv: np.ndarray) -> sp.csr_matrix:
    p, q = surf.p, surf.q
    nu, nv = surf.shape
    su, du = basis_ders(np.clip(uv[:, 0], 0.0, 1.0), surf.uknots, p, 0)
    sv, dv = basis_ders(np.clip(uv[:, 1], 0.0, 1.0), surf.vknots, q, 0)
    iu = (su - p)[:, None] + np.arange(p + 1)[None, :]
    iv = (sv - q)[:, None] + np.arange(q + 1)[None, :]
    cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(len(uv), -1)
    vals = (du[0].T[:, :, None] * dv[0].T[:, None, :]).reshape(len(uv), -1)
    rows = np.repeat(np.arange(len(uv)), cols.shape[1])
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(len(uv), nu * nv))


def _second_differences(poles: np.ndarray) -> sp.csr_matrix:
    """Second differences of the pole grid along u, v and mixed, scaled by the mean pole
    spacings to physical second derivatives times the spacings' product (``recon.freeform``'s
    penalty for an open patch)."""
    nu, nv = poles.shape[:2]
    hu = float(np.linalg.norm(np.diff(poles, axis=0), axis=2).mean()) if nu > 1 else 1.0
    hv = float(np.linalg.norm(np.diff(poles, axis=1), axis=2).mean()) if nv > 1 else 1.0
    idx = np.arange(nu * nv).reshape(nu, nv)
    blocks = []

    def rows(stencil, scale):
        cs, ws = zip(*stencil, strict=True)
        k = cs[0].size
        r = np.repeat(np.arange(k), len(cs))
        c = np.stack([x.ravel() for x in cs], 1).ravel()
        return sp.csr_matrix((np.tile(np.array(ws, float), k) * scale, (r, c)), shape=(k, nu * nv))

    h2 = hu * hv
    if nu >= 3:
        blocks.append(rows([(idx[:-2], 1), (idx[1:-1], -2), (idx[2:], 1)], h2 / hu**2))
    if nv >= 3:
        blocks.append(rows([(idx[:, :-2], 1), (idx[:, 1:-1], -2), (idx[:, 2:], 1)], h2 / hv**2))
    if nu >= 2 and nv >= 2:
        blocks.append(rows([(idx[:-1, :-1], 1), (idx[1:, :-1], -1), (idx[:-1, 1:], -1),
                            (idx[1:, 1:], 1)], np.sqrt(2.0)))  # fmt: skip
    return sp.vstack(blocks).tocsr()


def held_to_curves(surf, samples: np.ndarray, tol_mm: float):
    """``(surface, largest seam gap, largest vertex distance)``: the open patch ``surf``
    (``recon.bsurface.FreeformSurface``) corrected so that it passes through the seam
    ``samples`` (module notes), or ``None`` for a closed surface or a failed solve. Only
    samples whose closest point lies inside the surface's domain are held (at a foot on the
    domain's edge the gap is not normal to the surface, and pulling the edge poles along it
    distorts the patch); a surface already within ``HOLD_FROM`` of the tolerance of them is
    kept, and so is one the correction would take farther from its own vertices than
    ``HOLD_FROM`` of the tolerance (the seam then conflicts with the side's data)."""
    if surf.closure:
        return None
    Y = np.asarray(samples, float)
    X, uv = surf.seed_xyz, surf.seed_uv
    nu, nv = surf.shape
    B = _design(surf, uv)
    D = _second_differences(surf.poles)
    lam = SMOOTH * len(X) / (nu * nv)
    vert0 = float(np.abs(surf.closest(X)[1]).max())
    cur = surf
    for _ in range(ROUNDS):
        uv_s, d_s = cur.closest(Y)
        inside = np.all((uv_s > 1e-6) & (uv_s < 1.0 - 1e-6), axis=1)
        if not inside.any() or float(np.abs(d_s[inside]).max()) <= HOLD_FROM * tol_mm:
            break
        Bs = _design(cur, uv_s[inside])
        r = Y[inside] - cur.evaluate(uv_s[inside, 0], uv_s[inside, 1])
        w2 = SEAM_WEIGHT**2
        M = (B.T @ B + w2 * (Bs.T @ Bs) + lam * (D.T @ D)).tocsc()
        try:
            lu = spla.splu(M)
        except RuntimeError:
            return None
        rhs = w2 * (Bs.T @ r)
        dP = np.stack([lu.solve(np.ascontiguousarray(rhs[:, k])) for k in range(3)], 1)
        if not np.all(np.isfinite(dP)):
            return None
        cur = replace(cur, poles=cur.poles + dP.reshape(nu, nv, 3), cache={})
    vert = float(np.abs(cur.closest(X)[1]).max()) if cur is not surf else vert0
    if vert > vert0 + HOLD_FROM * tol_mm:
        cur, vert = surf, vert0
    return cur, float(np.abs(cur.closest(Y)[1]).max()), vert


__all__ = ["HOLD_FROM", "SEAM_WEIGHT", "held_to_curves"]
