"""A fitted open freeform patch held to a neighbour along a shared boundary, by a smooth pole
correction (penalised least squares, its own vertices kept, second differences of the poles as
the smoothness, as ``recon.freeform``):

- ``held_to_curves``: through points of a seam curve (``edit.seamfit``, the shared seam of a
  two-sided merge; report 33 item 28), each seam sample weighted ``SEAM_WEIGHT`` against a vertex;
- ``held_tangent``: on the neighbour's surface and tangent to it along the boundary (G1, the
  Retopology workspace, report 34). At each boundary sample ``Q_k`` (on the neighbour, unit
  normal ``N_k`` there) the rows ``S(u_k) = Q_k`` and ``L S_u . N_k / |S_u| = L S_v . N_k / |S_v|
  = 0`` (``L`` the mean pole spacing: the angle's sine as a length) join the least squares. The
  tangency rows are linear in the poles but couple their three coordinates, so the correction is
  solved for all three at once. Analysis Situs aligns poles across a joint after the fit, pole
  row by pole row (``asiAlgo_PatchJointAdaptor``, approximate, report 33 section 5 B4/B5); here
  the condition is a row of the fit itself, its weight the largest of ``TANGENT_WEIGHTS`` whose
  result the caller accepts (vertices and facets within the tolerance).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..geometry.bspline import basis_ders

SEAM_WEIGHT = 100.0  # weight of a seam sample against a vertex of the side
SMOOTH = 1e-4  # second-difference weight of the correction (as ``recon.freeform``)
ROUNDS = 2  # correction rounds (the seam samples re-projected between them)
HOLD_FROM = 0.1  # a side is held to the seam where it is farther (share of the tolerance)
TANGENT_WEIGHTS = (1000.0, 100.0, 10.0, 1.0)  # boundary rows against a vertex, strongest first
GRADIENT_STEP = 1e-6  # central differences of an analytic distance, share of the coordinates


def _design(surf, uv: np.ndarray, ku: int = 0, kv: int = 0) -> sp.csr_matrix:
    """Rows of the ``(ku, kv)``-th partial derivative of the surface at ``uv`` (pole index
    ``iu * nv + iv``)."""
    p, q = surf.p, surf.q
    nu, nv = surf.shape
    su, du = basis_ders(np.clip(uv[:, 0], 0.0, 1.0), surf.uknots, p, ku)
    sv, dv = basis_ders(np.clip(uv[:, 1], 0.0, 1.0), surf.vknots, q, kv)
    iu = (su - p)[:, None] + np.arange(p + 1)[None, :]
    iv = (sv - q)[:, None] + np.arange(q + 1)[None, :]
    cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(len(uv), -1)
    vals = (du[ku].T[:, :, None] * dv[kv].T[:, None, :]).reshape(len(uv), -1)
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


def surface_frames(kind: str, g: dict, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest points of ``Y`` on a fitted surface (``recon.fits`` conventions) and its unit
    normals there: a B-spline's from its derivatives, an analytic surface's as the gradient of
    its distance (``fits.residuals``, a Euclidean distance: the gradient is the normal at the
    foot, by central differences)."""
    from .fits import residuals

    Y = np.asarray(Y, float).reshape(-1, 3)
    if kind == "bspline":
        s = g["surface"]
        uv, _ = s.closest(Y)
        S, Su, Sv = s.derivatives(uv[:, 0], uv[:, 1], 1)
        n = np.cross(Su, Sv)
        return S, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    h = GRADIENT_STEP * max(1.0, float(np.abs(Y).max(initial=0.0)))
    grad = np.stack([(residuals(kind, g, Y + h * e) - residuals(kind, g, Y - h * e)) / (2.0 * h)
                     for e in np.eye(3)], axis=1)  # fmt: skip
    n = grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-300)
    return Y - residuals(kind, g, Y)[:, None] * n, n


def normal_angles(surf, Q: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Per point ``Q_k``: the angle (deg) between the patch's normal at its closest point and
    the line of ``N_k`` (a sign of the normal does not count)."""
    uv, _ = surf.closest(np.asarray(Q, float).reshape(-1, 3))
    _S, Su, Sv = surf.derivatives(uv[:, 0], uv[:, 1], 1)
    n = np.cross(Su, Sv)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(n, N), axis=1),
                                 np.abs(np.einsum("ij,ij->i", n, N))))  # fmt: skip


def held_tangent(surf, Q: np.ndarray, N: np.ndarray, accept) -> tuple[Any, float | None]:
    """``(surface, weight)``: the open patch ``surf`` corrected to meet a neighbour along a
    shared boundary tangentially (module notes): ``Q`` boundary samples on the neighbour, ``N``
    its unit normals there; the correction with the largest weight of ``TANGENT_WEIGHTS`` that
    ``accept(surface)`` takes. ``(surf, None)`` when none is taken, the patch is closed or no
    sample's closest point lies inside its domain (at a foot on the domain's edge the patch
    does not reach the boundary)."""
    if surf.closure:
        return surf, None
    Q, N = np.asarray(Q, float).reshape(-1, 3), np.asarray(N, float).reshape(-1, 3)
    uv_q, _ = surf.closest(Q)
    inside = np.all((uv_q > 1e-6) & (uv_q < 1.0 - 1e-6), axis=1)
    if not inside.any():
        return surf, None
    Q, N, uv_q = Q[inside], N[inside], uv_q[inside]
    X, uv = surf.seed_xyz, surf.seed_uv
    nu, nv = surf.shape
    n = nu * nv
    B = _design(surf, uv)
    D = _second_differences(surf.poles)
    lam = SMOOTH * len(X) / n
    M0 = (B.T @ B + lam * (D.T @ D)).tocsr()
    S0, Su, Sv = surf.derivatives(uv_q[:, 0], uv_q[:, 1], 1)
    spacing = 0.5 * sum(float(np.linalg.norm(np.diff(surf.poles, axis=k), axis=2).mean())
                        for k in (0, 1))  # fmt: skip
    Bq = _design(surf, uv_q)
    rows, rhs = [sp.block_diag([Bq, Bq, Bq])], [(Q - S0).T.ravel()]
    for Bd, Sd in ((_design(surf, uv_q, 1, 0), Su), (_design(surf, uv_q, 0, 1), Sv)):
        s = spacing / np.maximum(np.linalg.norm(Sd, axis=1), 1e-300)
        rows.append(sp.hstack([sp.diags(s * N[:, c]) @ Bd for c in range(3)]))
        rhs.append(-s * np.einsum("ij,ij->i", Sd, N))
    C, c = sp.vstack(rows).tocsr(), np.concatenate(rhs)
    K0 = sp.block_diag([M0, M0, M0]).tocsr()
    CtC, Ctc = (C.T @ C).tocsr(), C.T @ c
    for w in TANGENT_WEIGHTS:
        try:
            dP = spla.splu((K0 + w * w * CtC).tocsc()).solve(w * w * Ctc)
        except RuntimeError:
            continue
        if not np.all(np.isfinite(dP)):
            continue
        cand = replace(surf, poles=surf.poles + dP.reshape(3, n).T.reshape(nu, nv, 3), cache={})
        if accept(cand):
            return cand, w
    return surf, None


__all__ = ["HOLD_FROM", "SEAM_WEIGHT", "TANGENT_WEIGHTS", "held_tangent", "held_to_curves",
           "normal_angles", "surface_frames"]
