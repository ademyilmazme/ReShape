"""Mode 2 middle: correspondence of reference samples to the deformed mesh, rigid registration
and observability (architecture 04 section 3).

A mesh shows where the deformed surface is, not which material point went where. The
displacement estimated here is the closest-point vector from a reference sample to the mesh:
its normal part is observed, its tangential part is an assumption (closest point), labelled as
such in the report. Only the shape is claimed afterwards (two-sided distance to the mesh).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..mesh import TriangleIndex

SLIP_RATIO = 1e-3  # eigenvalue / largest eigenvalue below which a rigid motion is slippable
ILL_CONDITIONED = 1e-4  # registration Hessian: smallest / largest eigenvalue
ANCHOR = 1e-3  # weight of the closest-point field in the regularised estimate


@dataclass(frozen=True, slots=True)
class Correspondence:
    U: np.ndarray  # (n, 3) closest-point displacement (normal part observed)
    supported: np.ndarray  # (n,) distance and normal agreement within the limits
    distance: np.ndarray  # (n,)
    cos: np.ndarray  # (n,) cosine between the sample normal and the mesh triangle normal

    def summary(self) -> dict[str, Any]:
        s = self.supported
        return {"n_samples": int(len(s)), "n_supported": int(s.sum()),
                "distance_max_mm": float(self.distance[s].max()) if s.any() else None,
                "tangential": "assumed: closest point on the mesh (not observable)"}  # fmt: skip


def correspond(
    X: np.ndarray,
    N: np.ndarray,
    index: TriangleIndex,
    tri_normals: np.ndarray,
    *,
    max_distance_mm: float,
    min_cos: float = 0.5,
    cancel_check: Callable[[], None] | None = None,
) -> Correspondence:
    """Closest point on the mesh for every reference sample ``X`` (unit normals ``N``); a sample
    is supported when the mesh lies within ``max_distance_mm`` and faces the same way."""
    res = index.nearest(X, cancel_check=cancel_check)
    cos = np.einsum("ij,ij->i", tri_normals[res.triangle], N)
    ok = (res.distance <= max_distance_mm) & (cos >= min_cos)
    return Correspondence(res.point - X, ok, res.distance, cos)


def regularised_field(
    X: np.ndarray,
    cor: Correspondence,
    index: TriangleIndex,
    tri_normals: np.ndarray,
    *,
    smoothness: float = 0.05,
    neighbours: int = 8,
    iterations: int = 3,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Full displacement vectors at the supported samples: point-to-plane fit to the mesh plus
    a neighbour-smoothness term (non-rigid registration, linearised and solved as sparse least
    squares, re-linearised ``iterations`` times). The closest-point field only moves a face
    along its normal, so faces meeting at an edge pull apart; the smoothness term carries the
    neighbouring face's normal motion across the edge. Tangential parts stay an assumption."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree

    ok = cor.supported
    P = X[ok]
    n = len(P)
    U = cor.U[ok].copy()
    k = min(neighbours, n - 1)
    _, nb = cKDTree(P).query(P, k=k + 1)
    ii = np.repeat(np.arange(n), k)
    jj = nb[:, 1:].ravel()
    h = float(np.median(np.linalg.norm(P[ii] - P[jj], axis=1))) or 1.0
    w = np.sqrt(smoothness) * h / np.maximum(np.linalg.norm(P[ii] - P[jj], axis=1), 1e-12)
    w = np.minimum(w, 10.0 * np.sqrt(smoothness))
    m = len(ii)
    resid = None
    for _ in range(iterations):
        res = index.nearest(P + U, cancel_check=cancel_check)
        nn = tri_normals[res.triangle]
        b_data = np.einsum("ij,ij->i", nn, res.point - P)  # n . (c - X) = n . U
        rows = [np.repeat(np.arange(n), 3)]
        cols = [(3 * np.arange(n)[:, None] + np.arange(3)).ravel()]
        vals = [nn.ravel()]
        for c in range(3):  # w (U_i - U_j) = 0, per coordinate
            r = n + c * m + np.arange(m)
            rows += [r, r]
            cols += [3 * ii + c, 3 * jj + c]
            vals += [w, -w]
        # a weak pull towards the closest-point field keeps the system regular where a
        # cluster of samples constrains only one direction (all normals parallel)
        r = n + 3 * m + np.arange(3 * n)
        rows.append(r)
        cols.append(np.arange(3 * n))
        vals.append(np.full(3 * n, ANCHOR))
        A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n + 3 * m + 3 * n, 3 * n)).tocsr()  # fmt: skip
        b = np.concatenate([b_data, np.zeros(3 * m), ANCHOR * cor.U[ok].ravel()])
        U = spsolve((A.T @ A).tocsc(), A.T @ b).reshape(n, 3)
        resid = np.abs(np.einsum("ij,ij->i", nn, P + U - res.point))
    out = cor.U.copy()
    out[ok] = U
    info = {"method": "point-to-plane fit to the mesh + neighbour smoothness (sparse least "
                      "squares, re-linearised)", "smoothness": smoothness,
            "neighbours": k, "iterations": iterations,
            "normal_residual_max_mm": float(resid.max()) if resid is not None else None,
            "tangential": "assumed (smoothness regulariser), not observable"}  # fmt: skip
    return out, info


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _hessian(Y: np.ndarray, n: np.ndarray, centre: np.ndarray, scale: float) -> np.ndarray:
    """Point-to-plane Gauss-Newton matrix (rotation about ``centre``, lengths over ``scale``)."""
    J = np.hstack([np.cross((Y - centre) / scale, n), n])
    return J.T @ J


def register_rigid(
    X: np.ndarray,
    index: TriangleIndex,
    tri_normals: np.ndarray,
    *,
    max_distance_mm: float,
    normals: np.ndarray | None = None,
    iterations: int = 40,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Point-to-plane ICP of the reference samples ``X`` onto the mesh: ``R``, ``t`` with
    ``R X + t`` on the mesh, and the conditioning of the last Gauss-Newton matrix (a ratio
    below ``ILL_CONDITIONED`` means a rigid motion the geometry cannot fix, e.g. the rotation of
    a turned part about its axis)."""
    R, t = np.eye(3), np.zeros(3)
    centre = X.mean(axis=0)
    scale = float(np.linalg.norm(X - centre, axis=1).max()) or 1.0
    H = np.eye(6)
    n_iter, rms = 0, None
    for it in range(1, iterations + 1):
        n_iter = it
        Y = X @ R.T + t
        res = index.nearest(Y, cancel_check=cancel_check)
        n = tri_normals[res.triangle]
        ok = res.distance <= max_distance_mm
        if ok.sum() < 6:
            break
        d = res.distance[ok]
        ok[ok] = d <= np.percentile(d, 95)  # robust: drop the farthest 5 %
        r = np.einsum("ij,ij->i", res.point[ok] - Y[ok], n[ok])
        c = Y[ok].mean(axis=0)
        H = _hessian(Y[ok], n[ok], c, scale)
        J = np.hstack([np.cross((Y[ok] - c) / scale, n[ok]), n[ok]])
        delta = np.linalg.lstsq(J, r, rcond=None)[0]
        dR = _rodrigues(delta[:3] / scale)
        R, t = dR @ R, dR @ (t - c) + c + delta[3:]
        rms = float(np.sqrt(np.mean(r**2)))
        if np.linalg.norm(delta) < 1e-10 * scale:
            break
    if normals is not None:  # conditioning of the geometry itself (exact reference normals)
        H = _hessian(X, normals, X.mean(axis=0), scale)
    ev = np.linalg.eigvalsh(H)
    ratio = float(ev[0] / ev[-1]) if ev[-1] > 0 else 0.0
    info = {"rotation": R.tolist(), "translation_mm": t.tolist(), "iterations": n_iter,
            "rms_point_to_plane_mm": rms, "hessian_eigen_ratio": ratio,
            "ill_conditioned": ratio < ILL_CONDITIONED,
            "method": "point-to-plane ICP, robust (95th percentile), reference samples onto the "
                      "mesh; the mesh is moved into the reference frame"}  # fmt: skip
    return R, t, info


def slippage(
    X: np.ndarray, N: np.ndarray, labels: np.ndarray, n_faces: int
) -> list[dict[str, Any]]:
    """Per face: the rigid motions under which the face slides along itself (Gelfand 2004),
    from the point-to-plane matrix of its samples; ``n_slippable`` of 6 and their kinds."""
    out = []
    for f in range(n_faces):
        sel = labels == f
        if sel.sum() < 6:
            out.append({"face": f + 1, "n_samples": int(sel.sum()), "n_slippable": None})
            continue
        P, n = X[sel], N[sel]
        c = P.mean(axis=0)
        scale = float(np.linalg.norm(P - c, axis=1).max()) or 1.0
        w, V = np.linalg.eigh(_hessian(P, n, c, scale))
        slip = w < SLIP_RATIO * w[-1]
        kinds = ["rotation" if np.linalg.norm(V[:3, i]) > np.linalg.norm(V[3:, i])
                 else "translation" for i in np.flatnonzero(slip)]  # fmt: skip
        out.append({"face": f + 1, "n_samples": int(sel.sum()), "n_slippable": int(slip.sum()),
                    "kinds": kinds})  # fmt: skip
    return out


__all__ = ["Correspondence", "correspond", "register_rigid", "regularised_field", "slippage"]
