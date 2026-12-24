"""Bernstein polynomials of tensor-product Bezier patches: products and the derivative
numerators of rational patches (used by the exact S4 stages)."""

from __future__ import annotations

from math import comb

import numpy as np


def product(F: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Bernstein coefficients of the product of ``F`` ``(N, m+1, n+1, ...)`` and the scalar
    ``G`` ``(N, p+1, q+1)`` (tensor-product polynomials of degree (m, n) and (p, q))."""
    m, n = F.shape[1] - 1, F.shape[2] - 1
    p, q = G.shape[1] - 1, G.shape[2] - 1
    bu = np.array([comb(m, i) for i in range(m + 1)], float)
    bv = np.array([comb(n, j) for j in range(n + 1)], float)
    cu = np.array([comb(p, r) for r in range(p + 1)], float)
    cv = np.array([comb(q, s) for s in range(q + 1)], float)
    extra = F.shape[3:]
    Fs = F * (bu[:, None] * bv[None, :]).reshape(1, m + 1, n + 1, *([1] * len(extra)))
    Gs = G * (cu[:, None] * cv[None, :])[None]
    H = np.zeros((F.shape[0], m + p + 1, n + q + 1, *extra))
    Gx = Gs.reshape(*Gs.shape, *([1] * len(extra)))
    for i in range(m + 1):
        for j in range(n + 1):
            H[:, i : i + p + 1, j : j + q + 1] += Fs[:, i : i + 1, j : j + 1] * Gx
    du = np.array([comb(m + p, k) for k in range(m + p + 1)], float)
    dv = np.array([comb(n + q, k) for k in range(n + q + 1)], float)
    return H / (du[:, None] * dv[None, :]).reshape(1, m + p + 1, n + q + 1, *([1] * len(extra)))


def restricted(P: np.ndarray, axis: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The nets ``P`` ``(M, p, q, 4)`` on the parts ``[a, b]`` (one per net) of their unit
    interval along ``axis`` (1 or 2): de Casteljau at ``b``, then at ``a / b``. Beyond the unit
    interval the patch's polynomials go on; there with the differences of neighbours, since both
    products grow with the way and cancel (768 intervals away: 1e-5 mm of rounding)."""
    Q = np.moveaxis(P, axis, 1)

    def split(Q, t, left):
        t = t.reshape(-1, 1, 1, 1)
        far = (t < 0.0) | (t > 1.0)
        cur, out = Q, [Q[:, 0] if left else Q[:, -1]]
        for _ in range(Q.shape[1] - 1):
            x, y = cur[:, :-1], cur[:, 1:]
            cur = (1.0 - t) * x + t * y
            if far.any():
                cur = np.where(far, x + t * (y - x), cur)
            out.append(cur[:, 0] if left else cur[:, -1])
        return np.stack(out if left else out[::-1], axis=1)

    if (b != 1.0).any():
        Q = split(Q, b, True)
    if (a != 0.0).any():
        Q = split(Q, a / b, False)
    return np.moveaxis(Q, 1, axis)


def raised(C: np.ndarray, axis: int) -> np.ndarray:
    """The coefficients ``C`` of a polynomial as one of a degree more along ``axis`` (1 or 2)."""
    C = np.moveaxis(C, axis, 1)
    n = C.shape[1]
    s = (np.arange(1, n) / n).reshape(-1, *([1] * (C.ndim - 2)))
    mid = s * C[:, :-1] + (1.0 - s) * C[:, 1:]
    return np.moveaxis(np.concatenate([C[:, :1], mid, C[:, -1:]], axis=1), 1, axis)


def between(P: np.ndarray, axis: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``restricted`` to intervals anywhere, also outside the unit interval: control point ``j`` of
    a net of degree ``p`` is the blossom at ``p - j`` times ``a`` and ``j`` times ``b``."""
    Q = np.moveaxis(P, axis, 1)
    p, out = Q.shape[1] - 1, []
    a, b = (np.reshape(x, (-1, 1, 1, 1)) for x in (a, b))
    for j in range(p + 1):
        cur = Q
        for r in range(p):
            t = a if r < p - j else b
            cur = (1.0 - t) * cur[:, :-1] + t * cur[:, 1:]
        out.append(cur[:, 0])
    return np.moveaxis(np.stack(out, 1), 1, axis)


def hodographs(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients ``(N, K, 3)`` spanning the directions of ``S_u`` and of ``S_v`` of rational
    Bezier patches ``P`` ``(N, a, b, 4)`` (homogeneous: ``w x, w y, w z, w``)."""
    X, w = P[..., :3], P[..., 3]
    a, b = P.shape[1], P.shape[2]
    Xu, wu = (a - 1) * (X[:, 1:] - X[:, :-1]), (a - 1) * (w[:, 1:] - w[:, :-1])
    Xv, wv = (b - 1) * (X[:, :, 1:] - X[:, :, :-1]), (b - 1) * (w[:, :, 1:] - w[:, :, :-1])
    Au = product(Xu, w) - product(X, wu)
    Av = product(Xv, w) - product(X, wv)
    return Au.reshape(len(P), -1, 3), Av.reshape(len(P), -1, 3)


__all__ = ["between", "hodographs", "product", "raised", "restricted"]
