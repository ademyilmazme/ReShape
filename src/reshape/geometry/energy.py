"""Exact bending (thin-plate) energy of tensor-product B-spline surfaces.

For a surface ``S(u, v) = sum_ij N_i(u) M_j(v) P_ij`` on a parameter box mapped linearly onto a
physical rectangle ``eu x ev`` (``s``, ``t``), the thin-plate energy

    E = integral (S_ss^2 + 2 S_st^2 + S_tt^2) ds dt = p^T K p

is a quadratic form in the poles ``p`` (pole index ``i * nv + j``). It factorises exactly:

    K = (b / a^3) G2u (x) G0v + (2 / (a b)) G1u (x) G1v + (a / b^3) G0u (x) G2v,

with ``a = eu / (u1 - u0)``, ``b = ev / (v1 - v0)``, ``(x)`` the Kronecker product and ``Gd`` the
Gram matrix of the d-th derivatives of the 1D basis, ``Gd[i, k] = integral N_i^(d) N_k^(d)``.
Per non-empty span the integrand is a polynomial of degree at most ``2 p``, so Gauss-Legendre
with ``p + 1`` nodes per span integrates it exactly (Mobius' ``geom_FairBSurfCoeff`` uses
``max(p, 3)`` nodes, which under-integrates bicubics). ``K`` has the sparsity of the normal
matrix of a least-squares fit (``(2p + 1) (2q + 1)`` entries per row) and is assembled in O(n).

The functional is the one of Weiss, Andor, Renner and Varady (2002), as in Mobius'
``geom_ApproxBSurf`` / ``geom_FairBSurf`` (BSD-3, S. Slyadnev); this is a reimplementation of
the idea (report 33, section 4 B2 and section 11 B6), no code is taken from it.

Unlike second differences of the poles, the energy does not depend on the knot spacing: it is
zero exactly for affine surfaces (on any knots, clamped ends included) and weighs every span by
its own length.

The fitters do not use it as their smoothing term (report 33 item 17, measured at 0.10 mm).
With it in place of the index second differences, the HPT vane 1 tube needed 2.5 times the
poles and its facet points left the surface by 0.25 mm (0.07 mm before), and the worst face of
the SimJEB 121 morph stayed on its native 5 x 2 net (refined to 5 x 18 before; held-out nodes
0.063 -> 0.131 mm). The likely reason: against the energy, index differences weigh a span by
about ``(h / h_mean)^3``; on knots laid out by curvature or by measured error they smooth the
long spans hard and let the short ones follow the data, and the energy does the opposite. It
is the objective where the physical energy is what is asked for: fairing a face within a
tolerance.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .bspline import basis_ders


def _nodes(knots: np.ndarray, p: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights (``p + 1`` per non-empty span inside ``[lo, hi]``)."""
    k = np.unique(np.clip(np.asarray(knots, float), lo, hi))
    a, b = k[:-1], k[1:]
    keep = b - a > 1e-15 * max(1.0, abs(lo), abs(hi))
    a, b = a[keep], b[keep]
    g, w = np.polynomial.legendre.leggauss(p + 1)
    x = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * g[None, :]
    return x.ravel(), (0.5 * (b - a)[:, None] * w[None, :]).ravel()


def gauss_rows(knots: np.ndarray, p: int, d: int, lo: float | None = None,
               hi: float | None = None) -> sp.csr_array:  # fmt: skip
    """Rows ``sqrt(w_g) N_i^(d)(x_g)`` at the Gauss nodes of ``[lo, hi]`` (default: the
    domain ``[knots[p], knots[-p - 1]]``): ``L^T L`` is the exact Gram matrix ``Gd``."""
    knots = np.asarray(knots, float)
    lo = float(knots[p]) if lo is None else lo
    hi = float(knots[-p - 1]) if hi is None else hi
    n = len(knots) - p - 1
    x, w = _nodes(knots, p, lo, hi)
    span, ders = basis_ders(x, knots, p, d)
    rows = np.repeat(np.arange(len(x)), p + 1)
    cols = ((span - p)[:, None] + np.arange(p + 1)[None, :]).ravel()
    vals = (ders[d].T * np.sqrt(w)[:, None]).ravel()
    return sp.csr_array((vals, (rows, cols)), shape=(len(x), n))


def gram(knots: np.ndarray, p: int, d: int, lo: float | None = None,
         hi: float | None = None) -> sp.csr_array:  # fmt: skip
    """``Gd[i, k] = integral_lo^hi N_i^(d) N_k^(d)`` (exact)."""
    L = gauss_rows(knots, p, d, lo, hi)
    return (L.T @ L).tocsr()


def _fold(G: sp.csr_array, fold: np.ndarray | None) -> sp.csr_array:
    """``F^T G F`` with ``F[i, fold[i]] = 1``: basis functions that share a pole (closed)."""
    if fold is None:
        return G
    n = G.shape[0]
    F = sp.csr_array((np.ones(n), (np.arange(n), fold)), shape=(n, int(fold.max()) + 1))
    return (F.T @ G @ F).tocsr()


def thin_plate(uknots: np.ndarray, vknots: np.ndarray, p: int, q: int, eu: float = 1.0,
               ev: float = 1.0, u_fold: np.ndarray | None = None,
               u_range: tuple[float, float] | None = None,
               v_range: tuple[float, float] | None = None) -> sp.csr_array:  # fmt: skip
    """``K`` of the module docstring for the parameter box (default: the knots' domains)
    mapped onto ``eu x ev``. ``u_fold`` (per u basis function, the pole column it uses): a
    surface closed in u, its unrolled basis integrated over the domain and folded (periodic:
    the last ``p`` columns are the first ``p``; c0: the last is the first)."""
    u0, u1 = u_range if u_range is not None else (float(uknots[p]), float(uknots[-p - 1]))
    v0, v1 = v_range if v_range is not None else (float(vknots[q]), float(vknots[-q - 1]))
    a, b = eu / (u1 - u0), ev / (v1 - v0)
    gu = [_fold(gram(uknots, p, d, u0, u1), u_fold) for d in range(3)]
    gv = [gram(vknots, q, d, v0, v1) for d in range(3)]
    K = (b / a**3) * sp.kron(gu[2], gv[0]) + (2.0 / (a * b)) * sp.kron(gu[1], gv[1]) \
        + (a / b**3) * sp.kron(gu[0], gv[2])  # fmt: skip
    return sp.csr_array(K)


def thin_plate_rows(uknots: np.ndarray, vknots: np.ndarray, p: int, q: int, eu: float = 1.0,
                    ev: float = 1.0, u_range: tuple[float, float] | None = None,
                    v_range: tuple[float, float] | None = None,
                    mixed: float = 2.0) -> sp.csr_array:  # fmt: skip
    """Rows ``R`` with ``R^T R = thin_plate(...)`` (open surfaces; ``mixed``: the weight of the
    ``S_st^2`` term, 2 for the thin plate), at most ``n_poles`` rows per term: each 1D Gauss-row
    block is reduced to its triangular factor (QR), whose Kronecker products are the square
    roots of the terms (rows that are zero, e.g. second derivatives of degree 1, are dropped).
    For least squares stacked with data rows, where ``K`` itself cannot be used."""
    u0, u1 = u_range if u_range is not None else (float(uknots[p]), float(uknots[-p - 1]))
    v0, v1 = v_range if v_range is not None else (float(vknots[q]), float(vknots[-q - 1]))
    a, b = eu / (u1 - u0), ev / (v1 - v0)

    def tri(knots, deg, d, lo, hi):
        L = gauss_rows(knots, deg, d, lo, hi).toarray()
        r = np.linalg.qr(L, mode="r") if L.shape[0] >= L.shape[1] else L
        r[np.abs(r) < 1e-15 * max(float(np.abs(r).max()), 1e-300)] = 0.0
        return sp.csr_array(r[np.abs(r).max(axis=1) > 0.0])

    ru = [tri(uknots, p, d, u0, u1) for d in range(3)]
    rv = [tri(vknots, q, d, v0, v1) for d in range(3)]
    terms = [(b / a**3, 2, 0), (mixed / (a * b), 1, 1), (a / b**3, 0, 2)]
    blocks = [np.sqrt(w) * sp.kron(ru[i], rv[j]) for w, i, j in terms
              if w > 0.0 and ru[i].shape[0] and rv[j].shape[0]]  # fmt: skip
    n = (len(uknots) - p - 1) * (len(vknots) - q - 1)
    return sp.csr_array(sp.vstack(blocks)) if blocks else sp.csr_array((0, n))


__all__ = ["gauss_rows", "gram", "thin_plate", "thin_plate_rows"]
