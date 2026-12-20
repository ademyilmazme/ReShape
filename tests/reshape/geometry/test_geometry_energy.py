"""``reshape.geometry.energy``: exact Gram matrices and the thin-plate energy of B-splines."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import basis_ders, greville
from reshape.geometry.energy import gram, thin_plate, thin_plate_rows
from reshape.recon.bsurface import C0, PERIODIC, FreeformSurface
from reshape.recon.freeform import umap

RNG = np.random.default_rng(5)


def _uneven(p: int, spans: int, double: bool = False) -> np.ndarray:
    """Clamped knots on [-2, 5.3] with span ratios up to about 50 (and a double knot)."""
    h = RNG.uniform(0.02, 1.0, spans)
    inner = np.cumsum(h)[:-1] / h.sum()
    if double and len(inner):
        inner = np.sort(np.r_[inner, inner[:1]])
    return np.r_[np.zeros(p + 1), inner, np.ones(p + 1)] * 7.3 - 2.0


def _gram_reference(knots: np.ndarray, p: int, d: int, nodes: int = 20) -> np.ndarray:
    """The same integral by 20-point Gauss-Legendre per span (far above the needed order)."""
    lo, hi = knots[p], knots[-p - 1]
    k = np.unique(knots[(knots >= lo) & (knots <= hi)])
    g, w = np.polynomial.legendre.leggauss(nodes)
    n = len(knots) - p - 1
    G = np.zeros((n, n))
    for a, b in zip(k[:-1], k[1:], strict=True):
        x, ww = 0.5 * (a + b) + 0.5 * (b - a) * g, 0.5 * (b - a) * w
        span, D = basis_ders(x, knots, p, d)
        for j in range(len(x)):
            idx = span[j] - p + np.arange(p + 1)
            G[np.ix_(idx, idx)] += ww[j] * np.outer(D[d, :, j], D[d, :, j])
    return G


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5])
def test_gram_matrices_are_exact_on_uneven_knots(p):
    for trial in range(4):
        knots = _uneven(p, 3 + 4 * trial, double=bool(trial % 2))
        for d in range(min(p, 2) + 1):
            G, H = gram(knots, p, d).toarray(), _gram_reference(knots, p, d)
            assert np.abs(G - H).max() < 1e-12 * np.abs(H).max()


def _grid_poles(ku, kv, f):
    gu, gv = np.meshgrid(greville(ku, 3), greville(kv, 3), indexing="ij")
    return f(gu, gv).reshape(-1, 3)


def test_an_affine_surface_has_zero_energy_on_any_knots():
    """The poles of an affine map sit at the Greville points: zero energy on uneven, clamped
    knots, where second differences of the poles are not zero (report 33, 11.B6)."""
    ku, kv = _uneven(3, 9), _uneven(3, 6)
    R = thin_plate_rows(ku, kv, 3, 3, 20.0, 13.0)  # |R p|^2: no cancellation as in p^T K p

    def affine(u, v):
        return np.stack([3 * u + v, -u + 2 * v, 0.5 * u - 0.2 * v + 4], -1)

    def bowl(u, v):
        return np.stack([u, v, 0.3 * u**2 + 0.2 * v**2], -1)

    P, Q = _grid_poles(ku, kv, affine), _grid_poles(ku, kv, bowl)
    e_affine, e_bowl = float(((R @ P) ** 2).sum()), float(((R @ Q) ** 2).sum())
    assert e_affine < 1e-20 * e_bowl
    idx = np.arange(P.shape[0]).reshape(len(ku) - 4, len(kv) - 4)
    assert np.abs(P[idx[:-2]] - 2 * P[idx[1:-1]] + P[idx[2:]]).max() > 1e-2


def _periodic_knots(inner: np.ndarray) -> np.ndarray:
    t = np.r_[0.0, inner, 1.0]
    n = len(t) - 1
    return np.r_[t[n - 3 : n] - 1.0, t, t[1:4] + 1.0]


@pytest.mark.parametrize("closure", [PERIODIC, C0])
def test_the_closed_fold_matches_the_energy_of_the_surface(closure):
    inner = np.sort(RNG.uniform(0.0, 1.0, 8))
    ku = _periodic_knots(inner) if closure == PERIODIC else np.r_[np.zeros(4), inner, np.ones(4)]
    kv = np.r_[np.zeros(4), np.sort(RNG.uniform(0.0, 1.0, 5)), np.ones(4)]
    nu, nv = len(ku) - 4, len(kv) - 4
    cmap = umap(nu, closure)
    Q = RNG.normal(size=(int(cmap.max()) + 1, nv, 3))
    surf = FreeformSurface(Q[cmap], ku, kv, np.zeros((1, 3)), np.zeros((1, 2)), "t",
                           closure=closure)  # fmt: skip
    eu, ev = 31.0, 7.0
    K = thin_plate(ku, kv, 3, 3, eu, ev, u_fold=cmap)
    energy = float(np.einsum("ic,ic->", Q.reshape(-1, 3), K @ Q.reshape(-1, 3)))
    g, w = np.polynomial.legendre.leggauss(6)

    def nodes(k):
        k = np.unique(k[(k >= 0) & (k <= 1)])
        a, b = k[:-1], k[1:]
        return ((0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * g).ravel(),
                (0.5 * (b - a)[:, None] * w).ravel())  # fmt: skip

    (xu, wu), (xv, wv) = nodes(ku), nodes(kv)
    uu, vv = np.meshgrid(xu, xv, indexing="ij")
    _, _, _, suu, suv, svv = surf.derivatives(uu.ravel(), vv.ravel(), 2)
    dens = ((suu**2).sum(1) / eu**4 + 2 * (suv**2).sum(1) / (eu * ev) ** 2
            + (svv**2).sum(1) / ev**4) * eu * ev  # fmt: skip
    direct = float((dens * np.outer(wu, wv).ravel()).sum())
    assert energy == pytest.approx(direct, rel=1e-12)


def test_rows_are_a_square_root_of_the_energy():
    ku, kv = _uneven(3, 7), _uneven(2, 5)
    K = thin_plate(ku, kv, 3, 2, 4.0, 9.0).toarray()
    R = thin_plate_rows(ku, kv, 3, 2, 4.0, 9.0).toarray()
    assert R.shape[0] <= 3 * K.shape[0]
    assert np.abs(R.T @ R - K).max() < 1e-12 * np.abs(K).max()
