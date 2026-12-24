"""S4: two cells told apart by a surface of second order (report 37, S4-E: thin curved walls).

Two sheets ``z = a x^2`` and ``z = a x^2 + g`` are ``g`` apart everywhere, but no plane separates
pieces of them longer than about ``sqrt(g / a)``. The proposal compares their heights over a common
plane, which needs that projection to be one-to-one and its inverse. A separating quadric needs
neither. For ``f(x) = x^T M x + b.x + c`` and a rational Bezier cell ``S = X / w``,

    w^2 f(S) = X^T M X + w b.X + c w^2

is a polynomial with known Bernstein coefficients, and those of ``w^2`` are positive: ``f`` on the
cell lies between the least and the largest ratio of the two. If ``f <= p`` on ``A``, ``f >= q``
on ``B`` and ``q > p``, the cells are at least ``(q - p) / L`` apart, ``L`` the largest
``|grad f|`` on the hull of both cells. ``grad f`` is affine, so its length is largest at one of
the control points.

``f`` itself comes from a least-squares fit to points of both cells (-1 on ``A``, +1 on ``B``,
repeated with weight on the points nearest the other cell). It is only a proposal: what is shown
rests on the coefficients alone.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

EVERY = 3  # rounds of the subdivision from one try of the quadrics to the next
WORK = 8  # work units of one try: its time over that of a separating plane
CALL = 50  # ... and a call takes as long as this many tries, however few there are
PAYS = 0.1  # share of the open pairs settled above which they are tried again in any case; else
SHARE, FREE_WORK = 0.5, 4_000  # ... only within this share of the pair's other work, plus this
FEW = 8  # open pairs below which planes go on alone
FITS = 4  # weighted fits per pair
GRID = 4  # points per direction the fits use
CLOSE_SHARE = 0.35  # points nearest the other cell that count fully in the next fit
FAR_WEIGHT = 0.03
# of the normal equations, relative to their trace: a wall g thick on cells of size s needs
# coefficients of size s / g, which a larger ridge (1e-8) suppresses
RIDGE = 1e-13
CHUNK = 4_000  # cell pairs at once
TERMS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (3, 3)]


@lru_cache(maxsize=64)
def _squares(a: int, b: int) -> sp.csr_array:
    """Products of the coefficients of an ``(a, b)`` net -> coefficients of the product."""
    p, q = a - 1, b - 1
    i, j, k, m = (x.ravel() for x in np.meshgrid(*(np.arange(n) for n in (a, b, a, b)),
                                                 indexing="ij"))  # fmt: skip
    cp, cq = ([math.comb(d, x) for x in range(d + 1)] for d in (p, q))
    c2p, c2q = ([math.comb(2 * d, x) for x in range(2 * d + 1)] for d in (p, q))
    cp, cq, c2p, c2q = (np.array(x, float) for x in (cp, cq, c2p, c2q))
    w = cp[i] * cp[k] / c2p[i + k] * cq[j] * cq[m] / c2q[j + m]
    col = (i + k) * (2 * q + 1) + j + m
    return sp.csr_array((w, (np.arange(len(w)), col)), shape=((a * b) ** 2, col.max() + 1))


@lru_cache(maxsize=64)
def _points(a: int, b: int) -> np.ndarray:
    """Bernstein basis of an ``(a, b)`` net at ``GRID`` x ``GRID`` parameters."""
    t = np.linspace(0.0, 1.0, GRID)
    U, V = (np.stack([math.comb(n - 1, i) * t**i * (1.0 - t) ** (n - 1 - i) for i in range(n)], 1)
            for n in (a, b))  # fmt: skip
    return np.einsum("ai,bj->abij", U, V).reshape(GRID * GRID, a * b)


def _propose(ZA: np.ndarray, ZB: np.ndarray) -> np.ndarray:
    """Symmetric 4 x 4 matrices of ``f`` (homogeneous) for local points ``(n, m, 4)``, ``w = 1``."""
    Z = np.stack([np.concatenate([ZA[..., i] * ZA[..., j], ZB[..., i] * ZB[..., j]], 1)
                  for i, j in TERMS], -1)  # fmt: skip
    y = np.r_[-np.ones(ZA.shape[1]), np.ones(ZB.shape[1])]
    on, eye = np.ones(Z.shape[:2]), RIDGE * np.eye(len(TERMS))
    for _ in range(FITS):
        W = Z * on[..., None]
        N = np.einsum("nki,nkj->nij", W, Z)
        N += eye * np.maximum(np.trace(N, axis1=1, axis2=2), 1e-300)[:, None, None]
        beta = np.linalg.solve(N, np.einsum("nki,k->ni", W, y)[..., None])[..., 0]
        f = np.einsum("nki,ni->nk", Z, beta) * y
        on = np.where(f <= np.quantile(f, CLOSE_SHARE, axis=1)[:, None], 1.0, FAR_WEIGHT)
    M = np.zeros((len(Z), 4, 4))
    for k, (i, j) in enumerate(TERMS):
        M[:, i, j] += 0.5 * beta[:, k]
        M[:, j, i] += 0.5 * beta[:, k]
    return M


def _range(H: np.ndarray, M: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Least and largest ratio of the coefficients of ``w^2 f(S)`` and of ``w^2``."""
    n, Q = len(H), _squares(a, b)
    top = np.einsum("nip,njp->nij", np.einsum("nip,npq->niq", H, M), H).reshape(n, -1) @ Q
    w = H[..., 3]
    r = top / ((w[:, :, None] * w[:, None]).reshape(n, -1) @ Q)
    return r.min(1), r.max(1)


def quadric_gap(PA: np.ndarray, PB: np.ndarray) -> np.ndarray:
    """A lower bound of the distance of the cells of each pair (homogeneous nets ``(n, a, b, 4)``,
    positive weights) from the proposed quadric; not positive: nothing shown."""
    n = len(PA)
    H = [P[..., :4].reshape(n, -1, 4).copy() for P in (PA, PB)]
    X = np.concatenate([h[..., :3] / h[..., 3:] for h in H], 1)
    lo, hi = X.min(1), X.max(1)
    c, s = 0.5 * (lo + hi), np.maximum(0.5 * (hi - lo).max(1), 1e-300)
    for h in H:  # about the pair's middle, its longest side 2
        h[..., :3] = (h[..., :3] - c[:, None] * h[..., 3:]) / s[:, None, None]
    Z = [_points(*P.shape[1:3]) @ h for P, h in zip((PA, PB), H, strict=True)]
    M = _propose(*(z / z[..., 3:] for z in Z))
    above, below = _range(H[1], M, *PB.shape[1:3])[0], _range(H[0], M, *PA.shape[1:3])[1]
    X = (X - c[:, None]) / s[:, None, None]
    grad = 2.0 * (np.einsum("nij,nkj->nki", M[:, :3, :3], X) + M[:, None, :3, 3])
    steep = np.linalg.norm(grad, axis=2).max(1)
    gap = (above - below) / np.maximum(steep, 1e-300) * s
    return np.where(np.isfinite(gap), gap, -np.inf)


class Quadrics:
    """When the subdivision of a pair of faces (of ``n`` of them, each for itself) tries quadrics.
    A contact is never settled by one: there the tries stay a fixed share of the work."""

    def __init__(self, n: int = 1) -> None:
        self.spent, self.settled = np.zeros(n), np.zeros(n, int)
        self.pays = np.zeros(n, bool)

    def due(self, rnd: int, n: np.ndarray, work: np.ndarray) -> np.ndarray:
        """Per pair of faces, with ``n`` pairs of cells open after round ``rnd`` and ``work``
        units: try them? (A few pairs cost as much as many.)"""
        if rnd % EVERY != EVERY - 1:
            return np.zeros(len(self.spent), bool)
        room = FREE_WORK + SHARE * (work - self.spent)
        return (n >= FEW) & (self.pays | (self.spent + WORK * (CALL + n) <= room))

    def apart(self, PA: np.ndarray, PB: np.ndarray, ia: np.ndarray, ib: np.ndarray,
              cm: np.ndarray, of: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        """Per pair of cells ``PA[ia]``, ``PB[ib]``: shown to be at least ``cm`` apart. ``of``:
        the pair of faces each belongs to."""
        out = np.zeros(len(ia), bool)
        for s in range(0, len(ia), CHUNK):
            k = slice(s, s + CHUNK)
            try:
                out[k] = quadric_gap(PA[ia[k]], PB[ib[k]]) >= cm[k]
            except np.linalg.LinAlgError:
                continue
        of, n = np.zeros(len(ia), int) if of is None else of, len(self.spent)
        tried, got = np.bincount(of, minlength=n), np.bincount(of[out], minlength=n)
        self.spent += WORK * (CALL + tried) * (tried > 0)
        self.settled += got
        self.pays = np.where(tried > 0, got >= PAYS * tried, self.pays)
        return out


__all__ = ["Quadrics", "quadric_gap"]
