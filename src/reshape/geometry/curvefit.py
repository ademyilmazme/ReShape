"""Constrained least-squares B-spline curves through ordered points (no OpenCascade).

Used for edge chains joined into one curve (``kernel.edit_ops._chain_curve``) and for the
shared seam of a two-sided merge (``edit.parts``). The curve is a clamped, non-rational
B-spline of degree ``p`` (3 by default) on chord-length parameters ``t`` in ``[0, L]``
(``L`` the polyline length, so derivatives are physical):

    minimise   sum_k |C(t_k) - Q_k|^2 + lam * integral |C''(t)|^2 dt
    subject to C(t_h) = Q_h for the held points (always both ends),

with ``lam = SMOOTH h^3 m / n`` (span ``h``, ``m`` points, ``n`` poles): the energy only keeps
the system regular. Its weight is small because the energy's natural end condition
(``C'' = 0`` at a held end) bends a curved chain within ``SMOOTH^(1/4) h`` of its ends: at
``1e-4`` a helix fitted to 5e-4 mm stalled at 2e-3 mm with 101 poles, at ``1e-6`` it reached
the target with 56. The held points are
eliminated exactly: the constraint rows (both ends, interior corners or crossings) are split by
an SVD into a particular solution and a null space, and the penalised normal equations are
solved in that null space (a rank-deficient set of held points, two in one span beyond its
degree, is handled by the SVD's rank). A *kink* is a held point with a knot of multiplicity
``p`` at its parameter: the curve is only C0 there.

The bending energy is the exact integral (Gauss-Legendre per span, exact for the piecewise
polynomial ``|C''|^2``), not a second difference of the poles. After each solve the
parameters are corrected (every free point re-projected onto the curve by safeguarded Newton
steps) while the largest distance improves. Knots start at the parameters' averages
(Piegl and Tiller, *The NURBS Book*, eq. 9.68-9.69: every span holds data); spans whose
points are farther than ``target`` are split at their points' median parameter until every
orthogonal distance is within ``target`` or the pole budget is spent.

The idea of holding some points exactly while approximating the rest follows TiGL's
``CTiglBSplineApproxInterp`` (DLR, Apache-2.0; read through Analysis Situs, report 33
section 5 B1); this is a reimplementation with exact elimination, an energy term and
adaptive knots, not a port.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from .bspline import basis_ders

SMOOTH = 1e-6  # energy weight, relative to the data weight per pole (regularisation only)
CORRECTIONS = 4  # parameter-correction rounds per knot vector at most
ROUNDS = 14  # knot-refinement rounds at most
GAIN = 1e-3  # a correction round must lower the largest distance by this share


@dataclass(frozen=True, slots=True)
class CurveFit:
    """A fitted curve: poles ``(n, 3)``, the full clamped knot vector, the degree, the points'
    parameters and their orthogonal distances from the curve (largest and RMS)."""

    poles: np.ndarray
    knots: np.ndarray
    degree: int
    params: np.ndarray
    max_dev: float
    rms: float

    def evaluate(self, t) -> np.ndarray:
        return _evaluate(self.poles, self.knots, self.degree, np.atleast_1d(t))


def _evaluate(poles, knots, p, t, nd: int = 0):
    lo, hi = knots[p], knots[-p - 1]
    t = np.clip(np.asarray(t, float), lo, hi)
    span, d = basis_ders(t, knots, p, nd)
    cols = (span - p)[:, None] + np.arange(p + 1)[None, :]
    out = [np.einsum("km,mkc->mc", d[k], poles[cols]) for k in range(nd + 1)]
    return out[0] if nd == 0 else out


def chord_params(Q: np.ndarray) -> np.ndarray:
    """Chord-length parameters in ``[0, L]`` (``L`` the polyline length; a zero chord gets a
    tiny step so that the parameters increase)."""
    d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    eps = 1e-9 * max(float(d.sum()), 1.0)
    return np.r_[0.0, np.cumsum(np.maximum(d, eps))]


def averaged_knots(t: np.ndarray, n_poles: int, p: int, fixed=()) -> np.ndarray:
    """Clamped knots for ``n_poles`` poles over the parameters ``t`` by averaging (Piegl and
    Tiller eq. 9.68-9.69), plus a knot of multiplicity ``p`` at each ``fixed`` parameter."""
    m = len(t) - 1
    lo, hi = float(t[0]), float(t[-1])
    inner = []
    spans = n_poles - p
    if spans > 1:
        d = (m + 1) / spans
        for j in range(1, spans):
            i = int(j * d)
            a = j * d - i
            inner.append((1 - a) * t[min(i - 1, m)] + a * t[min(i, m)])
    inner += [float(x) for x in fixed for _ in range(p)]
    inner = np.sort(np.clip(inner, lo, hi))
    return np.r_[np.full(p + 1, lo), inner, np.full(p + 1, hi)]


def _design(t: np.ndarray, knots: np.ndarray, p: int, n: int, nd: int = 0) -> np.ndarray:
    span, d = basis_ders(np.clip(t, knots[p], knots[-p - 1]), knots, p, nd)
    cols = (span - p)[:, None] + np.arange(p + 1)[None, :]
    out = np.zeros((len(t), n))
    np.put_along_axis(out, cols, d[nd].T, axis=1)
    return out


def energy_gram(knots: np.ndarray, p: int) -> np.ndarray:
    """``G_ij = integral N_i''(t) N_j''(t) dt`` over the domain, exact (Gauss-Legendre with
    ``p`` points per span; ``|C''|^2`` has degree ``2p - 4`` there)."""
    n = len(knots) - p - 1
    if p < 2:
        return np.zeros((n, n))
    g, w = np.polynomial.legendre.leggauss(max(p, 2))
    br = np.unique(knots[p : n + 1])
    a, b = br[:-1], br[1:]
    keep = b - a > 0
    a, b = a[keep], b[keep]
    half = 0.5 * (b - a)
    t = ((a + b) * 0.5)[:, None] + half[:, None] * g[None, :]
    ww = (half[:, None] * w[None, :]).ravel()
    D2 = _design(t.ravel(), knots, p, n, 2)
    return D2.T @ (D2 * ww[:, None])


def _constrained_solve(A, Q, G, lam, C, d, W=None):
    """``argmin |A x - Q|_W^2 + lam x^T G x`` subject to ``C x = d`` (SVD of ``C``: particular
    solution and null space; the reduced normal equations by Cholesky, else least squares)."""
    n = A.shape[1]
    if len(C):
        u, s, vt = np.linalg.svd(C, full_matrices=True)
        r = int((s > 1e-10 * s[0]).sum()) if len(s) and s[0] > 0 else 0
        x0 = vt[:r].T @ ((u[:, :r].T @ d) / s[:r, None])
        N = vt[r:].T
    else:
        x0, N = np.zeros((n, Q.shape[1])), np.eye(n)
    if not N.shape[1]:
        return x0
    AW = A if W is None else A * W[:, None]
    M = N.T @ (AW.T @ A + lam * G) @ N
    rhs = N.T @ (AW.T @ (Q - A @ x0) - lam * (G @ x0))
    try:
        y = sla.cho_solve(sla.cho_factor(M), rhs)
    except np.linalg.LinAlgError, ValueError:
        y = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return x0 + N @ y


def project(poles, knots, p, X, t0, free=None, iters: int = 6):
    """Closest parameters of the points ``X`` from ``t0`` by Newton steps on ``|C(t) - X|^2``
    within the domain, each step kept only where it brings the point closer; ``free`` (bool)
    marks the points whose parameters may move. Returns ``(t, distance)``."""
    lo, hi = float(knots[p]), float(knots[-p - 1])
    t = np.clip(np.asarray(t0, float).copy(), lo, hi)
    free = np.ones(len(t), bool) if free is None else free
    c = _evaluate(poles, knots, p, t)
    dist = np.linalg.norm(c - X, axis=1)
    for _ in range(iters):
        c, d1, d2 = _evaluate(poles, knots, p, t, 2)
        r = c - X
        g = np.einsum("ij,ij->i", r, d1)
        h = np.einsum("ij,ij->i", d1, d1) + np.einsum("ij,ij->i", r, d2)
        h = np.where(h > 1e-12 * np.maximum(np.einsum("ij,ij->i", d1, d1), 1e-300), h,
                     np.einsum("ij,ij->i", d1, d1))  # fmt: skip
        step = np.where(h > 0, g / np.where(h > 0, h, 1.0), 0.0)
        tn = np.clip(t - step, lo, hi)
        dn = np.linalg.norm(_evaluate(poles, knots, p, tn) - X, axis=1)
        better = free & (dn < dist)
        if not better.any():
            break
        t = np.where(better, tn, t)
        dist = np.where(better, dn, dist)
    return t, dist


def _solve_at(Q, t, knots, p, held, smooth, W):
    n = len(knots) - p - 1
    A = _design(t, knots, p, n)
    C = _design(t[held], knots, p, n)
    G = energy_gram(knots, p)
    L = float(knots[-1] - knots[0])
    spans = max(len(np.unique(knots)) - 1, 1)
    lam = smooth * (L / spans) ** 3 * len(Q) / n
    return _constrained_solve(A, Q, G, lam, C, Q[held], W)


def _fit_knots(Q, t, knots, p, held, smooth, W, corrections):
    """Solve, then correct the free parameters while the largest distance improves."""
    free = np.ones(len(Q), bool)
    free[held] = False
    best = None
    for _ in range(corrections + 1):
        poles = _solve_at(Q, t, knots, p, held, smooth, W)
        if not np.all(np.isfinite(poles)):
            break
        t_new, dist = project(poles, knots, p, Q, t, free)
        dmax = float(dist.max())
        if best is not None and dmax > best[3] * (1.0 - GAIN):
            if dmax < best[3]:
                best = (poles, t_new, dist, dmax)
            break
        best = (poles, t_new, dist, dmax)
        t = t_new
    return best


def _refine(knots: np.ndarray, p: int, t: np.ndarray, dist: np.ndarray, target: float,
            fixed) -> np.ndarray | None:  # fmt: skip
    """Knots with every span whose points lie farther than ``target`` split at the median
    parameter of its points (the middle of the span when it holds fewer than two)."""
    br = np.unique(knots)
    new = []
    for a, b in zip(br[:-1], br[1:], strict=True):
        inside = (t >= a) & ((t < b) | (b == br[-1]))
        if not inside.any() or dist[inside].max() <= target:
            continue
        x = float(np.median(t[inside])) if inside.sum() >= 2 else 0.5 * (a + b)
        if not (a + 1e-6 * (b - a) < x < b - 1e-6 * (b - a)):
            x = 0.5 * (a + b)
        new.append(x)
    if not new:
        return None
    return np.sort(np.r_[knots, new])


def fit_curve(Q, target: float, *, held=(), kinks=(), degree: int = 3, smooth: float = SMOOTH,
              max_poles: int | None = None, weights=None,
              corrections: int = CORRECTIONS) -> CurveFit | None:  # fmt: skip
    """Cubic (``degree``) least-squares curve through the ordered points ``Q`` with both ends
    and the points ``held`` (indices) met exactly, C0 at the points ``kinks`` (indices, held
    too), refined until every point is within ``target`` (orthogonal distance) or the pole
    budget (``max_poles``, default half the points, at most 600) is spent. Returns the fit with
    the smallest largest distance, or ``None`` for fewer than two distinct points."""
    Q = np.asarray(Q, float).reshape(-1, 3)
    m = len(Q)
    p = int(degree)
    if m < 2 or float(np.linalg.norm(Q.max(axis=0) - Q.min(axis=0))) == 0.0:
        return None
    c = Q.mean(axis=0)  # centred: coordinates far from the origin lose digits in the normals
    X = Q - c
    t = chord_params(X)
    kinks = sorted({int(k) for k in kinks if 0 < int(k) < m - 1})
    held = np.array(sorted({0, m - 1, *(int(k) for k in held), *kinks}), np.int64)
    W = None if weights is None else np.asarray(weights, float)
    budget = max_poles if max_poles is not None else min(max(m // 2, p + 1), 600)
    budget = max(budget, p + 1 + p * len(kinks))
    fixed = t[kinks]
    knots = averaged_knots(t, p + 1 + max(0, min(2, (m - p - 1) // 4)), p, fixed)
    best = None
    for _ in range(ROUNDS):
        got = _fit_knots(X, t, knots, p, held, smooth, W, corrections)
        if got is None:
            break
        poles, tt, dist, dmax = got
        if best is None or dmax < best[3]:
            best = (poles, knots, tt, dmax, dist)
        if dmax <= target:
            break
        nk = _refine(knots, p, tt, dist, target, fixed)
        if nk is None or len(nk) - p - 1 > budget:
            break
        knots, t = nk, tt
    if best is None:
        return None
    poles, knots, tt, dmax, dist = best
    return CurveFit(poles + c, knots, p, tt, dmax, float(np.sqrt(np.mean(dist**2))))


__all__ = ["CurveFit", "averaged_knots", "chord_params", "energy_gram", "fit_curve", "project"]
