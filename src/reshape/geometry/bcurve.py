"""Rational B-spline curves in NumPy: basis rows, evaluation, exact refinement, projection.

The edge stage of the Mode 3 morph (``morph.edges``, Gaun et al. 2014 Sec. 2) displaces the
control points of each edge's own 3D curve: same degree, same knots, same weights
(``Curve.with_poles``). A curve is always non-periodic (``kernel.convert.edge_curves`` reads a
private copy and calls ``SetNotPeriodic``). With fixed weights the curve is linear in its
poles, ``C(t) = sum R_i(t) P_i``, so the displacement is ``sum R_i(t) dP_i`` (Gaun Eq. 7).
Knot insertion (Boehm) and degree elevation are exact (the same curve), as for surfaces in
``geometry.bspline``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bspline import STEP_TRIALS, _insert_one, _reparam_axis0, basis_ders, distinct_spans


@dataclass(frozen=True, slots=True, eq=False)
class Curve:
    """Non-periodic rational B-spline curve; weights are fixed, poles may be replaced."""

    poles: np.ndarray  # (n, 3)
    weights: np.ndarray  # (n,), > 0
    knots: np.ndarray  # full (flat) knot vector, len n + p + 1
    p: int

    def __post_init__(self) -> None:
        n = len(self.weights)
        if self.poles.shape != (n, 3):
            raise ValueError("poles must be (n, 3) and match the weights")
        if len(self.knots) != n + self.p + 1:
            raise ValueError("knot vector length does not match poles and degree")
        if not np.all(self.weights > 0):
            raise ValueError("weights must be positive")

    @property
    def n(self) -> int:
        return int(len(self.weights))

    @property
    def t_range(self) -> tuple[float, float]:
        return float(self.knots[self.p]), float(self.knots[-self.p - 1])

    @property
    def spans(self) -> np.ndarray:
        """Distinct knot values of the domain (span boundaries)."""
        return distinct_spans(self.knots, *self.t_range)

    def with_poles(self, poles: np.ndarray) -> Curve:
        return Curve(np.asarray(poles, float).reshape(self.poles.shape), self.weights,
                     self.knots, self.p)  # fmt: skip

    def basis(self, t, deriv: int = 0):
        """Rational basis at ``t``: ``cols (m, p+1)``, ``R`` and, if ``deriv``, ``R'``."""
        t = np.clip(np.atleast_1d(np.asarray(t, float)), *self.t_range)
        span, d = basis_ders(t, self.knots, self.p, 1 if deriv else 0)
        cols = (span - self.p)[:, None] + np.arange(self.p + 1)[None, :]
        w = self.weights[cols]
        num = w * d[0].T
        ws = num.sum(axis=1)
        r = num / ws[:, None]
        if not deriv:
            return cols, r
        num1 = w * d[1].T
        ws1 = num1.sum(axis=1)
        r1 = (num1 * ws[:, None] - num * ws1[:, None]) / (ws**2)[:, None]
        return cols, r, r1

    def design(self, t) -> np.ndarray:
        """Dense design matrix (m, n) of the rational basis at ``t``."""
        cols, r = self.basis(t)
        out = np.zeros((len(cols), self.n))
        np.put_along_axis(out, cols, r, axis=1)
        return out

    def evaluate(self, t, poles: np.ndarray | None = None) -> np.ndarray:
        cols, r = self.basis(t)
        pts = self.poles if poles is None else np.asarray(poles, float)
        return np.einsum("mk,mkc->mc", r, pts[cols])

    def derivative(self, t, poles: np.ndarray | None = None) -> np.ndarray:
        cols, _, r1 = self.basis(t, 1)
        pts = self.poles if poles is None else np.asarray(poles, float)
        return np.einsum("mk,mkc->mc", r1, pts[cols])

    def project(
        self, points: np.ndarray, t0: np.ndarray, iters: int = 8
    ) -> tuple[np.ndarray, np.ndarray]:
        """Foot parameters and distances of ``points`` (Gaun Eq. 4 / 21) by damped Newton steps on
        ``|C(t) - x|^2`` from ``t0`` (a material parameter is an excellent start for a small
        displacement), clipped to the domain. Returns ``(t, distance)``. The distance never
        increases (``bspline.project_points``)."""
        x = np.asarray(points, float).reshape(-1, 3)
        t = np.clip(np.asarray(t0, float).copy(), *self.t_range)
        lo, hi = self.t_range
        h = 1e-7 * max(hi - lo, 1e-12)
        c = self.evaluate(t)
        dist = np.linalg.norm(c - x, axis=1)
        live = np.arange(len(t))
        for _ in range(iters):
            if not len(live):
                break
            tl = t[live]
            d1 = self.derivative(tl)
            up, dn = np.clip(tl + h, lo, hi), np.clip(tl - h, lo, hi)
            d2 = (self.derivative(up) - self.derivative(dn)) / np.maximum(up - dn, 1e-300)[:, None]
            r = c[live] - x[live]
            g = np.einsum("ij,ij->i", r, d1)
            hh = np.einsum("ij,ij->i", d1, d1) + np.einsum("ij,ij->i", r, d2)
            step = np.where(hh > 1e-300, -g / np.where(hh > 1e-300, hh, 1.0), 0.0)
            todo = np.arange(len(live))
            moved = np.zeros(len(live), bool)
            for _ in range(STEP_TRIALS):
                k = live[todo]
                tn = np.clip(t[k] + step[todo], lo, hi)
                cn = self.evaluate(tn)
                new = np.linalg.norm(cn - x[k], axis=1)
                good = new < dist[k]
                t[k[good]], c[k[good]], dist[k[good]] = tn[good], cn[good], new[good]
                moved[todo[good]] = True
                todo = todo[~good]
                if not len(todo):
                    break
                step[todo] *= 0.25
            live = live[moved]
        return t, dist


def _homogeneous(c: Curve) -> np.ndarray:
    return np.concatenate([c.poles * c.weights[:, None], c.weights[:, None]], axis=1)


def _from_homogeneous(pw: np.ndarray, knots, p: int) -> Curve:
    w = pw[:, 3]
    return Curve(pw[:, :3] / w[:, None], w, np.asarray(knots, float), p)


def insert_knots(curve: Curve, new=()) -> Curve:
    """Exact knot insertion (Boehm); the curve is unchanged."""
    pw, k = _homogeneous(curve), curve.knots.copy()
    for x in new:
        pw, k = _insert_one(pw, k, curve.p, float(x))
    return _from_homogeneous(pw, k, curve.p)


def elevate(curve: Curve, degree: int) -> Curve:
    """Clamped representation of degree ``max(p, degree)`` on the same domain (exact)."""
    if degree <= curve.p:
        return curve
    pw, k = _reparam_axis0(_homogeneous(curve), curve.knots, curve.p, degree)
    return _from_homogeneous(pw, k, degree)


__all__ = ["Curve", "elevate", "insert_knots"]
