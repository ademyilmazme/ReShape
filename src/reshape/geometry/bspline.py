"""Rational B-spline surfaces in NumPy: basis, derivatives, design rows and exact refinement.

Promoted from ``research/prototypes/morphing/nurbs.py`` (E8), reviewed. Changes:

- no OpenCascade: conversion to and from ``Geom_BSplineSurface`` lives in ``kernel.convert``;
  the knot refinement and degree elevation that the prototype delegated to OCC
  (``InsertUKnot``, ``IncreaseDegree``) are implemented here;
- a patch is always non-periodic. ``clamp_and_elevate`` turns the unrolled (unclamped) form of a
  periodic surface into a clamped one on the same parameter domain, raising the degree on the
  way (the prototype raised the degree to 3 before un-periodising because OCC failed on the
  unrolled form). It solves the collocation system of the new basis at its Greville abscissae
  in homogeneous coordinates. The old surface lies in the new spline space (same domain, same
  interior knots with the multiplicity raised by the degree increase, so the same continuity),
  so the solution is the exact new representation up to rounding;
- knot insertion is Boehm's algorithm (convex combinations: exact up to rounding);
- the prototype wrapped (u, v) periodically in ``clamp_uv``; here (u, v) are only clipped to
  the domain because every caller hands parameters in the domain box (``kernel.convert``
  normalises periodic pcurves);
- design rows are returned as COO triplets (NumPy only); ``morph.solve`` assembles them.

With fixed weights the surface is linear in the poles: ``S(u, v) = sum R_ij(u, v) P_ij``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bernstein import product

KNOT_EPS = 1e-14  # knot identity, relative to the knots' magnitude (``knot_tol``)
STEP_TRIALS = 4  # lengths tried for a foot-point step, each a quarter of the last
ROUND = 1e-15  # share of the coordinates: a distance is not known any better
IN_LINE = 1e-3  # |Su x Sv| below this share of |Su||Sv|: no tangent plane, nor where one of them
COLLAPSED = 1e-6  # across the whole patch is below this share of its size (poles of a STEP sphere)


def knot_tol(knots: np.ndarray) -> float:
    """Two knot values closer than this are one knot: ``KNOT_EPS`` relative to the largest
    knot magnitude (at least 1). Rounding scales with the magnitude, so an absolute tolerance
    splits one knot of a face far from the parameter origin into two a few ulp apart."""
    k = np.asarray(knots, float)
    return KNOT_EPS * max(1.0, float(np.abs(k).max())) if k.size else KNOT_EPS


def basis_ders(x: np.ndarray, knots: np.ndarray, p: int, nd: int) -> tuple[np.ndarray, np.ndarray]:
    """Non-zero basis functions and derivatives (Piegl-Tiller A2.3), vectorised over ``x``.

    Returns ``(span, ders)``; ``ders[k, a, i]`` is the k-th derivative of basis function
    ``span[i] - p + a`` at ``x[i]``. Parameters at the end of the domain use the last span.
    Derivatives of order above ``p`` are zero (computed only up to ``p``).
    """
    x = np.asarray(x, dtype=np.float64)
    nd_all, nd = nd, min(nd, p)
    m = len(x)
    span = np.searchsorted(knots, x, side="right") - 1
    span = np.minimum(np.maximum(span, p), len(knots) - p - 2)
    near = knots[span + np.arange(1 - p, p + 1)[:, None]]
    left, right = x - near[:p], near[p:] - x
    ndu = np.zeros((p + 1, p + 1, m)) if nd > 1 else None  # basis functions and knot differences
    fun = np.zeros((p + 1, m))
    fun[0] = 1.0
    before = diff = fun[:0]
    for j in range(1, p + 1):  # from degree j - 1 to j, all functions at once
        lo, hi, before = left[p - j:], right[:j], fun[:j].copy()  # fmt: skip
        diff = hi + lo
        if ndu is not None:
            ndu[:j, j - 1], ndu[j, :j] = before, diff
        part = before / diff
        fun[0] = 0.0
        fun[1 : j + 1] = lo * part
        fun[:j] += hi * part
    if nd_all == 0:
        return span, fun[None]
    ders = np.zeros((nd_all + 1, p + 1, m))
    ders[0] = fun
    if ndu is None:  # one derivative (or none: degree 0) needs no more than the last step
        q = (1.0 / diff) * before
        if p:
            ders[1, 1:] = q
            ders[1, :-1] -= q
            ders[1] *= float(p)
        return span, ders
    ndu[:, p] = fun
    a = np.zeros((2, p + 1, m))
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[:] = 0.0
        a[0, 0] = 1.0
        for k in range(1, nd + 1):
            d = np.zeros(m)
            rk, pk = r - k, p - k
            if r >= k:
                a[s2, 0] = a[s1, 0] / ndu[pk + 1, rk]
                d = a[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2, j] = (a[s1, j] - a[s1, j - 1]) / ndu[pk + 1, rk + j]
                d = d + a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                a[s2, k] = -a[s1, k - 1] / ndu[pk + 1, r]
                d = d + a[s2, k] * ndu[r, pk]
            ders[k, r] = d
            s1, s2 = s2, s1
    fac = float(p)
    for k in range(1, nd + 1):
        ders[k] *= fac
        fac *= p - k
    return span, ders


def distinct_spans(knots: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Distinct knot values inside ``[lo, hi]`` (the span boundaries of the domain)."""
    k = knots[(knots >= lo - 1e-12) & (knots <= hi + 1e-12)]
    return np.unique(np.round(k, 13))


@dataclass(frozen=True, slots=True, eq=False)
class Patch:
    """Non-periodic rational B-spline surface; weights are fixed, poles may be replaced."""

    poles: np.ndarray  # (nu, nv, 3)
    weights: np.ndarray  # (nu, nv), > 0
    uknots: np.ndarray  # full (flat) knot vector, len nu + p + 1
    vknots: np.ndarray
    p: int
    q: int

    def __post_init__(self) -> None:
        nu, nv = self.weights.shape
        if self.poles.shape != (nu, nv, 3):
            raise ValueError("poles must be (nu, nv, 3) and match the weights")
        if len(self.uknots) != nu + self.p + 1 or len(self.vknots) != nv + self.q + 1:
            raise ValueError("knot vector length does not match poles and degree")
        if not np.all(self.weights > 0):
            raise ValueError("weights must be positive")

    @property
    def nu(self) -> int:
        return int(self.poles.shape[0])

    @property
    def nv(self) -> int:
        return int(self.poles.shape[1])

    @property
    def n_poles(self) -> int:
        return self.nu * self.nv

    @property
    def u_range(self) -> tuple[float, float]:
        return float(self.uknots[self.p]), float(self.uknots[-self.p - 1])

    @property
    def v_range(self) -> tuple[float, float]:
        return float(self.vknots[self.q]), float(self.vknots[-self.q - 1])

    @property
    def spans(self) -> tuple[int, int]:
        return (
            len(distinct_spans(self.uknots, *self.u_range)) - 1,
            len(distinct_spans(self.vknots, *self.v_range)) - 1,
        )

    def with_poles(self, poles: np.ndarray) -> Patch:
        return Patch(np.asarray(poles, float).reshape(self.poles.shape), self.weights,
                     self.uknots, self.vknots, self.p, self.q)  # fmt: skip

    def clip_uv(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        u0, u1 = self.u_range
        v0, v1 = self.v_range
        return (np.minimum(np.maximum(np.asarray(u, float), u0), u1),
                np.minimum(np.maximum(np.asarray(v, float), v0), v1))  # fmt: skip

    def basis(self, u, v, deriv: int = 0):
        """Rational basis at ``(u, v)``: ``cols (m, K)``, ``R`` and, if ``deriv``, ``Ru, Rv``."""
        u, v = self.clip_uv(np.atleast_1d(u), np.atleast_1d(v))
        nd = 1 if deriv else 0
        su, du = basis_ders(u, self.uknots, self.p, nd)
        sv, dv = basis_ders(v, self.vknots, self.q, nd)
        iu = (su - self.p)[:, None] + np.arange(self.p + 1)[None, :]
        iv = (sv - self.q)[:, None] + np.arange(self.q + 1)[None, :]
        w = self.weights[iu[:, :, None], iv[:, None, :]]
        m, k = len(u), (self.p + 1) * (self.q + 1)
        cols = (iu[:, :, None] * self.nv + iv[:, None, :]).reshape(m, k)
        nu_, nv_ = du[0].T[:, :, None], dv[0].T[:, None, :]
        num = w * nu_ * nv_
        wsum = num.sum(axis=(1, 2))
        r = (num / wsum[:, None, None]).reshape(m, k)
        if not deriv:
            return cols, r
        nu1, nv1 = du[1].T[:, :, None], dv[1].T[:, None, :]
        wu = (w * nu1 * nv_).sum(axis=(1, 2))
        wv = (w * nu_ * nv1).sum(axis=(1, 2))
        w2 = (wsum**2)[:, None, None]
        ru = ((w * nu1 * nv_) * wsum[:, None, None] - num * wu[:, None, None]) / w2
        rv = ((w * nu_ * nv1) * wsum[:, None, None] - num * wv[:, None, None]) / w2
        return cols, r, ru.reshape(m, k), rv.reshape(m, k)

    def design_coo(self, u, v, deriv: int = 0):
        """Design rows as COO triplets ``(rows, cols, [R] or [R, Ru, Rv])`` with ``n_poles``
        columns (pole index ``i * nv + j``)."""
        out = self.basis(u, v, deriv)
        cols = out[0]
        rows = np.repeat(np.arange(len(cols)), cols.shape[1])
        return rows, cols.ravel(), [a.ravel() for a in out[1:]]

    def evaluate(self, u, v, poles: np.ndarray | None = None) -> np.ndarray:
        return self.weighted(u, v, poles)[0]

    def weighted(self, u, v, poles: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The points at ``(u, v)`` and the weight function there, from one pass."""
        u, v = self.clip_uv(np.atleast_1d(u), np.atleast_1d(v))
        w = self.weights.reshape(-1, 1)
        pw = np.hstack([(self.poles if poles is None else poles).reshape(-1, 3) * w, w])
        su, du = basis_ders(u, self.uknots, self.p, 0)
        sv, dv = basis_ders(v, self.vknots, self.q, 0)
        first = (su - self.p) * self.nv + (sv - self.q)
        out = np.zeros((len(u), 4))
        for i in range(self.p + 1):
            for j in range(self.q + 1):
                out += (du[0, i] * dv[0, j])[:, None] * pw[first + i * self.nv + j]
        return out[:, :3] / out[:, 3:], out[:, 3]

    def derivatives(self, u, v, poles: np.ndarray | None = None):
        pts = (self.poles if poles is None else poles).reshape(-1, 3)
        cols, r, ru, rv = self.basis(u, v, 1)
        pc = pts[cols]
        return (np.einsum("mk,mkc->mc", r, pc), np.einsum("mk,mkc->mc", ru, pc),
                np.einsum("mk,mkc->mc", rv, pc))  # fmt: skip

    def tangent_normals(self, u, v) -> np.ndarray:
        """Unit normals, NaN where there is no tangent plane: the two derivatives in line, or one
        of them nothing against the size of the patch. On a collapsed side (the pole of a sphere)
        it is rounding noise, and so would be a normal made of it."""
        return self.normals_from(*self.derivatives(u, v)[1:])

    def normals_from(self, du: np.ndarray, dv: np.ndarray) -> np.ndarray:
        """``tangent_normals`` where the derivatives are known already."""
        a, b = np.linalg.norm(du, axis=1), np.linalg.norm(dv, axis=1)
        n = np.cross(du, dv)
        size = np.linalg.norm(n, axis=1)
        extent = COLLAPSED * float(np.linalg.norm(np.ptp(self.poles.reshape(-1, 3), axis=0)))
        (u0, u1), (v0, v1) = self.u_range, self.v_range
        ok = size > IN_LINE * a * b
        ok &= (a * (u1 - u0) > extent) & (b * (v1 - v0) > extent)
        return np.where(ok[:, None], n / np.maximum(size, 1e-300)[:, None], np.nan)

    def normals(self, u, v, poles: np.ndarray | None = None) -> np.ndarray:
        """Unit ``Su x Sv`` (natural orientation; zero where the parametrisation degenerates)."""
        _, du, dv = self.derivatives(u, v, poles)
        n = np.cross(du, dv)
        nn = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(nn > 1e-300, nn, 1.0)


def project_points(
    patch: Patch,
    points: np.ndarray,
    uv0: np.ndarray,
    iters: int = 8,
    poles: np.ndarray | None = None,
    stop_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Foot parameters and distances of ``points`` on the (untrimmed) patch (``feet``)."""
    return feet(patch, points, uv0, iters, poles, stop_mm)[:2]


def feet(
    patch: Patch,
    points: np.ndarray,
    uv0: np.ndarray,
    iters: int = 8,
    poles: np.ndarray | None = None,
    stop_mm: float = 0.0,
    known: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Foot parameters and distances of ``points`` on the (untrimmed) patch: damped Gauss-Newton
    steps on ``|S(u, v) - x|^2`` from ``uv0`` (Gaun Eq. 21: for a small displacement the material
    parameter is an excellent start), clipped to the parameter box. Returns ``(uv, dist)`` and the
    points and derivatives ``S, S_u, S_v`` there. A point whose distance falls by no more than
    ``stop_mm`` in a step is done. ``known``: ``S, S_u, S_v`` at ``uv0`` (inside the box).

    The distance never increases: a step that does not lower it is cut to a quarter, and dropped
    after ``STEP_TRIALS`` lengths (report 39). Undamped steps left the foot where ``S_u`` nearly
    vanishes (SimJEB 473, face 22: 0.505 mm reported at a node 0.038 mm from the surface at its
    own parameters), and the refinement was then steered by an error that did not exist. A step
    ``s`` in the tangent plane lowers the distance ``d`` to ``sqrt(d^2 - s^2)`` at best: where that
    is no gain, or none that rounding would show, the point is at its foot."""
    x = np.asarray(points, float).reshape(-1, 3)
    uv = np.c_[patch.clip_uv(uv0[:, 0], uv0[:, 1])]
    if not len(uv):
        return uv, np.zeros(0), *(np.zeros((0, 3)) for _ in range(3))
    s, su, sv = known if known is not None else patch.derivatives(uv[:, 0], uv[:, 1], poles)
    dist = np.linalg.norm(s - x, axis=1)
    least = max(stop_mm, ROUND * float(np.abs(x).max()))
    live = np.arange(len(uv))
    for _ in range(iters):
        r = s[live] - x[live]
        a, b = su[live], sv[live]
        # Gauss-Newton on the tangent plane (the residual is normal at the foot)
        g11, g12, g22 = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1)
        b1, b2 = -(r * a).sum(1), -(r * b).sum(1)
        det = g11 * g22 - g12**2
        ok = det > 1e-14 * np.maximum(g11 * g22, 1e-300)
        safe = np.where(ok, det, 1.0)
        step = np.c_[np.where(ok, (g22 * b1 - g12 * b2) / safe, 0.0),
                     np.where(ok, (g11 * b2 - g12 * b1) / safe, 0.0)]  # fmt: skip
        s2, d = b1 * step[:, 0] + b2 * step[:, 1], dist[live]
        root = np.sqrt(np.maximum(d * d - s2, 0.0))
        go = s2 > least * (d + root)  # d - root > least
        live, step = live[go], step[go]
        if not len(live):
            break
        todo = np.arange(len(live))  # points whose step has not been accepted yet
        moved = np.zeros(len(live), bool)
        for _ in range(STEP_TRIALS):
            k = live[todo]
            new = np.c_[patch.clip_uv(uv[k, 0] + step[todo, 0], uv[k, 1] + step[todo, 1])]
            sn, un, vn = patch.derivatives(new[:, 0], new[:, 1], poles)
            dn = np.linalg.norm(sn - x[k], axis=1)
            good = dn < dist[k]
            g = k[good]
            moved[todo[good]] = dist[g] - dn[good] > stop_mm
            uv[g], s[g], su[g], sv[g], dist[g] = new[good], sn[good], un[good], vn[good], dn[good]
            todo = todo[~good]
            if not len(todo):
                break
            step[todo] *= 0.25
        live = live[moved]
        if not len(live):
            break
    return uv, dist, s, su, sv


# -- exact refinement ------------------------------------------------------------------------


def _homogeneous(patch: Patch) -> np.ndarray:
    w = patch.weights[..., None]
    return np.concatenate([patch.poles * w, w], axis=2)  # (nu, nv, 4)


def _from_homogeneous(pw: np.ndarray, uk, vk, p, q) -> Patch:
    w = pw[..., 3]
    return Patch(pw[..., :3] / w[..., None], w, np.asarray(uk, float), np.asarray(vk, float), p, q)


def _insert_one(pw: np.ndarray, knots: np.ndarray, p: int, x: float):
    """Boehm insertion of ``x`` along axis 0 of ``pw`` (n, ...). Returns (poles, knots). A value
    within ``knot_tol`` of a knot is that knot (its multiplicity rises; no rounding-size span)."""
    same = np.abs(knots - x) < knot_tol(knots)
    if same.any():
        x = float(knots[np.flatnonzero(same)[-1]])
    k = int(np.clip(np.searchsorted(knots, x, side="right") - 1, p, len(knots) - p - 2))
    s = int(same.sum())
    if s >= p:
        raise ValueError(f"knot {x} already has multiplicity {s} >= degree {p}")
    n = pw.shape[0]
    out = np.empty((n + 1,) + pw.shape[1:])
    out[: k - p + 1] = pw[: k - p + 1]
    out[k - s + 1 :] = pw[k - s :]
    for i in range(k - p + 1, k - s + 1):
        a = (x - knots[i]) / (knots[i + p] - knots[i])
        out[i] = a * pw[i] + (1.0 - a) * pw[i - 1]
    return out, np.insert(knots, k + 1, x)


def insert_knots(patch: Patch, u_new=(), v_new=()) -> Patch:
    """Exact knot insertion (Boehm) in u and v; the surface is unchanged."""
    pw, uk, vk = _homogeneous(patch), patch.uknots.copy(), patch.vknots.copy()
    for x in u_new:
        pw, uk = _insert_one(pw, uk, patch.p, float(x))
    pw = np.swapaxes(pw, 0, 1)
    for x in v_new:
        pw, vk = _insert_one(pw, vk, patch.q, float(x))
    return _from_homogeneous(np.swapaxes(pw, 0, 1), uk, vk, patch.p, patch.q)


def refine_to_spans(patch: Patch, n_u: int, n_v: int) -> Patch:
    """Insert midpoints of the longest spans until each direction has at least ``n_u`` /
    ``n_v`` spans (multiplicity 1). Exact (the prototype's density refinement)."""
    out = patch
    for direction, target in (("u", n_u), ("v", n_v)):
        knots = out.uknots if direction == "u" else out.vknots
        rng = out.u_range if direction == "u" else out.v_range
        ks = list(distinct_spans(knots, *rng))
        new: list[float] = []
        while len(ks) - 1 < target:
            k = int(np.argmax(np.diff(ks)))
            mid = 0.5 * (ks[k] + ks[k + 1])
            ks.insert(k + 1, mid)
            new.append(mid)
        if new:
            out = insert_knots(out, u_new=new) if direction == "u" else insert_knots(out, v_new=new)
    return out


def greville(knots: np.ndarray, p: int) -> np.ndarray:
    n = len(knots) - p - 1
    return np.array([knots[i + 1 : i + p + 1].mean() for i in range(n)]) if p else knots[:n]


def _collocation_matrix(knots: np.ndarray, p: int, x: np.ndarray) -> np.ndarray:
    span, ders = basis_ders(x, knots, p, 0)
    n = len(knots) - p - 1
    b = np.zeros((len(x), n))
    for a in range(p + 1):
        b[np.arange(len(x)), span - p + a] = ders[0, a]
    return b


def _reparam_axis0(pw: np.ndarray, knots: np.ndarray, p: int, p_new: int):
    """Clamped representation of degree ``p_new`` on the same domain (exact up to rounding)."""
    lo, hi = float(knots[p]), float(knots[-p - 1])
    vals, counts = np.unique(np.round(knots, 13), return_counts=True)
    interior = [(v, c) for v, c in zip(vals, counts, strict=True) if lo + 1e-12 < v < hi - 1e-12]
    if any(c > p for _, c in interior):
        raise ValueError("interior knot multiplicity above the degree (discontinuous surface)")
    new = [lo] * (p_new + 1)
    for v, c in interior:
        new += [float(v)] * int(c + p_new - p)
    new += [hi] * (p_new + 1)
    new_k = np.array(new)
    g = greville(new_k, p_new)
    b_old = _collocation_matrix(knots, p, g)
    b_new = _collocation_matrix(new_k, p_new, g)
    flat = pw.reshape(pw.shape[0], -1)
    sol = np.linalg.solve(b_new, b_old @ flat)
    return sol.reshape((len(g),) + pw.shape[1:]), new_k


def is_clamped(knots: np.ndarray, p: int) -> bool:
    tol = knot_tol(knots)
    return bool(np.ptp(knots[: p + 1]) < tol and np.ptp(knots[-p - 1 :]) < tol)


def clamp_and_elevate(patch: Patch, min_degree: int = 0, min_degree_v: int | None = None) -> Patch:
    """Clamped representation on the same domain with degree ``max(degree, min_degree)`` in u
    and ``max(degree, min_degree_v)`` in v (``min_degree`` when not given). Directions that are
    already clamped and of sufficient degree are kept."""
    pw, uk, vk, p, q = _homogeneous(patch), patch.uknots, patch.vknots, patch.p, patch.q
    pn = max(p, min_degree)
    qn = max(q, min_degree if min_degree_v is None else min_degree_v)
    if pn != p or not is_clamped(uk, p):
        pw, uk = _reparam_axis0(pw, uk, p, pn)
    if qn != q or not is_clamped(vk, q):
        t, vk = _reparam_axis0(np.swapaxes(pw, 0, 1), vk, q, qn)
        pw = np.swapaxes(t, 0, 1)
    return _from_homogeneous(pw, uk, vk, pn, qn)


def _extend_axis0(pw: np.ndarray, knots: np.ndarray, p: int, lo: float, hi: float):
    """The same B-spline on the larger domain [lo, hi] along axis 0: the first and last spans'
    polynomials continue (the clamped end knots move out), solved by collocation at the new
    Greville abscissae (exact up to rounding: the extended surface is in the new space)."""
    k = np.asarray(knots, float).copy()
    n = len(k) - p - 1
    if lo < k[p]:
        k[: p + 1] = lo
    if hi > k[n]:
        k[n:] = hi
    g = greville(k, p)
    b_old = _collocation_matrix(np.asarray(knots, float), p, g)  # extrapolates outside
    b_new = _collocation_matrix(k, p, g)
    flat = pw.reshape(pw.shape[0], -1)
    sol = np.linalg.solve(b_new, b_old @ flat)
    return sol.reshape(pw.shape), k


def extend_domain(patch: Patch, u_lo: float, u_hi: float, v_lo: float, v_hi: float) -> Patch:
    """The same surface on a parameter box that also contains ``[u_lo, u_hi] x [v_lo, v_hi]``
    (only directions that need it change; the patch must be clamped there). A face whose
    trimming curves leave its surface's box is evaluated there by extrapolation; extending the
    box makes those parameters part of the spline (report 29, SimJEB 248, 121)."""
    pw, uk, vk = _homogeneous(patch), patch.uknots, patch.vknots
    (u0, u1), (v0, v1) = patch.u_range, patch.v_range
    if u_lo < u0 or u_hi > u1:
        pw, uk = _extend_axis0(pw, uk, patch.p, min(u_lo, u0), max(u_hi, u1))
    if v_lo < v0 or v_hi > v1:
        t, vk = _extend_axis0(np.swapaxes(pw, 0, 1), vk, patch.q, min(v_lo, v0), max(v_hi, v1))
        pw = np.swapaxes(t, 0, 1)
    return _from_homogeneous(pw, uk, vk, patch.p, patch.q)


def _raised(pw: np.ndarray, knots: np.ndarray, p: int, x: float) -> tuple[np.ndarray, np.ndarray]:
    """Knot ``x`` with multiplicity ``p`` (exact insertion along axis 0)."""
    while int(np.sum(np.abs(knots - x) <= knot_tol(knots))) < p:
        pw, knots = _insert_one(pw, knots, p, x)
    return pw, knots


def _inner(knots: np.ndarray) -> np.ndarray:
    """The distinct interior knots of a clamped knot vector, not rounded."""
    tol = knot_tol(knots)
    k = np.unique(knots[(knots > knots[0] + tol) & (knots < knots[-1] - tol)])
    return k[np.r_[True, np.diff(k) > tol]] if len(k) else k


def _strip_change(old: np.ndarray, new: np.ndarray, knots: np.ndarray, q: int) -> float:
    """Bound of ``|S_new - S_old|`` for two strips of one Bezier span along axis 0 and the same
    clamped knots along axis 1 (homogeneous poles): with ``X' = X + dX``, ``w' = w + dw``

        X'/w' - X/w = (dX w - X dw) / (w w'),

    the numerator in exact Bernstein form over the least weights. The two terms nearly cancel for
    circular arcs (their weights differ, their points do not), so they are not bounded apart."""
    if old[..., 3].min() <= 0 or new[..., 3].min() <= 0:
        return math.inf
    t, k = np.swapaxes(np.concatenate([old, new], axis=2), 0, 1), knots
    for x in _inner(knots):
        t, k = _raised(t, k, q, float(x))
    B = np.stack([t[i : i + q + 1] for i in range(0, len(t) - 1, q)])
    c = (B[..., :3] / B[..., 3:4]).reshape(-1, 3).mean(0)
    X, w = B[..., :3] - c * B[..., 3:4], B[..., 3]
    dX, dw = B[..., 4:7] - c * B[..., 7:8] - X, B[..., 7] - w
    num = np.linalg.norm(product(dX, w) - product(X, dw), axis=-1)
    axes = (1, 2)
    return float((num.max(axes) / (w.min(axes) * B[..., 7].min(axes))).max())


def _drop_end_axis0(
    pw: np.ndarray, knots: np.ndarray, p: int, other: tuple, width_mm: float, tol_mm: float
):
    """``without_end_slivers`` for the first span of axis 0 (homogeneous poles, clamped knots;
    ``other``: knots and degree of axis 1): ``(poles, knots, change bound)`` or ``None``."""
    inner = _inner(knots)
    if p < 1 or not len(inner):
        return None
    x, lo = float(inner[0]), float(knots[0])
    full, fk = _raised(pw, knots, p, x)
    strip = full[: p + 1]  # the first span's Bezier form
    if int(np.sum(np.abs(fk - x) <= knot_tol(knots))) != p or (strip[..., 3] <= 0).any():
        return None
    X = strip[..., :3] / strip[..., 3:]
    if float(np.linalg.norm(np.diff(X, axis=0), axis=2).sum(0).max()) > width_mm:
        return None
    new, nk = _extend_axis0(full[p:], np.r_[x, fk[p + 1 :]], p, lo, float(fk[-1]))
    dev = _strip_change(strip, _raised(new, nk, p, x)[0][: p + 1], *other)
    return (new, nk, dev) if dev <= tol_mm else None


def without_end_slivers(
    patch: Patch, axes: str, width_mm: float, tol_mm: float
) -> tuple[Patch, float]:
    """``patch`` (clamped) without its narrow end spans, and a bound of the change in mm.

    CAD files hold surfaces whose first or last knot span is microns wide, joined with full
    multiplicity (SimJEB 248: v knots -1.8e-5, 0, 1). Such a strip has poles of its own, which a
    morph moves independently of the face: an edge residual within its budget turns the strip by
    up to 90 degrees. Here the neighbouring span's polynomial continues over the strip instead
    (same domain, same parameters). A span goes only when its control polygons are shorter than
    ``width_mm`` and the surface changes by at most ``tol_mm`` (bound from the control points)."""
    pw, uk, vk, worst = _homogeneous(patch), patch.uknots, patch.vknots, 0.0

    def ends(a, k, p, other):
        nonlocal worst
        for flip in (False, True):
            b, q = (a[::-1], -k[::-1]) if flip else (a, k)
            while (r := _drop_end_axis0(b, q, p, other, width_mm, tol_mm - worst)) is not None:
                b, q = r[0], r[1]
                worst += r[2]
            a, k = (b[::-1], -q[::-1]) if flip else (b, q)
        return a, k

    if "u" in axes:
        pw, uk = ends(pw, uk, patch.p, (vk, patch.q))
    if "v" in axes:
        t, vk = ends(np.swapaxes(pw, 0, 1), vk, patch.q, (uk, patch.p))
        pw = np.swapaxes(t, 0, 1)
    return _from_homogeneous(pw, uk, vk, patch.p, patch.q), worst


__all__ = [
    "Patch",
    "basis_ders",
    "clamp_and_elevate",
    "distinct_spans",
    "extend_domain",
    "greville",
    "insert_knots",
    "is_clamped",
    "project_points",
    "refine_to_spans",
    "without_end_slivers",
]
