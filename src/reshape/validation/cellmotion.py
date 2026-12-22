"""Exact local motion bounds of morphed B-spline faces on their Bezier cells (S4, 1.5).

A morphed B-spline face has the nominal patch ``S`` and the result ``S' = S + D`` with the same
knots, degrees and weights (``Patch.with_poles``). Both split into the same rational Bezier
cells (knot insertion to full multiplicity: exact, ``face_cells``), kept in homogeneous
coordinates ``[w X', w, w dQ]``: ``X'`` the result control points, ``dQ = X' - X`` the
displacement ones. With every Bezier weight positive (checked):

- **pairwise** (``cell_delta``): ``D = sum B_k w_k dQ_k / sum B_k w_k`` lies in the convex hull
  of the cell's ``dQ``, so for cells ``a`` of face f and ``b`` of face g, ``|D_f(x) - D_g(y)| <=
  max_kl |dQ^a_k - dQ^b_l|`` (bounded by the boxes of the two hulls). Nearby regions of two faces
  move together, so this is far below the global range ``max_ij |dP^f_i - dP^g_j|``.
- **Lipschitz** (``FaceLipschitz``): ``L`` with ``|D(x) - D(y)| <= L |S(x) - S(y)|`` for all x, y
  of the face (the 3D metric of the base face, not the parameters). On a rectangle of cells (one
  cell, or the smallest rectangle holding two cells at most ``WINDOW`` apart) ``S_u = A_u / w^2``
  with the Bernstein coefficients ``c_k`` of ``A_u = X_u w - X w_u`` in a circular cone ``(a_u,
  theta_u)``; ``a_u . S_u >= min_k a_u . c_k / max w^2 = mu_u`` and ``|D_u| <= max_k |e_k| / min
  w^2 = M_u`` (``e_k`` those of the displacement; ``w^2`` bounded by its own coefficients), in the
  global parameters. The path from x along u, then along v, gives ``S(y) - S(x) = a + b``, ``a``
  in the u cone with ``|a| >= mu_u |du|``, ``b`` in the v cone with ``|b| >= mu_v |dv|``, at an
  angle of at least ``gamma = min(phi, pi - phi) - theta_u - theta_v``: ``|a + b|^2 >= (1 - cos
  gamma)(|a|^2 + |b|^2)``, while ``|D(y) - D(x)| <= M_u |du| + M_v |dv|``, so (Cauchy-Schwarz)
  ``L <= sqrt((M_u / mu_u)^2 + (M_v / mu_v)^2) / sqrt(1 - cos gamma)``. Any two cells, also
  farther apart: ``cell_delta / gap``, ``gap`` the separation of their base control hulls (boxes
  or the centroid axis); cell pairs whose centroids are more than ``R`` apart: the face's
  displacement range over ``R - 2 diag`` (``R`` chosen so that this is ``L_FLOOR``). A pair takes
  the smallest of the bounds that apply.
- **collapsed rows** (sphere poles, cone apexes: a boundary row of the nominal poles is one
  point, so the derivative along it vanishes with the parameter metric): that derivative is
  divided by the parameter distance ``U`` to the row, ``S_v / U``, which stays regular (Bernstein
  division on the cells at the row, exact: ``sum_k c_k B^n_k(s) / s = sum_{k>=1} c_k (n / k)
  B^{n-1}_{k-1}(s)`` when ``c_0 = 0``), and the path argument runs with ``b = U_y int S_v / U``;
  the bound only uses the ratio ``|D_v| / (a . S_v)``, in which ``U`` cancels (so rows at both
  ends, a whole sphere, are no different). The displacement row must collapse as well, so that
  the pole stays one point. Two cells at the row: also the path through the pole, ``x - y = (x -
  p) - (y - p)``, each in its cell's ``S_u`` cone, with ``gamma`` the angle between the two cones
  less their half-angles. A row within ``SNAP_MM`` of a point (STEP data rarely collapses
  exactly) is snapped to its centroid in the nominal poles, and its displacement to its mean
  (a morph may open a pole slightly); the surfaces then move by at most the snap distances
  ``s_S``, ``s_D`` (convex hull), so the bound holds up to an additive ``2 (L s_S + s_D)``
  (``info["additive_mm"]``; callers refuse a bound whose additive error is not small).

Everything is computed from control points (convex hull property of the Bernstein form), so
the bounds are exact up to floating point; no samples are used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.bernstein import product
from ..geometry.bspline import Patch
from .hullcells import _children
from .trimdomain import _in_domain

ROW_REL = 1e-9  # a collapsed row: control points within this fraction of the face size
SNAP_MM = 1e-6  # ... or within this distance (snapped; the additive error is reported)
ZERO_REL = 1e-9  # a vanishing hodograph row (relative to the cell's largest coefficient)
WINDOW = 3  # rectangles of two cells up to WINDOW apart
MAX_CELLS = 16_384  # cells of one level
FAR_PAIRS = 1_500_000  # explicit cell pairs of one level
LIP_WORK = 150_000  # work units (cells of all levels, explicit pairs, cells of unions) per face
L_FLOOR = 0.02  # pairs beyond R are bounded by at least this (R chosen accordingly)
L_STOP = 0.15  # no finer level once the bound is this small
ANGLE_EPS = 1e-9
CHUNK = 50_000


@dataclass(frozen=True, slots=True, eq=False)
class FaceCells:
    """Bezier cells of a morphed B-spline face: homogeneous nets ``(n, a, b, 7)`` (``w X'``,
    ``w``, ``w dQ``), (u, v) rectangles, grid indices, collapsed rows ``(u0, u1, v0, v1)`` of the
    nominal poles (``pole``) and whether the displacement collapses there as well (``closed``),
    the face's parameter box and size."""

    P: np.ndarray
    rect: np.ndarray
    gi: np.ndarray
    gj: np.ndarray
    ni: int
    nj: int
    pole: tuple[bool, bool, bool, bool]
    closed: tuple[bool, bool, bool, bool]
    box: tuple[float, float, float, float]
    size: float
    snap: tuple[float, float] = (0.0, 0.0)  # largest snap of a base / displacement row (mm)
    wrap: tuple[bool, bool] = (False, False)  # closed seam in u / v (base and result)

    @property
    def dQ(self) -> np.ndarray:
        """Displacement control points ``(n, a * b, 3)``."""
        return (self.P[..., 4:7] / self.P[..., 3:4]).reshape(len(self.P), -1, 3)


def _insert(pw: np.ndarray, knots: np.ndarray, p: int, x: float) -> tuple[np.ndarray, np.ndarray]:
    """Boehm insertion of ``x`` along axis 0 (``geometry.bspline._insert_one``, any channels)."""
    k = int(np.clip(np.searchsorted(knots, x, side="right") - 1, p, len(knots) - p - 2))
    s = int(np.sum(knots == x))
    n = pw.shape[0]
    out = np.empty((n + 1,) + pw.shape[1:])
    out[: k - p + 1] = pw[: k - p + 1]
    out[k - s + 1 :] = pw[k - s :]
    for i in range(k - p + 1, k - s + 1):
        a = (x - knots[i]) / (knots[i + p] - knots[i])
        out[i] = a * pw[i] + (1.0 - a) * pw[i - 1]
    return out, np.insert(knots, k + 1, x)


def _breakpoints(knots: np.ndarray, p: int) -> np.ndarray:
    a, b = float(knots[p]), float(knots[-p - 1])
    return np.unique(knots[(knots > a) & (knots < b)])


def _full(pw: np.ndarray, knots: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    for x in _breakpoints(knots, p):
        for _ in range(p - int(np.sum(knots == x))):
            pw, knots = _insert(pw, knots, p, float(x))
    return pw, knots


def _clamped(knots: np.ndarray, p: int) -> bool:
    return bool((knots[: p + 1] == knots[0]).all() and (knots[-p - 1 :] == knots[-1]).all())


def face_cells(nominal: Patch, morphed: Patch) -> FaceCells | None:
    """The Bezier cells of a morphed face (``None``: knots, degrees or weights differ, a knot
    vector is not clamped or a Bezier weight is not positive)."""
    P0, P1 = nominal, morphed
    if (P0.p, P0.q) != (P1.p, P1.q) or P0.poles.shape != P1.poles.shape:
        return None
    if not (np.array_equal(P0.uknots, P1.uknots) and np.array_equal(P0.vknots, P1.vknots)
            and np.array_equal(P0.weights, P1.weights)):  # fmt: skip
        return None
    p, q = P0.p, P0.q
    if p < 1 or q < 1 or not (_clamped(P0.uknots, p) and _clamped(P0.vknots, q)):
        return None
    X0, X1, size = P0.poles.copy(), P1.poles.copy(), 0.0
    size = float(np.ptp(X0.reshape(-1, 3), axis=0).max()) or 1.0
    tol = max(ROW_REL * size, SNAP_MM)
    pole, closed, s_S, s_D = [], [], 0.0, 0.0
    for sl in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1)):
        r0, dr = X0[sl], X1[sl] - X0[sl]
        c0, cd = r0.mean(0), dr.mean(0)
        e0 = float(np.linalg.norm(r0 - c0, axis=1).max())
        ed = float(np.linalg.norm(dr - cd, axis=1).max())
        is_pole = e0 <= tol
        pole.append(bool(is_pole))
        closed.append(bool(is_pole))
        if is_pole and e0 > 0.0:
            X0[sl] = c0
            s_S = max(s_S, e0)
        if is_pole and ed > 0.0:  # the displacement row snapped too: an additive error
            X1[sl] = X0[sl] + cd
            s_D = max(s_D, ed)
        elif is_pole:
            X1[sl] = X0[sl] + dr
    w = P0.weights[..., None]
    pw = np.concatenate([w * X1, w, w * (X1 - X0)], axis=2)
    pw, uk = _full(pw, P0.uknots.astype(float), p)
    pw = np.swapaxes(pw, 0, 1)
    pw, vk = _full(pw, P0.vknots.astype(float), q)
    pw = np.swapaxes(pw, 0, 1)
    ub = np.concatenate([[uk[p]], _breakpoints(uk, p), [uk[-p - 1]]])
    vb = np.concatenate([[vk[q]], _breakpoints(vk, q), [vk[-q - 1]]])
    nets, rect, gi, gj = [], [], [], []
    for i, u0 in enumerate(ub[:-1]):
        ku = int(np.searchsorted(uk, u0, side="right") - 1)
        for j, v0 in enumerate(vb[:-1]):
            kv = int(np.searchsorted(vk, v0, side="right") - 1)
            nets.append(pw[ku - p : ku + 1, kv - q : kv + 1])
            rect.append((u0, ub[i + 1], v0, vb[j + 1]))
            gi.append(i)
            gj.append(j)
    P = np.stack(nets)
    if not (P[..., 3] > 0).all():
        return None
    wrap = (bool(np.abs(X0[0] - X0[-1]).max() <= tol and np.abs(X1[0] - X1[-1]).max() <= tol),
            bool(np.abs(X0[:, 0] - X0[:, -1]).max() <= tol
                 and np.abs(X1[:, 0] - X1[:, -1]).max() <= tol))  # fmt: skip
    return FaceCells(P, np.asarray(rect, float), np.asarray(gi), np.asarray(gj), len(ub) - 1,
                     len(vb) - 1, tuple(pole), tuple(closed), (ub[0], ub[-1], vb[0], vb[-1]),
                     size, (s_S, s_D), wrap)  # fmt: skip


# -- pairwise bound --------------------------------------------------------------------------


def dq_boxes(dQ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boxes ``(lo, hi)`` of the displacement control points ``(n, K, 3)``."""
    return dQ.min(1), dQ.max(1)


def cell_delta(lo_a, hi_a, lo_b, hi_b) -> np.ndarray:
    """Per pair: bound of ``max |d_a - d_b|`` over the two displacement boxes."""
    d = np.maximum(np.abs(hi_a - lo_b), np.abs(hi_b - lo_a))
    return np.sqrt((d * d).sum(-1))


def cell_of(fc: FaceCells, uv: np.ndarray) -> np.ndarray:
    """Level-0 cell index of each (u, v) (clipped into the face's parameter box)."""
    u0s, v0s = np.unique(fc.rect[:, 0]), np.unique(fc.rect[:, 2])
    i = np.clip(np.searchsorted(u0s, uv[:, 0], side="right") - 1, 0, fc.ni - 1)
    j = np.clip(np.searchsorted(v0s, uv[:, 1], side="right") - 1, 0, fc.nj - 1)
    grid = np.full((fc.ni, fc.nj), -1)
    grid[fc.gi, fc.gj] = np.arange(len(fc.gi))
    return grid[i, j]


# -- Lipschitz bound -------------------------------------------------------------------------


def _hodo(P4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bernstein coefficients (unflattened) of ``X_u w - X w_u`` and ``X_v w - X w_v``."""
    X, w = P4[..., :3], P4[..., 3]
    a, b = P4.shape[1], P4.shape[2]
    Xu, wu = (a - 1) * (X[:, 1:] - X[:, :-1]), (a - 1) * (w[:, 1:] - w[:, :-1])
    Xv, wv = (b - 1) * (X[:, :, 1:] - X[:, :, :-1]), (b - 1) * (w[:, :, 1:] - w[:, :, :-1])
    return product(Xu, w) - product(X, wu), product(Xv, w) - product(X, wv)


def _divide(C: np.ndarray, axis: int, at_end: bool) -> np.ndarray:
    """Bernstein coefficients of ``f / s`` (``at_end``: ``f / (1 - s)``) along ``axis`` of
    ``C`` ``(n, ...)`` when ``f`` vanishes on that side (its first, resp. last, row is zero)."""
    C = np.moveaxis(C, axis, 1)
    n = C.shape[1] - 1
    k = np.arange(n + 1, dtype=float)
    shape = (1, n, *([1] * (C.ndim - 2)))
    out = C[:, :n] * (n / (n - k[:n])).reshape(shape) if at_end else C[:, 1:] * (
        n / k[1:]).reshape(shape)  # fmt: skip
    return np.moveaxis(out, 1, axis)


@dataclass(frozen=True, slots=True)
class _Deriv:
    """Per cell, one parameter direction: the Bernstein coefficients of the base derivative's
    numerator (``C``: ``(n, K, 3)``, scaled per cell, padded by repetition), the largest
    coefficient norm of the displacement's numerator on the same scale (``E``) and ``ok`` (False:
    no bound, e.g. a pole that opens). ``S_u = A_u / w^2`` and ``D_u = E_u / w^2`` share the
    denominator, so ``|D_u| <= (max_k |e_k| / min_k a . c_k) a . S_u`` for any axis ``a``."""

    C: np.ndarray
    E: np.ndarray
    ok: np.ndarray


def _derivs(fc: FaceCells, P: np.ndarray) -> tuple[_Deriv, _Deriv]:
    """``S_u`` and ``S_v`` data of the cells; on a cell at a collapsed row the derivative along
    the row is divided by the parameter distance to it (see the module doc). The ratio of the
    displacement's derivative to the base's does not depend on the scale of a cell, so cells of
    any size and parameter range combine."""
    n = len(P)
    base = np.concatenate([P[..., :3] - P[..., 4:7], P[..., 3:4]], axis=-1)
    disp = np.concatenate([P[..., 4:7], P[..., 3:4]], axis=-1)
    Au, Av = _hodo(base)
    Eu, Ev = _hodo(disp)
    out = []
    for d, (A, E) in enumerate(((Au, Eu), (Av, Ev))):
        # rows that kill this derivative: v rows for S_u (u runs along them), u rows for S_v
        lo_p, hi_p = (fc.pole[2], fc.pole[3]) if d == 0 else (fc.pole[0], fc.pole[1])
        lo_c, hi_c = (fc.closed[2], fc.closed[3]) if d == 0 else (fc.closed[0], fc.closed[1])
        ok = np.ones(n, bool)
        C = A.reshape(n, -1, 3).copy()
        Em = np.linalg.norm(E.reshape(n, -1, 3), axis=2).max(1)
        if lo_p or hi_p:
            ax = 1 if d == 0 else 0  # the axis (of one cell's coefficients) across the row
            for c in range(n):  # cells at a row: their coefficient row there vanishes
                a_, e_ = A[c], E[c]
                ref = max(float(np.abs(a_).max()), 1e-300)
                eref = ZERO_REL * max(float(np.abs(e_).max()), ref)
                cut = False
                for at_end, is_p, is_c in ((False, lo_p, lo_c), (True, hi_p, hi_c)):
                    row_a = np.take(a_, -1 if at_end else 0, axis=ax)
                    if not is_p or np.abs(row_a).max() > ZERO_REL * ref:
                        continue  # not at this row (the derivative does not vanish there)
                    if not is_c or np.abs(np.take(e_, -1 if at_end else 0, axis=ax)).max() > eref:
                        ok[c] = False
                        break
                    a_ = _divide(a_[None], ax + 1, at_end)[0]
                    e_ = _divide(e_[None], ax + 1, at_end)[0]
                    cut = True
                if cut and ok[c]:
                    a_, e_ = a_.reshape(-1, 3), e_.reshape(-1, 3)
                    C[c] = np.concatenate([a_, np.repeat(a_[:1], C.shape[1] - len(a_), axis=0)])
                    Em[c] = float(np.linalg.norm(e_, axis=1).max())
        scale = np.maximum(np.linalg.norm(C, axis=2).max(1), 1e-300)
        out.append(_Deriv(C / scale[:, None, None], Em / scale, ok))
    return out[0], out[1]


def _cone(C: np.ndarray):
    """Circular cones of the coefficient sets ``(m, K, 3)``: unit axis and half-angle (inf when
    a vector is zero)."""
    nrm = np.linalg.norm(C, axis=2)
    scale = np.maximum(nrm.max(1, keepdims=True), 1e-300)
    zero = (nrm <= 1e-13 * scale).any(1)
    unit = C / np.where(nrm > 0, nrm, 1.0)[..., None]
    s = unit.sum(1)
    sn = np.linalg.norm(s, axis=1)
    axis = s / np.where(sn > 0, sn, 1.0)[:, None]
    cos = np.einsum("nkj,nj->nk", unit, axis).min(1)
    theta = np.arccos(np.clip(cos, -1.0, 1.0))
    theta[zero | (sn <= 1e-12)] = np.inf
    return axis, theta


def _rho(D: _Deriv, g: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """``max over the cells g (m, k) of E / min_k axis . c_k`` (inf where not positive)."""
    proj = np.einsum("mgkj,mj->mgk", D.C[g], axis).min(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(proj > 0, D.E[g] / np.where(proj > 0, proj, 1.0), np.inf)
    return r.max(1)


def _bound(r1, r2, gam, ok) -> np.ndarray:
    """``sqrt(r1^2 + r2^2) / sqrt(1 - cos gamma)`` where ``ok``, else inf."""
    ok = ok & np.isfinite(r1) & np.isfinite(r2) & np.isfinite(gam) & (gam > 0)
    out = np.full(len(ok), np.inf)
    if ok.any():
        f = 1.0 - np.maximum(np.cos(gam[ok]), 0.0)
        out[ok] = np.sqrt(r1[ok] ** 2 + r2[ok] ** 2) / np.sqrt(f)
    return out


def _union_L(du: _Deriv, dv: _Deriv, groups: np.ndarray) -> np.ndarray:
    """Lipschitz bound over each union of cells ``groups`` ``(m, g)`` (a parameter rectangle)."""
    m = len(groups)
    out = np.full(m, np.inf)
    step = max(1, CHUNK // max(groups.shape[1], 1))
    for s0 in range(0, m, step):
        g = groups[s0 : s0 + step]
        au, tu = _cone(du.C[g].reshape(len(g), -1, 3))
        av, tv = _cone(dv.C[g].reshape(len(g), -1, 3))
        phi = np.arccos(np.clip(np.einsum("nj,nj->n", au, av), -1.0, 1.0))
        gam = np.minimum(phi, math.pi - phi) - tu - tv - ANGLE_EPS
        ok = du.ok[g].all(1) & dv.ok[g].all(1)
        out[s0 : s0 + len(g)] = _bound(_rho(du, g, au), _rho(dv, g, av), gam, ok)
    return out


def _through_pole_L(D: _Deriv, a: np.ndarray, b: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Path through the pole for cells ``a``, ``b`` at the same collapsed row: ``D`` the
    derivative across the row (paths from the pole), ``ok`` per pair (the displacement row
    collapses: ``D(p)`` is one point)."""
    ax_a, th_a = _cone(D.C[a])
    ax_b, th_b = _cone(D.C[b])
    psi = np.arccos(np.clip(np.einsum("nj,nj->n", ax_a, ax_b), -1.0, 1.0))
    gam = psi - th_a - th_b - ANGLE_EPS
    ra, rb = _rho(D, a[:, None], ax_a), _rho(D, b[:, None], ax_b)
    return _bound(ra, rb, gam, ok & D.ok[a] & D.ok[b])


def _gap(Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
    """Lower bound of the distance between the hulls of point sets ``(m, K, 3)`` (largest of
    the box gap and the centroid-axis gap; 0 when they overlap)."""
    box = np.maximum(Xa.min(1) - Xb.max(1), Xb.min(1) - Xa.max(1)).max(1)
    d = Xb.mean(1) - Xa.mean(1)
    n = np.linalg.norm(d, axis=1)
    d = d / np.where(n > 0, n, 1.0)[:, None]
    ax = np.einsum("nkj,nj->nk", Xb, d).min(1) - np.einsum("nkj,nj->nk", Xa, d).max(1)
    return np.maximum(np.maximum(box, ax), 0.0)


class FaceLipschitz:
    """Exact Lipschitz bound of a morphed face's displacement in the 3D metric of the base face
    (see the module doc), over the cells inside the trimmed domain (``trim``: the face's
    ``FacePatches``, conservative). Levels are refined (every cell halved in u and v) while the
    bound improves, within ``work_cap`` work units; the smallest bound of any level holds."""

    def __init__(self, fc: FaceCells, trim=None, work_cap: float = LIP_WORK) -> None:
        self.fc, self.trim, self.work_cap = fc, trim, work_cap
        self._L: tuple[float, dict] | None = None

    def bound(self) -> tuple[float, dict]:
        if self._L is None:
            self._L = self._compute()
        return self._L

    def _compute(self) -> tuple[float, dict]:
        fc = self.fc
        P, rect, gi, gj, ni, nj = fc.P, fc.rect, fc.gi, fc.gj, fc.ni, fc.nj
        best, info, work, stall = math.inf, {"levels": []}, 0, 0
        for level in range(8):
            if len(P) > MAX_CELLS or work + len(P) > self.work_cap:
                info["stopped"] = "cell or work cap"
                break
            work += len(P)
            try:
                L, part = self._level(P, rect, gi, gj, ni, nj, self.work_cap - work)
            except (ValueError, FloatingPointError, MemoryError) as exc:
                info["failed"] = f"{type(exc).__name__}: {exc}"
                break
            work += part.get("pairs", 0)
            info["levels"].append({"level": level, "cells": int(len(P)), "L": L, **part})
            stall = math.isfinite(best) and not L < 0.9 * best
            best = min(best, L)
            if best <= L_STOP or stall or part.get("opens"):
                break
            P, rect = _children(P, rect)
            gi = (2 * gi[:, None] + np.array([0, 0, 1, 1])[None]).ravel()
            gj = (2 * gj[:, None] + np.array([0, 1, 0, 1])[None]).ravel()
            ni, nj = 2 * ni, 2 * nj
        info["work"] = work
        lb = best if math.isfinite(best) else 0.0
        info["additive_mm"] = 2.0 * (lb * fc.snap[0] + fc.snap[1])
        return best, info

    def _level(self, P, rect, gi, gj, ni, nj, work_left) -> tuple[float, dict]:
        fc = self.fc
        n = len(P)
        inside = np.ones(n, bool)
        if self.trim is not None and len(self.trim.trim):
            inside = _in_domain(rect, np.zeros((n, 2)), self.trim)
        ins = np.flatnonzero(inside)
        part: dict = {"cells_inside": int(len(ins))}
        if not len(ins):
            return 0.0, part
        du, dv = _derivs(fc, P)
        if not (du.ok[ins].all() and dv.ok[ins].all()):  # no finer level helps
            return math.inf, {**part, "opens": True}
        grid = np.full((ni, nj), -1)
        grid[gi, gj] = np.arange(n)
        Xb = ((P[..., :3] - P[..., 4:7]) / P[..., 3:4]).reshape(n, -1, 3)
        lo, hi = dq_boxes((P[..., 4:7] / P[..., 3:4]).reshape(n, -1, 3))
        L = float(_union_L(du, dv, ins[:, None]).max())
        part["L_cells"] = L
        if not math.isfinite(L):
            return L, part
        rows = (gi == 0, gi == ni - 1, gj == 0, gj == nj - 1)

        def pair_L(a, b, groups=None, below=0.0):
            """Per pair the smallest bound that applies; pairs whose cheap bound is already at
            most ``below`` are not refined (they cannot raise the maximum)."""
            gap = _gap(Xb[a], Xb[b])
            dl = cell_delta(lo[a], hi[a], lo[b], hi[b])
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(gap > 0, dl / np.where(gap > 0, gap, 1.0), np.where(dl > 0, np.inf, 0))
            if groups is not None:
                hard = r > below
                if hard.any():
                    r[hard] = np.minimum(r[hard], _union_L(du, dv, groups[hard]))
                    part["union_cells"] = part.get("union_cells", 0) + int(groups[hard].size)
            for side, row in enumerate(rows):
                both = row[a] & row[b] & (r > below)
                if fc.pole[side] and both.any():
                    D, A_ = (du, dv) if side < 2 else (dv, du)  # paths along u from a u row
                    x, y = a[both], b[both]
                    tp = _through_pole_L(D, x, y, A_.ok[x] & A_.ok[y])
                    r[both] = np.minimum(r[both], tp)
                    # ... or the strip of cells between them along the row
                    for t in np.flatnonzero(both & (r > below))[:256]:
                        if side < 2:
                            j0, j1 = sorted((int(gj[a[t]]), int(gj[b[t]])))
                            strip = grid[gi[a[t]], j0 : j1 + 1]
                        else:
                            i0, i1 = sorted((int(gi[a[t]]), int(gi[b[t]])))
                            strip = grid[i0 : i1 + 1, gj[a[t]]]
                        r[t] = min(r[t], float(_union_L(du, dv, strip[None])[0]))
            return r

        # pairs within WINDOW (across a closed seam too): also the smallest rectangle holding both
        wu, wv = fc.wrap
        n_pairs = 0
        for di in range(WINDOW + 1):
            for dj in range(-WINDOW, WINDOW + 1):
                if (di == 0 and dj <= 0) or (wu and di >= ni) or (wv and abs(dj) >= nj):
                    continue
                i0, j0 = gi[ins], gj[ins]
                i1, j1 = i0 + di, j0 + dj
                keep = ((i1 < ni) | wu) & (((j1 >= 0) & (j1 < nj)) | wv)
                a = ins[keep]
                b = grid[i1[keep] % ni, j1[keep] % nj]
                sel = inside[b] & (b != a)
                a, b = a[sel], b[sel]
                if not len(a):
                    continue
                jlo = gj[a] + min(dj, 0)
                ii = (gi[a][:, None, None] + np.arange(di + 1)[None, :, None]) % ni
                jj = (jlo[:, None, None] + np.arange(abs(dj) + 1)[None, None, :]) % nj
                groups = grid[ii, jj].reshape(len(a), -1)
                r = pair_L(a, b, groups, L)
                if float(r.max()) > part.get("L_window", 0.0):
                    k = int(np.argmax(r))
                    part["L_window"] = float(r[k])
                    part["worst_window"] = (di, dj, int(gi[a[k]]), int(gj[a[k]]))
                L = max(L, float(r.max()))
                n_pairs += len(a)
        # farther pairs within R; beyond R the range bound is at most max(L, L_FLOOR)
        rng = float(cell_delta(lo[ins].min(0), hi[ins].max(0), lo[ins].min(0), hi[ins].max(0)))
        diag = np.linalg.norm(Xb.max(1) - Xb.min(1), axis=1)
        L_beyond = max(L, L_FLOOR)
        dmax = 2.0 * float(diag[ins].max())
        R = dmax + rng / L_beyond
        tree = cKDTree(Xb[ins].mean(1))
        cap = min(FAR_PAIRS, max(work_left, 0))
        cnt = (int(tree.count_neighbors(tree, R)) - len(ins)) // 2
        while cnt > cap and R > 1.5 * dmax:  # fewer explicit pairs, a weaker bound beyond R
            R = max(0.5 * (R + dmax), 1.25 * dmax) if R > 2.5 * dmax else 1.0 * dmax
            cnt = (int(tree.count_neighbors(tree, R)) - len(ins)) // 2
        if cnt > cap or not R > dmax:
            return math.inf, {**part, "why": f"{cnt} cell pairs within {R:.3g} mm"}
        L_beyond = max(L_beyond, rng / (R - dmax))
        pairs = tree.query_pairs(R, output_type="ndarray")
        if len(pairs):
            a, b = ins[pairs[:, 0]], ins[pairs[:, 1]]
            di, dj = np.abs(gi[a] - gi[b]), np.abs(gj[a] - gj[b])
            di = np.minimum(di, ni - di) if wu else di
            dj = np.minimum(dj, nj - dj) if wv else dj
            far = (di > WINDOW) | (dj > WINDOW)
            a, b = a[far], b[far]
            for s0 in range(0, len(a), CHUNK):
                r = pair_L(a[s0 : s0 + CHUNK], b[s0 : s0 + CHUNK], below=L)
                if len(r):
                    L = max(L, float(r.max()))
                    part["L_far"] = max(part.get("L_far", 0.0), float(r.max()))
            n_pairs += len(a)
        part["pairs"] = n_pairs + part.pop("union_cells", 0)
        return max(L, L_beyond if len(ins) > 1 else L), part


__all__ = ["FaceCells", "FaceLipschitz", "cell_delta", "cell_of", "dq_boxes", "face_cells"]
