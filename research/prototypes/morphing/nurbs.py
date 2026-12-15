"""Vectorised rational B-spline surface evaluation, design matrices and knot refinement.

A patch is the (clamped) NURBS surface of one face, taken from OpenCascade after
``BRepBuilderAPI_NurbsConvert``. Weights are fixed. With fixed weights the surface is linear
in the control points: ``S(u, v) = sum_ij R_ij(u, v) P_ij`` with the rational basis ``R``,
so displacing the poles by ``dP`` displaces the surface point by ``sum R_ij dP_ij``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array2OfReal


def basis_ders(x: np.ndarray, knots: np.ndarray, p: int, nd: int):
    """Non-zero basis functions and derivatives (Piegl-Tiller A2.3), vectorised over ``x``.

    Returns ``(span, ders)`` with ``ders[k, a, i]`` = k-th derivative of basis function
    ``span[i] - p + a`` at ``x[i]``. Parameters at the end of the domain use the last span.
    """
    x = np.asarray(x, dtype=np.float64)
    m = len(x)
    span = np.clip(np.searchsorted(knots, x, side="right") - 1, p, len(knots) - p - 2)
    ndu = np.zeros((p + 1, p + 1, m))
    ndu[0, 0] = 1.0
    left = np.zeros((p + 1, m))
    right = np.zeros((p + 1, m))
    for j in range(1, p + 1):
        left[j] = x - knots[span + 1 - j]
        right[j] = knots[span + j] - x
        saved = np.zeros(m)
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved
    ders = np.zeros((nd + 1, p + 1, m))
    ders[0] = ndu[:, p]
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


@dataclass
class Patch:
    """Clamped rational B-spline surface (fixed knots and weights, poles may change)."""

    poles: np.ndarray  # (nu, nv, 3)
    weights: np.ndarray  # (nu, nv)
    uknots: np.ndarray  # full knot vector
    vknots: np.ndarray
    p: int
    q: int
    u_periodic: bool = False  # surface was periodic: (u, v) outside the range are wrapped
    v_periodic: bool = False

    @property
    def nu(self) -> int:
        return self.poles.shape[0]

    @property
    def nv(self) -> int:
        return self.poles.shape[1]

    @property
    def n_poles(self) -> int:
        return self.nu * self.nv

    @property
    def u_range(self) -> tuple[float, float]:
        return float(self.uknots[self.p]), float(self.uknots[-self.p - 1])

    @property
    def v_range(self) -> tuple[float, float]:
        return float(self.vknots[self.q]), float(self.vknots[-self.q - 1])

    def with_poles(self, poles: np.ndarray) -> Patch:
        return Patch(
            poles,
            self.weights,
            self.uknots,
            self.vknots,
            self.p,
            self.q,
            self.u_periodic,
            self.v_periodic,
        )

    def clamp_uv(self, u, v):
        u0, u1 = self.u_range
        v0, v1 = self.v_range
        if self.u_periodic:
            u = u0 + np.mod(u - u0, u1 - u0)
        if self.v_periodic:
            v = v0 + np.mod(v - v0, v1 - v0)
        return np.clip(u, u0, u1), np.clip(v, v0, v1)

    def basis(self, u: np.ndarray, v: np.ndarray, deriv: int = 0):
        """Rational basis at ``(u, v)``: ``cols (m, K)``, ``R``, and ``Ru``, ``Rv`` if deriv."""
        u, v = self.clamp_uv(np.asarray(u, float), np.asarray(v, float))
        nd = 1 if deriv else 0
        su, du = basis_ders(u, self.uknots, self.p, nd)
        sv, dv = basis_ders(v, self.vknots, self.q, nd)
        iu = (su - self.p)[:, None] + np.arange(self.p + 1)[None, :]  # (m, p+1)
        iv = (sv - self.q)[:, None] + np.arange(self.q + 1)[None, :]
        w = self.weights[iu[:, :, None], iv[:, None, :]]  # (m, p+1, q+1)
        cols = (iu[:, :, None] * self.nv + iv[:, None, :]).reshape(
            len(u), (self.p + 1) * (self.q + 1)
        )
        Nu = du[0].T[:, :, None]
        Nv = dv[0].T[:, None, :]
        num = w * Nu * Nv
        W = num.sum(axis=(1, 2))
        K = (self.p + 1) * (self.q + 1)
        R = (num / W[:, None, None]).reshape(len(u), K)
        if not deriv:
            return cols, R
        Nu1 = du[1].T[:, :, None]
        Nv1 = dv[1].T[:, None, :]
        Wu = (w * Nu1 * Nv).sum(axis=(1, 2))
        Wv = (w * Nu * Nv1).sum(axis=(1, 2))
        Ru = ((w * Nu1 * Nv) * W[:, None, None] - num * Wu[:, None, None]) / (W**2)[:, None, None]
        Rv = ((w * Nu * Nv1) * W[:, None, None] - num * Wv[:, None, None]) / (W**2)[:, None, None]
        return cols, R, Ru.reshape(len(u), K), Rv.reshape(len(u), K)

    def design(self, u, v, deriv: int = 0):
        """Sparse design matrices ``(m, nu*nv)``: ``R`` or ``(R, Ru, Rv)``."""
        out = self.basis(u, v, deriv)
        cols = out[0]
        m = len(cols)
        rows = np.repeat(np.arange(m), cols.shape[1])
        mats = [
            sp.csr_array((r.ravel(), (rows, cols.ravel())), shape=(m, self.n_poles))
            for r in out[1:]
        ]
        return mats[0] if not deriv else tuple(mats)

    def evaluate(self, u, v, poles: np.ndarray | None = None) -> np.ndarray:
        """Surface points; ``poles`` (nu, nv, 3) overrides the stored ones."""
        P = (self.poles if poles is None else poles).reshape(-1, 3)
        cols, R = self.basis(u, v, 0)
        return np.einsum("mk,mkc->mc", R, P[cols])

    def derivatives(self, u, v, poles: np.ndarray | None = None):
        P = (self.poles if poles is None else poles).reshape(-1, 3)
        cols, R, Ru, Rv = self.basis(u, v, 1)
        Pc = P[cols]
        return (
            np.einsum("mk,mkc->mc", R, Pc),
            np.einsum("mk,mkc->mc", Ru, Pc),
            np.einsum("mk,mkc->mc", Rv, Pc),
        )

    def normals(self, u, v, poles: np.ndarray | None = None) -> np.ndarray:
        _, du, dv = self.derivatives(u, v, poles)
        n = np.cross(du, dv)
        nn = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(nn > 1e-300, nn, 1.0)


# -- conversion to and from OpenCascade ----------------------------------------------------


def _distinct_flat(knots, mults) -> np.ndarray:
    return np.repeat(np.asarray(knots, float), np.asarray(mults, int))


def geom_to_patch(bs: Geom_BSplineSurface) -> Patch:
    """Read a ``Geom_BSplineSurface`` (made clamped if periodic)."""
    up, vp = bool(bs.IsUPeriodic()), bool(bs.IsVPeriodic())
    if up:
        bs.SetUNotPeriodic()
    if vp:
        bs.SetVNotPeriodic()
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    poles = np.zeros((nu, nv, 3))
    wts = np.ones((nu, nv))
    rational = bs.IsURational() or bs.IsVRational()
    for i in range(1, nu + 1):
        for j in range(1, nv + 1):
            pt = bs.Pole(i, j)
            poles[i - 1, j - 1] = (pt.X(), pt.Y(), pt.Z())
            if rational:
                wts[i - 1, j - 1] = bs.Weight(i, j)
    uk = _distinct_flat(list(bs.UKnots()), list(bs.UMultiplicities()))
    vk = _distinct_flat(list(bs.VKnots()), list(bs.VMultiplicities()))
    return Patch(poles, wts, uk, vk, bs.UDegree(), bs.VDegree(), up, vp)


def refine_geom(bs: Geom_BSplineSurface, n_u: int, n_v: int, min_degree: int = 0) -> None:
    """In place: raise degree to ``min_degree`` and insert knots until each direction has at
    least ``n_u`` / ``n_v`` spans (midpoints of the longest spans, multiplicity 1). The surface
    shape is unchanged (exact refinement)."""
    du, dv = max(bs.UDegree(), min_degree), max(bs.VDegree(), min_degree)
    if du != bs.UDegree() or dv != bs.VDegree():
        bs.IncreaseDegree(du, dv)  # before SetNotPeriodic: fails on the unrolled form
    if bs.IsUPeriodic():
        bs.SetUNotPeriodic()
    if bs.IsVPeriodic():
        bs.SetVNotPeriodic()
    for direction, target in (("u", n_u), ("v", n_v)):
        for _ in range(10000):
            if direction == "u":
                ks = np.array(bs.UKnots(), float)
                lo, hi = bs.UKnot(bs.FirstUKnotIndex()), bs.UKnot(bs.LastUKnotIndex())
            else:
                ks = np.array(bs.VKnots(), float)
                lo, hi = bs.VKnot(bs.FirstVKnotIndex()), bs.VKnot(bs.LastVKnotIndex())
            ks = ks[(ks >= lo - 1e-12) & (ks <= hi + 1e-12)]
            if len(ks) - 1 >= target:
                break
            k = int(np.argmax(np.diff(ks)))
            mid = 0.5 * (ks[k] + ks[k + 1])
            if direction == "u":
                bs.InsertUKnot(mid, 1, 1e-12, False)
            else:
                bs.InsertVKnot(mid, 1, 1e-12, False)


def patch_to_geom(patch: Patch, poles: np.ndarray | None = None) -> Geom_BSplineSurface:
    """Build a ``Geom_BSplineSurface`` from a patch (optionally with replaced poles)."""
    P = patch.poles if poles is None else poles
    pa = TColgp_Array2OfPnt(1, patch.nu, 1, patch.nv)
    wa = TColStd_Array2OfReal(1, patch.nu, 1, patch.nv)
    for i in range(patch.nu):
        for j in range(patch.nv):
            pa.SetValue(i + 1, j + 1, gp_Pnt(*P[i, j].tolist()))
            wa.SetValue(i + 1, j + 1, float(patch.weights[i, j]))

    def dm(k, p):
        vals = np.asarray(k, float)
        d, m = [], []
        for x in vals:
            if d and abs(x - d[-1]) < 1e-14:
                m[-1] += 1
            else:
                d.append(x)
                m.append(1)
        return d, m

    from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    ud, um = dm(patch.uknots, patch.p)
    vd, vm = dm(patch.vknots, patch.q)
    ua = TColStd_Array1OfReal(1, len(ud))
    uma = TColStd_Array1OfInteger(1, len(ud))
    for i, (k, mm) in enumerate(zip(ud, um, strict=True)):
        ua.SetValue(i + 1, k)
        uma.SetValue(i + 1, mm)
    va = TColStd_Array1OfReal(1, len(vd))
    vma = TColStd_Array1OfInteger(1, len(vd))
    for i, (k, mm) in enumerate(zip(vd, vm, strict=True)):
        va.SetValue(i + 1, k)
        vma.SetValue(i + 1, mm)
    return Geom_BSplineSurface(pa, wa, ua, va, uma, vma, patch.p, patch.q)
