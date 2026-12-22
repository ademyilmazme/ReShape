"""One face as a net of Bezier patches: tangent cones over any parameter rectangle of it.

Grid coordinates: patch ``(i, j)`` of the face's ``ni x nj`` Bezier patches is the square
``[i, i + 1] x [j, j + 1]``; a rectangle is ``(s0, s1, t0, t1)`` in them. Its part of every patch
is cut out exactly (``restricted``: de Casteljau), always from the face's own patches, so rounding
does not add up over subdivisions.

**One-to-one on a rectangle.** For a rational patch ``S = X / w`` the derivative ``S_u`` has the
direction of ``A_u = X_u w - X w_u``, whose Bernstein coefficients are products of the control
points; so ``S_u`` lies in the convex cone ``K_u`` of these coefficients, over all the patches the
rectangle meets, and ``S_v`` in ``K_v``. If ``K_u`` meets neither ``K_v`` nor ``-K_v`` (but in 0)
and both are pointed, ``S`` is one-to-one there: from ``p`` to ``q`` along ``u`` and then along
``v``, ``S(q) - S(p) = x + y`` with ``x`` in ``+-K_u`` and ``y`` in ``+-K_v``, not both zero. Two
sufficient tests, either of which is enough:

- *circles*: circular cones about the mean directions, half-angles ``theta_u``, ``theta_v`` below
  90 degrees and ``theta_u + theta_v < phi < 180 - theta_u - theta_v`` for the angle ``phi``
  between the axes;
- *fans*: seen along the axis ``a_v``, the directions of ``A_u`` lie in a fan of less than 180
  degrees. With ``n`` the middle of the fan (normal to ``a_v``), ``m = min n . A_u / |A_u|`` and
  ``d = max |n . A_v| / |A_v|``, the planes normal to ``n + l a_v`` and ``n - l a_v`` have all of
  ``A_u`` on one side for ``l < m`` and part it from ``A_v`` and from ``-A_v`` for
  ``l cos(theta_v) > d``; so ``m cos(theta_v) > d`` is enough. Or the same with ``u`` and ``v``
  exchanged. It matters where the parameter lines are slanted: a direction may turn past another
  one at 10 degrees, sideways (SimJEB 275 face 329).

**Poles.** Where a side of the face is one point (a sphere's pole, a cone's apex), the row of
``A_u`` on it vanishes. The value of ``A_u`` elsewhere is a combination of the other coefficients
with weights that are not negative, so the row is left out, and the statement becomes: one-to-one
except that the side is one point, which it is in the model. Only a side of the whole net counts:
a row that vanishes inside the face is a real pinch and stays undecided. Two rectangles are also
apart, but for the pole ``p``, when the cones of their control points seen from ``p`` are.
"""

from __future__ import annotations

import math

import numpy as np

from ..geometry.bernstein import product
from ..kernel.bezier import FacePatches

ANGLE_EPS = 1e-9  # radians (or sines), floating-point margin of the cone conditions
WRAP_REL = 1e-9  # closed seam, pole: control points equal to this fraction of the face size
ZERO_REL = 1e-13  # a coefficient this much smaller than its patch's largest is zero


def cones(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circular cones ``(axis (N, 3), half-angle (N,))`` containing the directions of ``V``
    ``(N, K, 3)``: about the normalised sum of the unit vectors; ``inf`` when a vector is zero."""
    N, K = V.shape[:2]
    c = _Cones(V, np.zeros((N, K), bool), np.arange(N))
    return c.axis, c.theta


class _Cones:
    """Circular cones of the vectors ``V`` ``(M, K, 3)`` by region: rows of one region follow
    each other, ``start`` has their first rows. Vectors marked ``skip`` (a pole) are left out;
    any other vanishing vector makes the region's angle infinite."""

    def __init__(self, V: np.ndarray, skip: np.ndarray, start: np.ndarray) -> None:
        self.start = start
        self.rid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(V)]))
        norm = np.linalg.norm(V, axis=2)
        zero = norm <= ZERO_REL * np.maximum(norm.max(1, keepdims=True), 1e-300)
        self.unit = V / np.where(zero, 1.0, norm)[..., None]
        self.out = skip
        self.unit[self.out] = 0.0
        s = np.add.reduceat(self.unit.sum(1), start, axis=0)
        n = np.linalg.norm(s, axis=1)
        self.axis = s / np.where(n > 0, n, 1.0)[:, None]
        self.bad = np.logical_or.reduceat((zero & ~skip).any(1), start) | (n <= 1e-12)
        self.theta = np.arccos(np.clip(self.least(self.axis), -1.0, 1.0))
        self.theta[self.bad] = np.inf

    def least(self, n: np.ndarray) -> np.ndarray:
        """Least ``unit . n`` of every region (``n`` per region)."""
        d = np.einsum("mkj,mj->mk", self.unit, n[self.rid])
        return np.minimum.reduceat(np.where(self.out, np.inf, d).min(1), self.start)

    def fan(self, a: np.ndarray) -> np.ndarray:
        """Per region: the middle direction (normal to ``a``) of the fan that the vectors form
        when seen along the unit vector ``a``; zero when the fan is 180 degrees or more."""
        s = self.axis - np.einsum("nj,nj->n", self.axis, a)[:, None] * a
        n = np.linalg.norm(s, axis=1)
        e = s / np.where(n > 1e-12, n, 1.0)[:, None]
        f = np.cross(a, e)
        t = np.arctan2(np.einsum("mkj,mj->mk", self.unit, f[self.rid]),
                       np.einsum("mkj,mj->mk", self.unit, e[self.rid]))  # fmt: skip
        lo = np.minimum.reduceat(np.where(self.out, np.inf, t).min(1), self.start)
        hi = np.maximum.reduceat(np.where(self.out, -np.inf, t).max(1), self.start)
        ok = (n > 1e-12) & (hi - lo < math.pi)
        mid = np.where(ok, 0.5 * (lo + hi), 0.0)
        return np.where(ok[:, None], np.cos(mid)[:, None] * e + np.sin(mid)[:, None] * f, 0.0)


def _fanned(U: _Cones, V: _Cones) -> np.ndarray:
    """Per region: does the fan of ``U`` seen along the axis of ``V`` part the two cones?"""
    n = U.fan(V.axis)
    off = np.maximum(-V.least(n), -V.least(-n))
    return U.least(n) * np.cos(np.minimum(V.theta, 0.5 * math.pi)) > off + ANGLE_EPS


def one_to_one(U: _Cones, V: _Cones) -> np.ndarray:
    """Per region: do the cones of ``S_u`` and ``S_v`` show that ``S`` is one-to-one there?"""
    phi = np.arccos(np.clip(np.einsum("nj,nj->n", U.axis, V.axis), -1.0, 1.0))
    half, both = 0.5 * math.pi - ANGLE_EPS, U.theta + V.theta + ANGLE_EPS
    ok = (U.theta < half) & (V.theta < half) & (both < phi) & (phi < math.pi - both)
    return ok | ((_fanned(U, V) | _fanned(V, U)) & ~U.bad & ~V.bad)


def restricted(P: np.ndarray, axis: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The nets ``P`` ``(M, p, q, 4)`` on the parts ``[a, b]`` (one per net) of their unit
    interval along ``axis`` (1 or 2): de Casteljau at ``b``, then at ``a / b``."""
    Q = np.moveaxis(P, axis, 1)

    def split(Q, t, left):
        t = t.reshape(-1, 1, 1, 1)
        cur, out = Q, [Q[:, 0] if left else Q[:, -1]]
        for _ in range(Q.shape[1] - 1):
            cur = (1.0 - t) * cur[:, :-1] + t * cur[:, 1:]
            out.append(cur[:, 0] if left else cur[:, -1])
        return np.stack(out if left else out[::-1], axis=1)

    if (b < 1.0).any():
        Q = split(Q, b, True)
    if (a > 0.0).any():
        Q = split(Q, a / b, False)
    return np.moveaxis(Q, 1, axis)


def _hodographs(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``geometry.bernstein.hodographs`` with the coefficients still in rows and columns."""
    X, w = P[..., :3], P[..., 3]
    Xu, wu = np.diff(X, axis=1), np.diff(w, axis=1)
    Xv, wv = np.diff(X, axis=2), np.diff(w, axis=2)
    return product(Xu, w) - product(X, wu), product(Xv, w) - product(X, wv)


class FaceNet:
    """The Bezier patches of a face as a grid; ``None`` from ``of`` when they form none."""

    def __init__(self, fp: FacePatches, GI: np.ndarray, GJ: np.ndarray) -> None:
        self.fp, self.ni, self.nj = fp, int(GI.max()) + 1, int(GJ.max()) + 1
        self.at = np.empty((self.ni, self.nj), int)
        self.at[GI, GJ] = np.arange(len(GI))
        self.P = fp.ctrl
        self.ub = np.r_[fp.rect[self.at[:, 0], 0], fp.rect[self.at[-1, 0], 1]]
        self.vb = np.r_[fp.rect[self.at[0], 2], fp.rect[self.at[0, -1], 3]]
        self.perr = fp.perr.max(0)
        X = self.P[..., :3] / self.P[..., 3:4]
        flat = X.reshape(-1, 3)
        self.tol = WRAP_REL * (float(np.linalg.norm(flat.max(0) - flat.min(0))) or 1.0)
        first, last = X[self.at[0]][:, 0], X[self.at[-1]][:, -1]  # (nj, q, 3): sides u = 0, 1
        low, high = X[self.at[:, 0]][:, :, 0], X[self.at[:, -1]][:, :, -1]  # sides v = 0, 1
        self.wu = self.ni > 1 and bool(np.abs(first - last).max() <= self.tol)
        self.wv = self.nj > 1 and bool(np.abs(low - high).max() <= self.tol)
        self.poles = [self._pole(side) for side in (first, last, low, high)]
        self.apexes = [p for p in self.poles if p is not None]

    @classmethod
    def of(cls, fp: FacePatches) -> FaceNet | None:
        cols, GI = np.unique(np.round(fp.rect[:, 0], 12), return_inverse=True)
        rows, GJ = np.unique(np.round(fp.rect[:, 2], 12), return_inverse=True)
        whole = len(cols) * len(rows) == len(fp.rect)
        if not whole or len(np.unique(GI * len(rows) + GJ)) != len(GI):
            return None
        return cls(fp, GI, GJ)

    def _pole(self, side: np.ndarray) -> np.ndarray | None:
        pts = side.reshape(-1, 3)
        c = pts.mean(0)
        return c if float(np.linalg.norm(pts - c, axis=1).max()) <= self.tol else None

    def native(self, g: np.ndarray) -> np.ndarray:
        """Grid rectangles (inside the net, not beyond a seam) as (u, v) rectangles."""
        out = np.empty_like(g)
        for c, b in ((0, self.ub), (2, self.vb)):
            for col in (c, c + 1):
                k = np.clip(np.floor(g[:, col]).astype(int), 0, len(b) - 2)
                out[:, col] = b[k] + (g[:, col] - k) * (b[k + 1] - b[k])
        return out

    def pieces(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The parts of the patches in the rectangles ``g`` (which may run beyond a closed seam):
        their nets, their columns and rows, and the first piece of every rectangle."""
        i0, i1 = np.floor(g[:, 0]).astype(int), np.ceil(g[:, 1]).astype(int)
        j0, j1 = np.floor(g[:, 2]).astype(int), np.ceil(g[:, 3]).astype(int)
        nu, nv = i1 - i0, j1 - j0
        n = nu * nv
        start = np.cumsum(n) - n
        r = np.repeat(np.arange(len(g)), n)
        k = np.arange(int(n.sum())) - start[r]
        i, j = i0[r] + k // nv[r], j0[r] + k % nv[r]
        P = self.P[self.at[i % self.ni, j % self.nj]]
        a, b = np.clip(g[r, 0] - i, 0.0, 1.0), np.clip(g[r, 1] - i, 0.0, 1.0)
        c, d = np.clip(g[r, 2] - j, 0.0, 1.0), np.clip(g[r, 3] - j, 0.0, 1.0)
        P = restricted(restricted(P, 1, a, b), 2, c, d)
        ends = np.stack([(i == 0) & (a == 0), (i == self.ni - 1) & (b == 1),
                         (j == 0) & (c == 0), (j == self.nj - 1) & (d == 1)], 1)  # fmt: skip
        return P, ends, r, start

    def cones(self, g: np.ndarray) -> tuple[_Cones, _Cones]:
        """The cones of ``S_u`` and ``S_v`` over every rectangle of ``g``."""
        P, ends, _, start = self.pieces(g)
        Hu, Hv = _hodographs(P)
        su, sv = np.zeros(Hu.shape[:3], bool), np.zeros(Hv.shape[:3], bool)
        has = [p is not None for p in self.poles]
        if has[2]:
            su[ends[:, 2], :, 0] = True  # the pole v = 0: S_u vanishes on it
        if has[3]:
            su[ends[:, 3], :, -1] = True
        if has[0]:
            sv[ends[:, 0], 0] = True
        if has[1]:
            sv[ends[:, 1], -1] = True
        M = len(P)
        return (_Cones(Hu.reshape(M, -1, 3), su.reshape(M, -1), start),
                _Cones(Hv.reshape(M, -1, 3), sv.reshape(M, -1), start))  # fmt: skip

    def one_to_one(self, g: np.ndarray) -> np.ndarray:
        return one_to_one(*self.cones(g)) if len(g) else np.zeros(0, bool)

    def together(self, ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
        """The rectangle around both, the short way round a closed seam."""
        out = np.empty_like(ga)
        for c, n, wrap in ((0, self.ni, self.wu), (2, self.nj, self.wv)):
            lo, hi = np.minimum(ga[:, c], gb[:, c]), np.maximum(ga[:, c + 1], gb[:, c + 1])
            if wrap:
                a_first = ga[:, c] <= gb[:, c]
                far0 = np.where(a_first, gb[:, c], ga[:, c])
                near1 = np.where(a_first, ga[:, c + 1], gb[:, c + 1]) + n
                short = near1 - far0 < hi - lo
                lo, hi = np.where(short, far0, lo), np.where(short, near1, hi)
            out[:, c], out[:, c + 1] = lo, hi
        return out

    def around_pole(self, Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
        """Per pair of cells (control points ``(M, K, 3)``): do they meet at most in a pole? (The
        pole is a point only to ``tol``, so the statement holds up to a few ``tol`` around it.)"""
        ok = np.zeros(len(Xa), bool)
        for p in self.apexes:
            C = []
            for X in (Xa, Xb):
                V = X - p
                near = np.linalg.norm(V, axis=2) <= 2.0 * self.tol
                V = np.where(near[..., None], 0.0, V)
                C.append(_Cones(V, near, np.arange(len(V))))
            phi = np.arccos(np.clip(np.einsum("nj,nj->n", C[0].axis, C[1].axis), -1.0, 1.0))
            t = np.stack([C[0].theta, C[1].theta])
            ok |= (t < 0.5 * math.pi).all(0) & (t.sum(0) + ANGLE_EPS < phi)
        return ok


__all__ = ["ANGLE_EPS", "FaceNet", "cones", "one_to_one", "restricted"]
