"""The bicubic B-spline surface of a freeform fit (``recon.freeform``, ``recon.tube``):
evaluation, closest points and curvature in NumPy.

A surface is open (clamped on ``[0, 1]^2``) or closed in u (a tube: an airfoil between hub and
tip, a duct). Closed in u it is ``periodic`` (C2 all round: knots and poles repeat with period
1; stored unrolled, the first ``p`` pole columns repeated after the last and the knot vector
extended by ``p`` knots each side, so the clamped evaluation applies on ``[0, 1]``) or ``c0``
(clamped, its first and last pole columns equal: closed with a seam that may be a crease, a
trailing edge). On a periodic surface u is taken modulo 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.bspline import basis_ders

DEGREE = 3
RESEEDS = 6  # nearest region vertices tried as closest-point seeds
GRID_SEEDS = 200  # grid of surface points, the last closest-point seeds
RESEED_MM = 1e-3  # a closest point farther than this is retried from the other seeds
CHUNK = 1024  # points evaluated at once: their poles fit into the processor's cache
SETTLED = 1e-12  # a closest point whose parameters move by less has been found
PERIODIC, C0 = "periodic", "c0"
TURNED, EXTRUDED = "turned", "extruded"  # methods: a profile that was moved (``recon.swept``)


@dataclass(frozen=True, slots=True, eq=False)
class FreeformSurface:
    """Bicubic B-spline surface ``S(u, v)`` on ``[0, 1]^2`` with the region's vertex
    parameters (they seed the closest-point search); ``closure``: ``""`` (open, clamped),
    ``"periodic"`` or ``"c0"`` (closed in u, see the module notes)."""

    poles: np.ndarray  # (nu, nv, 3); periodic: unrolled (n + p columns)
    uknots: np.ndarray  # full knot vectors; periodic: extended by p knots each side
    vknots: np.ndarray
    seed_xyz: np.ndarray  # region vertices ...
    seed_uv: np.ndarray  # ... and their parameters on the surface
    method: str  # "pca", "lscm", "tube", "turned" or "extruded"
    cache: dict = field(default_factory=dict, repr=False)  # closest-point seed trees
    closure: str = ""
    edf: float = 0.0  # effective degrees of freedom per coordinate (trace of the hat matrix)

    p = DEGREE
    q = DEGREE

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.poles.shape[0]), int(self.poles.shape[1])

    @property
    def closed(self) -> bool:
        return bool(self.closure)

    @property
    def swept(self) -> bool:
        """Is it a turned or extruded profile, which its vertices show also between them?"""
        return self.method in (TURNED, EXTRUDED)

    def wrap_u(self, u: np.ndarray) -> np.ndarray:
        """u in the domain: modulo 1 on a periodic surface, else clipped to ``[0, 1]`` (on a
        c0 surface the two sides of the seam are two sheets: a point stays on its own)."""
        return np.mod(u, 1.0) if self.closure == PERIODIC else np.clip(u, 0.0, 1.0)

    # -- evaluation ----------------------------------------------------------------------------
    def _basis(self, u, v, nd):
        su, du = basis_ders(self.wrap_u(u), self.uknots, self.p, nd)
        sv, dv = basis_ders(np.clip(v, 0.0, 1.0), self.vknots, self.q, nd)
        iu = (su - self.p)[:, None] + np.arange(self.p + 1)[None, :]
        iv = (sv - self.q)[:, None] + np.arange(self.q + 1)[None, :]
        return iu, iv, du, dv

    def derivatives(self, u, v, nd: int = 2) -> list[np.ndarray]:
        """``[S, Su, Sv]`` (nd 1) or ``[S, Su, Sv, Suu, Suv, Svv]`` (nd 2), each (m, 3)."""
        u, v = np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float))
        iu, iv, du, dv = self._basis(u, v, nd)
        nv = self.poles.shape[1]
        P, first = self.poles.reshape(-1, 3), iu[:, 0] * nv + iv[:, 0]
        span = (np.arange(self.p + 1)[:, None] * nv + np.arange(self.q + 1)).ravel()
        pairs = [(0, 0), (1, 0), (0, 1)] + ([(2, 0), (1, 1), (0, 2)] if nd >= 2 else [])
        out = [np.empty((len(u), 3)) for _ in pairs]
        for s in range(0, len(u), CHUNK):
            e = slice(s, s + CHUNK)
            near = P.take(first[e][:, None] + span, axis=0)  # (points, poles of a span, 3)
            for x, (a, b) in zip(out, pairs, strict=True):
                w = (du[a][:, None, e] * dv[b][None, :, e]).reshape(len(span), -1)
                np.einsum("km,mkc->mc", w, near, out=x[e])
        return out

    def evaluate(self, u, v) -> np.ndarray:
        return self.derivatives(u, v, 1)[0]

    # -- closest points ------------------------------------------------------------------------
    def closest(self, X: np.ndarray, iterations: int = 12,
                accept=None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Parameters ``(m, 2)`` of the closest surface points and the signed distances to
        them (``|X - S|``, signed by the side of ``Su x Sv``; at a foot held on the domain
        boundary ``X - S`` is not normal to the surface, and its normal component alone would
        understate the distance). A point farther than ``RESEED_MM`` is retried from other seeds;
        ``accept`` (mm, scalar or per point): not below this, for a caller that only asks
        whether the distance is within it (a retry can only bring a point closer)."""
        X = np.asarray(X, float).reshape(-1, 3)
        if "tree" not in self.cache:
            self.cache["tree"] = cKDTree(self.seed_xyz)
        k = min(RESEEDS, len(self.seed_xyz))
        _, j = self.cache["tree"].query(X, k=k)
        j = j.reshape(len(X), k)
        uv, d = self.newton(X, self.seed_uv[j[:, 0]], iterations)
        # a region cut open at a crease has two copies of the crease vertices (two sheets):
        # where the nearest seed may lie on the wrong sheet, retry from the other near seeds
        lim = RESEED_MM if accept is None else np.maximum(RESEED_MM, accept)
        far = np.flatnonzero(np.abs(d) > lim)
        for c in range(1, k):
            if not len(far):
                break
            uv2, d2 = self.newton(X[far], self.seed_uv[j[far, c]], iterations)
            better = np.abs(d2) < np.abs(d[far])
            uv[far[better]], d[far[better]] = uv2[better], d2[better]
            if accept is not None:  # within what the caller asks: done
                far = far[np.abs(d[far]) > (lim if np.ndim(lim) == 0 else lim[far])]
        if len(far):  # last resort: seeds from a dense grid of surface points
            if "grid" not in self.cache:
                g = np.linspace(0.0, 1.0, GRID_SEEDS)
                gu, gv = np.meshgrid(g, g, indexing="ij")
                guv = np.stack([gu.ravel(), gv.ravel()], 1)
                self.cache["grid"] = (cKDTree(self.evaluate(guv[:, 0], guv[:, 1])), guv)
            tree, guv = self.cache["grid"]
            _, jg = tree.query(X[far], k=3)
            for c in range(3):
                uv2, d2 = self.newton(X[far], guv[jg[:, c]], iterations)
                better = np.abs(d2) < np.abs(d[far])
                uv[far[better]], d[far[better]] = uv2[better], d2[better]
        return uv, d

    def newton(self, X, uv, iterations: int = 12, trust: tuple[float, float] | None = None):
        """Closest points by Newton from ``uv``; ``trust``: the parameters move at most this
        far (u, v) from ``uv`` (a parameter correction: a point beside a thin edge must not
        jump to the other side of it while the surface is still off)."""
        uv, d = self._newton(X, uv, iterations, trust)
        if self.closure == C0 and trust is None:  # held at the seam: maybe the other sheet
            at = np.flatnonzero((uv[:, 0] <= 0.0) | (uv[:, 0] >= 1.0))
            if len(at):
                flip = uv[at].copy()
                flip[:, 0] = np.where(flip[:, 0] <= 0.0, 1.0 - 1e-6, 1e-6)
                uv2, d2 = self._newton(X[at], flip, iterations)
                better = np.abs(d2) < np.abs(d[at])
                uv[at[better]], d[at[better]] = uv2[better], d2[better]
        return uv, d

    def _newton(self, X, uv, iterations: int = 12, trust=None):
        uv = np.asarray(uv, float).copy()
        uv[:, 0] = self.wrap_u(uv[:, 0])
        uv[:, 1] = np.clip(uv[:, 1], 0.0, 1.0)
        start = uv.copy()
        act, last = np.arange(len(uv)), np.full(len(uv), 1e-99)  # points still moving, their steps
        for _ in range(iterations):
            if not len(act):
                break
            x, w = X[act], uv[act]
            S, Su, Sv, Suu, Suv, Svv = self.derivatives(w[:, 0], w[:, 1], 2)
            r = S - x
            g0, g1 = (Su * r).sum(1), (Sv * r).sum(1)
            E, Fm, G = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
            a = E + (Suu * r).sum(1)
            b = Fm + (Suv * r).sum(1)
            c = G + (Svv * r).sum(1)
            det = a * c - b * b
            ok = (det > 1e-30) & (a > 0)
            # Gauss-Newton step where the full Hessian is not positive definite
            a2, b2, c2 = np.where(ok, a, E), np.where(ok, b, Fm), np.where(ok, c, G)
            det = np.maximum(a2 * c2 - b2 * b2, 1e-300)
            du = -(c2 * g0 - b2 * g1) / det
            dv = -(-b2 * g0 + a2 * g1) / det
            if self.closure == PERIODIC:  # at most a quarter turn per step all round
                du = np.clip(du, -0.25, 0.25)
            if trust is not None:  # stay within the trust region about the start
                s0 = start[act]
                cur = w[:, 0] - s0[:, 0]
                if self.closure == PERIODIC:
                    cur = (cur + 0.5) % 1.0 - 0.5
                du = np.clip(cur + du, -trust[0], trust[0]) - cur
                dv = np.clip(w[:, 1] + dv - s0[:, 1], -trust[1], trust[1]) - (w[:, 1] - s0[:, 1])
            uv[act, 0] = self.wrap_u(w[:, 0] + du)
            uv[act, 1] = np.clip(w[:, 1] + dv, 0.0, 1.0)
            step = np.minimum(np.maximum(np.abs(du), np.abs(dv)), 1.0)
            # the steps shrink as squares: the next one is about C step^2, C = step / last^2
            ahead = step * (step / last[act]) ** 2
            last[act] = step
            act = act[(step >= SETTLED) & (ahead >= SETTLED)]
        S, Su, Sv = self.derivatives(uv[:, 0], uv[:, 1], 1)
        n = np.cross(Su, Sv)
        r = X - S
        side = np.einsum("ij,ij->i", r, n)  # the normal's length does not change the sign
        dist = np.linalg.norm(r, axis=1)
        return uv, np.where(side < 0.0, -dist, dist)

    def distance(self, X: np.ndarray, accept=None) -> np.ndarray:
        return self.closest(X, accept=accept)[1]

    def curvature_max(self, X: np.ndarray) -> np.ndarray:
        """Largest absolute principal curvature at the closest points of ``X``."""
        uv, _ = self.closest(X)
        _S, Su, Sv, Suu, Suv, Svv = self.derivatives(uv[:, 0], uv[:, 1], 2)
        n = np.cross(Su, Sv)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        E, Fm, G = (np.einsum("ij,ij->i", Su, Su), np.einsum("ij,ij->i", Su, Sv),
                    np.einsum("ij,ij->i", Sv, Sv))  # fmt: skip
        L, M, N = (np.einsum("ij,ij->i", Suu, n), np.einsum("ij,ij->i", Suv, n),
                   np.einsum("ij,ij->i", Svv, n))  # fmt: skip
        den = np.maximum(E * G - Fm * Fm, 1e-300)
        H = (E * N - 2 * Fm * M + G * L) / (2 * den)
        K = (L * N - M * M) / den
        disc = np.sqrt(np.maximum(H * H - K, 0.0))
        return np.maximum(np.abs(H + disc), np.abs(H - disc))

    # -- OCC -----------------------------------------------------------------------------------
    def knots_mults(self, full: np.ndarray) -> tuple[list[float], list[int]]:
        k, m = np.unique(np.round(full, 14), return_counts=True)
        return [float(x) for x in k], [int(x) for x in m]

    def periodic_data(self) -> tuple[np.ndarray, np.ndarray]:
        """A periodic surface as OpenCascade holds it: the ``n`` distinct pole columns and the
        ``n + 1`` knots of one period (``0 .. 1``, each of multiplicity 1)."""
        n = self.poles.shape[0] - self.p
        return self.poles[:n], self.uknots[self.p : self.p + n + 1]

    def to_dict(self) -> dict[str, Any]:
        nu, nv = self.shape
        if self.closure == PERIODIC:
            nu -= self.p
        return {"type": "bspline", "degree": [self.p, self.q], "n_poles": [nu, nv],
                "parametrisation": self.method, "closure": self.closure or "open"}  # fmt: skip


__all__ = ["C0", "DEGREE", "PERIODIC", "FreeformSurface"]
