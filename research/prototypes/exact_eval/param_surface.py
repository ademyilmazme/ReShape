"""Exact point-to-surface distance for parametric faces S(u, v) given only as callables.

This is the engine for surfaces that exist only as a map, with no OpenCascade face:

- the predicted morph surface (a rational B-spline patch with moved poles), and
- the ground-truth deformed surface ``phi(S0(u, v))`` for a non-affine field ``phi``.

For a point ``p`` and a trimmed face the distance is

    min( interior critical points of |S - p| that lie in the trim,
         min over the boundary curves (images of the trim pcurves under S) ),

with the same argument as in ``occ_distance``. Interior critical points come from a damped
Gauss-Newton (Levenberg-Marquardt) iteration on ``0.5 |S(u, v) - p|^2`` started from the
nearest nodes of a (u, v) seed grid, clamped to the (u, v) box. Convergence is *certified*
per point by the stationarity residual

    rho = max( |(S - p) . S_u| / |S_u|,  |(S - p) . S_v| / |S_v| )          [mm]

over the free (unclamped) coordinates: ``rho`` is the component of the error vector along the
unit tangents, so at a converged foot it is zero to rounding. A converged, certified foot is a
critical point; that it is the *global* minimum rests on the seed coverage (not certified).
Boundary curves are minimised by dense sampling followed by golden-section refinement of the
bracketing interval, with the pcurve represented by a cubic spline.

Derivatives of ``phi`` come from the analytic Jacobian where the field provides one, else
central differences with step 1e-5 mm (relative error of the foot of order 1e-10; the distance
is second-order insensitive to it).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

EvalFn = Callable[[np.ndarray], np.ndarray]
DerivFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def fd_derivatives(f: EvalFn, uv: np.ndarray, h: float = 1e-6):
    """Central-difference (S, S_u, S_v) of a point map (fallback when no analytic derivative)."""
    eu = np.array([h, 0.0])
    ev = np.array([0.0, h])
    return f(uv), (f(uv + eu) - f(uv - eu)) / (2 * h), (f(uv + ev) - f(uv - ev)) / (2 * h)


@dataclass
class BoundaryCurve:
    """Trim curve as a (u, v)-spline of its parameter ``t`` in [t0, t1]."""

    t0: float
    t1: float
    spline: CubicSpline  # t -> (u, v)

    def uv(self, t: np.ndarray) -> np.ndarray:
        return self.spline(t)

    def duv(self, t: np.ndarray) -> np.ndarray:
        return self.spline(t, 1)


def boundary_from_pcurve(c2d, t0: float, t1: float, n: int = 1500) -> BoundaryCurve:
    t = np.linspace(t0, t1, n)
    uv = np.array([c2d.Value(float(x)).Coord() for x in t])
    return BoundaryCurve(t0, t1, CubicSpline(t, uv, bc_type="natural"))


@dataclass
class ParamFace:
    """A trimmed parametric face. ``trim`` returns a bool mask (inside or on the trim)."""

    name: str
    uv_lo: np.ndarray
    uv_hi: np.ndarray
    eval: EvalFn
    deriv: DerivFn
    trim: Callable[[np.ndarray], np.ndarray] | None = None
    boundary: list[BoundaryCurve] = field(default_factory=list)
    bbox: tuple[np.ndarray, np.ndarray] | None = None  # rigorous box if known, else from grid
    grid: tuple[int, int] = (24, 24)
    n_boundary_samples: int = 200
    periodic: tuple[bool, bool] = (False, False)
    _cache: dict = field(default_factory=dict, repr=False)

    # -- preparation ---------------------------------------------------------------------
    def _prepare(self) -> None:
        if self._cache:
            return
        gu, gv = self.grid
        us = np.linspace(self.uv_lo[0], self.uv_hi[0], gu)
        vs = np.linspace(self.uv_lo[1], self.uv_hi[1], gv)
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        uv = np.c_[uu.ravel(), vv.ravel()]
        P = self.eval(uv)
        inside = np.ones(len(uv), bool) if self.trim is None else self.trim(uv)
        bt, bpts = [], []
        for ci, c in enumerate(self.boundary):
            t = np.linspace(c.t0, c.t1, self.n_boundary_samples)
            bt.append(np.c_[np.full(len(t), ci), t])
            bpts.append(self.eval(c.uv(t)))
        c = self._cache
        c["uv"], c["P"], c["inside"] = uv, P, inside
        c["tree_all"] = cKDTree(P)
        c["tree_in"] = cKDTree(P[inside]) if inside.any() else None
        c["P_in"] = P[inside]
        if bt:
            c["bt"] = np.vstack(bt)
            c["bP"] = np.vstack(bpts)
            c["tree_b"] = cKDTree(c["bP"])
        # step length of the grid in 3D (used for a heuristic box margin)
        G = P.reshape(gu, gv, 3)
        steps = [
            np.linalg.norm(np.diff(G, axis=0), axis=2).max(),
            np.linalg.norm(np.diff(G, axis=1), axis=2).max(),
        ]
        c["step"] = float(max(steps))
        if self.bbox is None:
            allp = P if not bpts else np.vstack([P, *bpts])
            m = 0.25 * c["step"]
            c["box"] = (allp.min(axis=0) - m, allp.max(axis=0) + m)
        else:
            c["box"] = (np.asarray(self.bbox[0], float), np.asarray(self.bbox[1], float))

    def box(self):
        self._prepare()
        return self._cache["box"]

    def upper_bound(self, pts: np.ndarray) -> np.ndarray:
        """Distance to the nearest in-trim grid/boundary node: an upper bound of the distance."""
        self._prepare()
        c = self._cache
        ub = np.full(len(pts), np.inf)
        if c["tree_in"] is not None:
            ub = c["tree_in"].query(pts)[0]
        if "tree_b" in c:
            ub = np.minimum(ub, c["tree_b"].query(pts)[0])
        return ub

    # -- interior critical points ----------------------------------------------------------
    def _gauss_newton(self, p: np.ndarray, uv0: np.ndarray, iters: int = 40):
        lo, hi = self.uv_lo, self.uv_hi
        uv = np.clip(uv0, lo, hi)
        S, Su, Sv = self.deriv(uv)
        r = S - p
        cost = np.einsum("ij,ij->i", r, r)
        lam = np.full(len(uv), 1e-6)
        scale = np.maximum(np.einsum("ij,ij->i", Su, Su) + np.einsum("ij,ij->i", Sv, Sv), 1e-30)
        active = np.ones(len(uv), bool)
        for _ in range(iters):
            if not active.any():
                break
            a = np.einsum("ij,ij->i", Su, Su)
            b = np.einsum("ij,ij->i", Su, Sv)
            c = np.einsum("ij,ij->i", Sv, Sv)
            g0 = np.einsum("ij,ij->i", Su, r)
            g1 = np.einsum("ij,ij->i", Sv, r)
            A = a + lam * scale * 0.5
            C = c + lam * scale * 0.5
            det = np.maximum(A * C - b * b, 1e-300)
            du = -(C * g0 - b * g1) / det
            dv = -(A * g1 - b * g0) / det
            uvn = np.clip(uv + np.c_[du, dv], lo, hi)
            Sn, Sun, Svn = self.deriv(uvn)
            rn = Sn - p
            cn = np.einsum("ij,ij->i", rn, rn)
            ok = (cn <= cost * (1.0 + 1e-13) + 1e-300) & active
            step = np.abs(uvn - uv).max(axis=1)
            uv = np.where(ok[:, None], uvn, uv)
            S = np.where(ok[:, None], Sn, S)
            Su = np.where(ok[:, None], Sun, Su)
            Sv = np.where(ok[:, None], Svn, Sv)
            r = np.where(ok[:, None], rn, r)
            cost = np.where(ok, cn, cost)
            lam = np.where(ok, np.maximum(lam / 5.0, 1e-12), np.minimum(lam * 10.0, 1e12))
            tiny = step < 1e-14 * (1 + np.abs(uv).max(axis=1))
            active &= ~(tiny & ok)
            active &= lam < 1e11
        return self._newton_polish(p, uv)

    def _newton_polish(self, p: np.ndarray, uv: np.ndarray, iters: int = 12):
        """Full Newton on the gradient with a finite-difference Hessian (curvature term).

        Gauss-Newton converges only linearly with rate |r| * curvature, which is slow for points
        far from a concave side (e.g. inside a cylinder); a few Newton steps reach rounding level.
        Clamped coordinates are held fixed. A step is kept only if the gradient norm drops.
        """
        lo, hi = self.uv_lo, self.uv_hi
        h = 1e-6 * (hi - lo)

        def grad(x):
            S, Su, Sv = self.deriv(x)
            r = S - p
            nu = np.maximum(np.linalg.norm(Su, axis=1), 1e-300)
            nv = np.maximum(np.linalg.norm(Sv, axis=1), 1e-300)
            return (
                np.c_[np.einsum("ij,ij->i", Su, r) / nu, np.einsum("ij,ij->i", Sv, r) / nv],
                S,
                Su,
                Sv,
                r,
            )

        g, S, Su, Sv, r = grad(uv)
        for _ in range(iters):
            eps = 1e-12 * (hi - lo)
            at_lo, at_hi = uv <= lo + eps, uv >= hi - eps
            free = ~((at_lo & (g > 0)) | (at_hi & (g < 0)))
            if not (np.abs(g).max(axis=1) * free.any(axis=1) > 1e-13).any():
                break
            H = np.zeros((len(uv), 2, 2))
            for j in range(2):
                e = np.zeros(2)
                e[j] = h[j]
                up, dn = np.clip(uv + e, lo, hi), np.clip(uv - e, lo, hi)
                gp_, gm_ = grad(up)[0], grad(dn)[0]
                H[:, :, j] = (gp_ - gm_) / np.maximum((up - dn)[:, j], 1e-300)[:, None]
            H = 0.5 * (H + np.swapaxes(H, 1, 2))
            for j in range(2):  # clamped coordinates: identity row/column, zero gradient
                fj = free[:, j]
                H[~fj, j, :] = 0.0
                H[~fj, :, j] = 0.0
                H[~fj, j, j] = 1.0
            gg = np.where(free, g, 0.0)
            det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
            ok = np.abs(det) > 1e-300
            dx0 = -(H[:, 1, 1] * gg[:, 0] - H[:, 0, 1] * gg[:, 1]) / np.where(ok, det, 1.0)
            dx1 = -(H[:, 0, 0] * gg[:, 1] - H[:, 0, 1] * gg[:, 0]) / np.where(ok, det, 1.0)
            cand = np.clip(uv + np.c_[dx0, dx1] * ok[:, None], lo, hi)
            gn, Sn, Sun, Svn, rn = grad(cand)
            gnn = np.where(free, gn, 0.0)
            better = (np.abs(gnn).max(axis=1) < np.abs(gg).max(axis=1)) & ok
            uv = np.where(better[:, None], cand, uv)
            g = np.where(better[:, None], gn, g)
            S = np.where(better[:, None], Sn, S)
            Su = np.where(better[:, None], Sun, Su)
            Sv = np.where(better[:, None], Svn, Sv)
            r = np.where(better[:, None], rn, r)
            if not better.any():
                break
        return uv, S, Su, Sv, r

    def _interior(self, pts: np.ndarray, n_seeds: int = 3):
        """Candidate interior feet. Returns (dist, uv, rho, inside_trim, clamped) per (pt, seed)."""
        self._prepare()
        c = self._cache
        k = min(n_seeds, len(c["P"]))
        _, idx = c["tree_all"].query(pts, k=k)
        idx = idx.reshape(len(pts), -1)
        m = idx.shape[1]
        uv0 = c["uv"][idx.reshape(-1)]
        pp = np.repeat(pts, m, axis=0)
        uv, S, Su, Sv, r = self._gauss_newton(pp, uv0)
        d = np.linalg.norm(r, axis=1)
        nu = np.linalg.norm(Su, axis=1)
        nv = np.linalg.norm(Sv, axis=1)
        g0 = np.einsum("ij,ij->i", Su, r) / np.maximum(nu, 1e-300)
        g1 = np.einsum("ij,ij->i", Sv, r) / np.maximum(nv, 1e-300)
        eps = 1e-12 * (self.uv_hi - self.uv_lo)
        at_lo = uv <= self.uv_lo + eps
        at_hi = uv >= self.uv_hi - eps
        # a clamped coordinate counts as stationary when the gradient pushes outward
        f0 = ~((at_lo[:, 0] & (g0 > 0)) | (at_hi[:, 0] & (g0 < 0)))
        f1 = ~((at_lo[:, 1] & (g1 > 0)) | (at_hi[:, 1] & (g1 < 0)))
        rho = np.maximum(np.where(f0, np.abs(g0), 0.0), np.where(f1, np.abs(g1), 0.0))
        inside = np.ones(len(uv), bool) if self.trim is None else self.trim(uv)
        return d, uv, rho, inside, S

    # -- boundary ---------------------------------------------------------------------------
    def _boundary(self, pts: np.ndarray, skip_below: np.ndarray | None = None, n_seeds: int = 2):
        """Distance of points to the boundary curves (images of the trim curves).

        ``skip_below[i]``: a distance already achieved for point ``i`` by an interior foot; the
        boundary is refined only where the sampled boundary distance minus the sample spacing
        (a lower bound of the boundary distance) is below it.
        """
        self._prepare()
        c = self._cache
        n = len(pts)
        best = np.full(n, np.inf)
        foot = np.zeros((n, 3))
        if "tree_b" not in c:
            return best, foot
        d0, _ = c["tree_b"].query(pts)
        seg = c.setdefault("bseg", self._boundary_segment_length())
        need = np.ones(n, bool) if skip_below is None else (d0 - seg) < skip_below
        idx_n = np.flatnonzero(need)
        if len(idx_n) == 0:
            return best, foot
        _, idx = c["tree_b"].query(pts[idx_n], k=min(n_seeds, len(c["bP"])))
        idx = idx.reshape(len(idx_n), -1)
        nS = self.n_boundary_samples
        gr = 0.5 * (np.sqrt(5.0) - 1.0)
        for s in range(idx.shape[1]):
            j = idx[:, s]
            ci = c["bt"][j, 0].astype(int)
            tj = c["bt"][j, 1]
            for ic in np.unique(ci):
                sel = np.flatnonzero(ci == ic)
                gsel = idx_n[sel]
                cv = self.boundary[ic]
                dt = (cv.t1 - cv.t0) / (nS - 1)
                a = np.maximum(tj[sel] - dt, cv.t0)
                b = np.minimum(tj[sel] + dt, cv.t1)
                p = pts[gsel]

                def f(t, cv=cv, p=p):
                    return np.sum((self.eval(cv.uv(t)) - p) ** 2, axis=1)

                x1 = b - gr * (b - a)
                x2 = a + gr * (b - a)
                f1, f2 = f(x1), f(x2)
                for _ in range(40):  # bracket shrinks by 0.618^40 ~ 4e-9 (distance error ~ 1e-17)
                    left = f1 < f2
                    b = np.where(left, x2, b)
                    a = np.where(left, a, x1)
                    xn = np.where(left, b - gr * (b - a), a + gr * (b - a))
                    fn = f(xn)
                    x1o, x2o, f1o, f2o = x1, x2, f1, f2
                    x1 = np.where(left, xn, x2o)
                    f1 = np.where(left, fn, f2o)
                    x2 = np.where(left, x1o, xn)
                    f2 = np.where(left, f1o, fn)
                tm = 0.5 * (a + b)
                cand = np.stack([tm, np.full_like(tm, cv.t0), np.full_like(tm, cv.t1)])
                fc = np.stack([f(t) for t in cand])
                kbest = fc.argmin(axis=0)
                tb = cand[kbest, np.arange(len(sel))]
                db = np.sqrt(fc.min(axis=0))
                upd = db < best[gsel]
                best[gsel[upd]] = db[upd]
                foot[gsel[upd]] = self.eval(cv.uv(tb[upd]))
        return best, foot

    def _boundary_segment_length(self) -> float:
        c = self._cache
        P = c["bP"]
        L = np.linalg.norm(np.diff(P, axis=0), axis=1)
        brk = np.flatnonzero(np.diff(c["bt"][:, 0]) != 0)
        L[brk] = 0.0  # no segment between different curves
        return float(L.max()) if len(L) else 0.0

    # -- public ------------------------------------------------------------------------------
    def distance(self, pts: np.ndarray, n_seeds: int = 3, with_boundary: bool = True):
        """(distance, rho, on_boundary) for every point."""
        d, rho, onb, _ = self.distance_foot(pts, n_seeds, with_boundary)
        return d, rho, onb

    def distance_foot(self, pts: np.ndarray, n_seeds: int = 3, with_boundary: bool = True):
        """(distance, rho, on_boundary, foot) for every point; ``foot`` is the nearest point."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        d, uv, rho, inside, S = self._interior(pts, n_seeds)
        m = len(d) // max(n, 1)
        d = d.reshape(n, m)
        rho = rho.reshape(n, m)
        inside = inside.reshape(n, m)
        S = S.reshape(n, m, 3)
        # any in-trim critical-point candidate is a point of the face, so its distance is an upper
        # bound of the true distance (never an underestimate); the stationarity residual of the
        # selected candidate is returned and decides whether the value is *certified*
        dd = np.where(inside, d, np.inf)
        j = dd.argmin(axis=1)
        ar = np.arange(n)
        di = dd[ar, j]
        rho_best = np.where(np.isfinite(di), rho[ar, j], np.inf)
        foot = S[ar, j].copy()
        onb = np.zeros(n, bool)
        out = di.copy()
        if with_boundary and self.boundary:
            db, fb = self._boundary(pts, skip_below=out)
            onb = db < out
            out = np.minimum(out, db)
            foot[onb] = fb[onb]
            rho_best = np.where(onb, 0.0, rho_best)
        # no certified interior foot and no boundary: fall back to the best uncertified value
        miss = ~np.isfinite(out)
        if miss.any():
            jm = d[miss].argmin(axis=1)
            out[miss] = d[miss].min(axis=1)
            foot[miss] = S[miss][np.arange(miss.sum()), jm]
            rho_best[miss] = np.inf
        return out, rho_best, onb, foot

    # -- quadrature ------------------------------------------------------------------------
    def quadrature(self, n_cells: tuple[int, int] = (4, 4), order: int = 4):
        """Gauss-Legendre nodes ``uv`` and weights ``w`` (area element included) in the trim.

        Cells straddling the trim keep only nodes inside it (first-order accurate there; the
        caller estimates the quadrature error by comparing two densities).
        """
        x, wx = np.polynomial.legendre.leggauss(order)
        x, wx = 0.5 * (x + 1.0), 0.5 * wx
        nu, nv = n_cells
        du = (self.uv_hi[0] - self.uv_lo[0]) / nu
        dv = (self.uv_hi[1] - self.uv_lo[1]) / nv
        iu, iv = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
        uu = self.uv_lo[0] + (iu.ravel()[:, None] + x[None, :]) * du  # (cells, order)
        vv = self.uv_lo[1] + (iv.ravel()[:, None] + x[None, :]) * dv
        U = np.repeat(uu[:, :, None], order, axis=2).reshape(-1)
        V = np.repeat(vv[:, None, :], order, axis=1).reshape(-1)
        W = (wx[None, :, None] * wx[None, None, :] * np.ones((len(uu), 1, 1))).reshape(-1) * du * dv
        uv = np.c_[U, V]
        if self.trim is not None:
            keep = self.trim(uv)
            uv, W = uv[keep], W[keep]
        _, Su, Sv = self.deriv(uv)
        w = W * np.linalg.norm(np.cross(Su, Sv), axis=1)
        return uv, w


class ParamSurfaceSet:
    """Union of ``ParamFace``s: exact distance to the nearest point of any face."""

    def __init__(self, faces: list[ParamFace]):
        self.faces = faces

    def distance(self, pts: np.ndarray, n_seeds: int = 3, with_boundary: bool = True):
        d, rho, face, onb, _ = self.distance_foot(pts, n_seeds, with_boundary)
        return d, rho, face, onb

    def distance_foot(self, pts: np.ndarray, n_seeds: int = 3, with_boundary: bool = True):
        pts = np.asarray(pts, float).reshape(-1, 3)
        n = len(pts)
        ub = np.full(n, np.inf)
        for f in self.faces:
            ub = np.minimum(ub, f.upper_bound(pts))
        best = np.full(n, np.inf)
        rho = np.zeros(n)
        face = np.full(n, -1)
        onb = np.zeros(n, bool)
        foot = np.zeros((n, 3))
        for k, f in enumerate(self.faces):
            lo, hi = f.box()
            dx = np.maximum(np.maximum(lo - pts, pts - hi), 0.0)
            lb = np.sqrt((dx * dx).sum(axis=1))
            act = np.flatnonzero(lb <= ub * (1 + 1e-9) + 1e-12)
            if len(act) == 0:
                continue
            d, r, b, ft = f.distance_foot(pts[act], n_seeds, with_boundary)
            upd = d < best[act]
            sel = act[upd]
            best[sel], rho[sel], face[sel], onb[sel], foot[sel] = d[upd], r[upd], k, b[upd], ft[upd]
        return best, rho, face, onb, foot

    def quadrature(self, n_cells=(4, 4), order=4):
        uvs, ws, fid = [], [], []
        for k, f in enumerate(self.faces):
            uv, w = f.quadrature(n_cells, order)
            uvs.append(uv)
            ws.append(w)
            fid.append(np.full(len(w), k))
        return uvs, ws, fid
