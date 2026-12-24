"""Simple analytic fits on exact mesh vertices: plane, sphere, cylinder, cone, torus.

Seeds are closed-form (SVD, algebraic sphere, Gauss-map axis, Pluecker axis of the normal
lines, those of the facets and those of the vertices); cylinder, cone and torus are then refined
by Levenberg-Marquardt on the exact orthogonal distance. A fit is accepted by the caller through
the maximum vertex distance. Types are ordered by parameter count: plane (3) < sphere (4) <
cylinder (5) < cone (6) < torus (7). ``choose`` takes the simplest accepted type unless a richer
one fits at least ``BETTER`` times closer while the simplest is not already within
``EXACT_FRACTION`` of the tolerance: a short cylindrical band (a ring's wall) also passes as a
sphere through its equator, but the cylinder is the surface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import workclock

TYPE_ORDER = ("plane", "sphere", "cylinder", "cone", "torus")
EXACT_FRACTION = 0.1  # a fit this far inside the tolerance is taken as the surface
BETTER = 10.0  # a richer type wins when its largest vertex distance is this many times smaller
FOUND = 1e-6  # of a patch's size: a torus this close is the surface, no other start is tried


@dataclass(frozen=True, slots=True)
class Fit:
    kind: str
    params: dict
    max_resid: float
    rms: float


def _unit(v):
    n = float(np.sqrt(v.dot(v)))  # np.linalg.norm of a vector, without its overhead
    return v / n if n > 0 else v


def _cross3(a, b):
    """``np.cross`` of two 3-vectors (the same arithmetic, without its overhead: the fits
    build an axis at every residual evaluation)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])  # fmt: skip


def _frame(a):
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = _unit(_cross3(a, h))
    return e1, _cross3(a, e1)


def _axis(a0, u, v, frame=None):
    """Unit axis ``a0`` tilted by ``(u, v)`` in its frame (``frame``: ``_frame(a0)``, given
    once by a fit that builds many axes about one ``a0``)."""
    e1, e2 = _frame(a0) if frame is None else frame
    return _unit(a0 + u * e1 + v * e2)


# ---------------------------------------------------------------- distances ------------------
def dist_plane(P, g):
    return P @ g["n"] - g["d"]


def dist_sphere(P, g):
    return np.linalg.norm(P - g["c"], axis=1) - g["R"]


def dist_cylinder(P, g):
    q = P - g["p0"]
    return np.linalg.norm(q - np.outer(q @ g["a"], g["a"]), axis=1) - g["R"]


def dist_cone(P, g):
    q = P - g["apex"]
    h = q @ g["a"]
    r = np.linalg.norm(q - np.outer(h, g["a"]), axis=1)
    return r * np.cos(g["beta"]) - h * np.sin(g["beta"])


def dist_bspline(P, g):
    """Signed orthogonal distance to a fitted freeform surface (``recon.freeform``)."""
    return g["surface"].distance(P)


def dist_torus(P, g):
    q = P - g["c"]
    z = q @ g["a"]
    rho = np.linalg.norm(q - np.outer(z, g["a"]), axis=1)
    return np.hypot(rho - g["R"], z) - g["r"]


DIST = {
    "plane": dist_plane,
    "sphere": dist_sphere,
    "cylinder": dist_cylinder,
    "cone": dist_cone,
    "torus": dist_torus,
    "bspline": dist_bspline,
}


def residuals(kind: str, g: dict, P: np.ndarray) -> np.ndarray:
    return DIST[kind](P, g)


def _finish(kind, g, P):
    r = np.abs(residuals(kind, g, P))
    if not np.all(np.isfinite(r)):
        return None
    return Fit(kind, g, float(r.max()), float(np.sqrt(np.mean(r * r))))


# ---------------------------------------------------------------- fits -----------------------
def fit_plane(P, w=None):
    """Least squares plane; ``w``: point weights (the area each vertex stands for: a mesh
    samples a surface, and a finely tessellated band of a tangent fillet must not outweigh
    the large facets of the plane it touches)."""
    if w is None:
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    else:
        w = np.asarray(w, float) / max(float(np.sum(w)), 1e-300)
        c = w @ P
        _, _, vt = np.linalg.svd((P - c) * np.sqrt(w)[:, None], full_matrices=False)
    n = vt[-1]
    return _finish("plane", {"n": n, "d": float(n @ c)}, P)


def fit_sphere(P):
    c0 = P.mean(axis=0)
    q = P - c0
    A = np.c_[2 * q, np.ones(len(q))]
    b = (q * q).sum(axis=1)
    try:
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    c = x[:3]
    r2 = x[3] + c @ c
    if r2 <= 0:
        return None
    return _finish("sphere", {"c": c + c0, "R": float(np.sqrt(r2))}, P)


def _circle_kasa(x, y):
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    return sol[0], sol[1], float(np.sqrt(max(r2, 0.0)))


def _jacobian(kind: str, g: dict, P: np.ndarray, shifts, tilt) -> np.ndarray:
    """Derivatives of the distances of ``P`` by the fit's parameters: the position moved along
    each of ``shifts``, the axis tilted (``tilt``: ``(e1, e2, a0, u, v)`` of ``_axis``) and the
    surface's own parameters. With ``w`` the unit radial direction, ``h`` the height and ``r``
    the radius of a point: tilting the axis by ``da`` changes ``h`` by ``r w.da`` and ``r`` by
    ``-h w.da``. (Report 36, priority 6: finite differences took seven evaluations each.)"""
    a = g["a"]
    q = P - g[{"cylinder": "p0", "cone": "apex", "torus": "c"}[kind]]
    h = q @ a
    w = q - np.outer(h, a)
    r = np.sqrt(np.einsum("ij,ij->i", w, w))
    w = w / np.maximum(r, 1e-300)[:, None]
    if kind == "cylinder":  # d = r - R
        grad, turn = w, -h
        own = [np.full(len(P), -1.0)]
    elif kind == "cone":  # d = r cos b - h sin b
        c, s = np.cos(g["beta"]), np.sin(g["beta"])
        grad, turn = c * w - s * a, -(h * c + r * s)
        own = [-r * s - h * c]
    else:  # d = |(r - R, h)| - r_tube
        t = r - g["R"]
        n = np.maximum(np.hypot(t, h), 1e-300)
        grad = (t[:, None] * w + np.outer(h, a)) / n[:, None]
        turn = h * g["R"] / n
        own = [-t / n, np.full(len(P), -1.0)]
    e1, e2, a0, u, v = tilt
    size = float(np.linalg.norm(a0 + u * e1 + v * e2))
    cols = [-(grad @ d) for d in shifts]
    turns = [turn * (w @ e1) / size, turn * (w @ e2) / size]
    return np.stack([*turns, *cols, *own] if kind == "cylinder" else [*cols, *turns, *own], axis=1)


def _refine(kind, x0, P, build, tol, refine=True, jac=None):
    if not refine:  # the closed-form seed as it is (exact on exact data)
        return _finish(kind, build(np.asarray(x0, float)), P)

    def fun(x):
        return residuals(kind, build(x), P)

    try:
        sol = least_squares(fun, x0, jac=jac or "2-point", method="lm", xtol=1e-14, ftol=1e-14,
                            max_nfev=120 if refine is True else int(refine))  # fmt: skip
    except ValueError, np.linalg.LinAlgError:
        return None
    return _finish(kind, build(sol.x), P)


def fit_cylinder(P, FN, init=None, refine=True):
    if init is not None:  # warm start from a fit of an overlapping patch
        a0, p0, R = np.asarray(init["a"], float), np.asarray(init["p0"], float), init["R"]
        e1, e2 = _frame(a0)
    else:
        c0 = P.mean(axis=0)
        q = P - c0
        w, v = np.linalg.eigh(FN.T @ FN)
        a0 = v[:, 0]
        e1, e2 = _frame(a0)
        cx, cy, R = _circle_kasa(q @ e1, q @ e2)
        if R <= 0:
            return None
        p0 = c0 + cx * e1 + cy * e2

    def build(x):
        a = _axis(a0, x[0], x[1], (e1, e2))
        return {"p0": p0 + x[2] * e1 + x[3] * e2, "a": a, "R": x[4]}

    def jac(x):
        return _jacobian("cylinder", build(x), P, (e1, e2), (e1, e2, a0, x[0], x[1]))

    return _refine("cylinder", np.array([0, 0, 0, 0, R]), P, build, 1e-10, refine, jac)


def fit_cone(P, FN, TC, init=None, refine=True):
    """Seeds: Gauss-map axis (facet normals on a small circle), apex from the facet planes;
    ``init``: a fit of an overlapping patch (warm start, the only seed)."""
    c0 = P.mean(axis=0)
    nc = FN - FN.mean(axis=0)
    _, v = np.linalg.eigh(nc.T @ nc)
    a = v[:, 0]
    try:
        apex_ls, *_ = np.linalg.lstsq(FN, np.einsum("ij,ij->i", FN, TC), rcond=1e-6)
    except np.linalg.LinAlgError:
        apex_ls = c0 - 2.0 * np.ptp(P) * a
    ext = float(np.ptp(P, axis=0).max())
    seeds = []
    for sign in (1.0, -1.0):
        aa = sign * a
        beta = float(np.arcsin(np.clip(abs(np.mean(FN @ aa)), 1e-3, 0.99)))
        if (c0 - apex_ls) @ aa > 0:
            seeds.append((apex_ls, aa, beta))
        seeds.append((c0 - 2.0 * ext * aa, aa, beta))
    if init is not None:
        seeds = [(np.asarray(init["apex"], float), np.asarray(init["a"], float),
                  float(init["beta"]))]  # fmt: skip
    best = None
    for apex, aa, be in seeds:
        e1, e2 = _frame(aa)

        def build(x, aa=aa, apex=apex, e1=e1, e2=e2):
            return {
                "apex": apex + x[0] * aa + x[1] * e1 + x[2] * e2,
                "a": _axis(aa, x[3], x[4], (e1, e2)),
                "beta": x[5],
            }

        def jac(x, aa=aa, e1=e1, e2=e2, build=build):
            return _jacobian("cone", build(x), P, (aa, e1, e2), (e1, e2, aa, x[3], x[4]))

        f = _refine("cone", np.array([0, 0, 0, 0, 0, be]), P, build, 1e-10, refine, jac)
        if f is not None and (best is None or f.max_resid < best.max_resid):
            best = f
        if best is not None and best.max_resid < 1e-8:
            break
    return best


def _torus_of_normals(P, X, N):
    """``(centre, axis, R, r)`` of the torus through ``P`` with the normals ``N`` at ``X``, or
    ``None``. The normals of a surface of revolution all meet its axis: a linear condition on
    the axis' line coordinates; its profile through ``P`` is then a circle."""
    c0 = P.mean(axis=0)
    size = float(np.abs(P - c0).max())  # (a small patch far from 1 mm across, too)
    if size <= 0 or len(N) < 6:
        return None
    q, x = (P - c0) / size, (X - c0) / size
    sol = np.linalg.svd(np.c_[np.cross(x, N), N], full_matrices=False)[2][-1]
    na = np.linalg.norm(sol[:3])
    if na < 1e-9:
        return None
    a, m = sol[:3] / na, sol[3:] / na
    cax = np.cross(a, m)  # closest point of the axis to the (centred) origin
    z = (q - cax) @ a
    rho = np.linalg.norm((q - cax) - np.outer(z, a), axis=1)
    cx, cy, r = _circle_kasa(rho, z)
    if r <= 0 or cx <= 0:
        return None
    return c0 + size * (cax + cy * a), a, size * float(cx), size * r


def fit_torus(P, FN, TC, VN, init=None, refine=True):
    """Two starts, each with half of the evaluations. The facets' normals at ``TC``
    (``meshctx.middles``) lead a patch of twelve facets to its torus: 115 of 135 patches on the
    tori of Fusion 116576, where the vertices' normals, one-sided on most of so small a patch,
    lead 6. On an uneven mesh, or one with noise, those are the better ones."""
    if init is not None:  # warm start from a fit of an overlapping patch
        return _torus_from(P, np.asarray(init["c"], float), np.asarray(init["a"], float),
                           float(init["R"]), float(init["r"]), refine)  # fmt: skip
    if VN is None or len(VN) < 8:
        return None
    half = refine and (120 if refine is True else int(refine)) // 2
    best, exact = None, FOUND * float(np.ptp(P, axis=0).max())
    for X, N in ((TC, FN), (P, VN)):
        start = _torus_of_normals(P, X, N)
        f = None if start is None else _torus_from(P, *start, half)
        if f is not None and (best is None or f.max_resid < best.max_resid):
            best = f
        if best is not None and best.max_resid <= exact:
            break
    return best


def _torus_from(P, cen_, a_, R_, r_, refine=True):
    f1, f2 = _frame(a_)

    def build(x):
        return {
            "c": cen_ + x[0] * f1 + x[1] * f2 + x[2] * a_,
            "a": _axis(a_, x[3], x[4], (f1, f2)),
            "R": x[5],
            "r": x[6],
        }

    def jac(x):
        return _jacobian("torus", build(x), P, (f1, f2, a_), (f1, f2, a_, x[3], x[4]))

    return _refine("torus", np.array([0, 0, 0, 0, 0, R_, r_]), P, build, 1e-10, refine, jac)


MAX_FIT_POINTS = 300


def _stride(n: int, k: int) -> np.ndarray:
    return np.unique(np.linspace(0, n - 1, k).astype(np.int64))


def fit_type(kind, P, FN, TC, VN, W=None, init=None, refine=True):
    """Fit one type. Large regions are fitted on a deterministic subsample (at most
    ``MAX_FIT_POINTS`` vertices / triangles) and the residual is then evaluated on all vertices.
    ``FN``, ``TC``: the facets' normals and the points they belong to; ``VN``: the vertices'.
    ``W``: per-vertex areas (a plane is fitted area-weighted). ``init``: parameters of the same
    type fitted to an overlapping patch, the start of the refinement (a warm start).
    ``refine``: a number bounds the refinement's evaluations (data exact on its surface
    converges in a few tens). ``refine=False``: the closed-form estimate without it
    (exact on exact data, e.g. a CAD export; a caller refines only what it keeps)."""
    if len(P) < {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}[kind]:
        return None
    workclock.spend(1.0)
    if kind == "plane":
        return fit_plane(P, W)
    sub = len(P) > MAX_FIT_POINTS
    Ps, VNs, FNs, TCs = P, VN, FN, TC
    if sub:
        iv = _stride(len(P), MAX_FIT_POINTS)
        it = _stride(len(FN), MAX_FIT_POINTS)
        Ps, VNs, FNs, TCs = P[iv], VN[iv], FN[it], TC[it]
    if kind == "sphere":
        f = fit_sphere(Ps)
    elif kind == "cylinder":
        f = fit_cylinder(Ps, FNs, init, refine)
    elif kind == "cone":
        f = fit_cone(Ps, FNs, TCs, init, refine)
    else:
        f = fit_torus(Ps, FNs, TCs, VNs, init, refine)
    if f is None or not sub:
        return f
    return _finish(kind, f.params, P)


def choose(types, fit_of, accepted, tau: float, facets_exact=None):
    """The simplest type of ``types`` whose fit (``fit_of(kind)``) is ``accepted``, unless a
    richer type's accepted fit is ``BETTER`` times closer and the simplest is not within
    ``EXACT_FRACTION * tau``; else the best-fitting rejected one. Returns (fit, accepted).

    ``facets_exact(fit)`` (``meshctx.MeshCtx.facets_exact``; report 36, priority 4): a fit
    exact at the vertices must leave the facets no farther from the surface than the mesh's own
    chord error, or a richer type that is exact in both respects is the surface. Vertices on
    two circles do not tell a cylinder from the sphere through them; the facets between them
    do (Fusion 117695: the holes of a 0.27 mm plate were spheres 0.045 mm off their facets)."""
    best = None
    for i, kind in enumerate(types):
        f = fit_of(kind)
        if f is None:
            continue
        if accepted(f):
            exact = f.max_resid <= EXACT_FRACTION * tau
            loose = None  # closer at the vertices, but not on the facets between them
            if not exact or (facets_exact is not None and not facets_exact(f)):
                need = EXACT_FRACTION * tau if exact else f.max_resid / BETTER
                for richer in types[i + 1 :]:
                    g = fit_of(richer)
                    if g is None or g.max_resid > need or not accepted(g):
                        continue
                    if (facets_exact is None or g.max_resid > EXACT_FRACTION * tau
                            or facets_exact(g)):  # fmt: skip
                        return g, True
                    loose = loose or g
            if loose is not None and not exact:
                return loose, True
            return f, True
        if best is None or f.rms < best.rms:
            best = f
    return best, False


def fit_simplest(P, FN, TC, VN, tau: float, types=TYPE_ORDER):
    """``choose`` over ``types`` with the maximum vertex distance within ``tau``.

    Returns (fit or None, accepted flag).
    """
    return choose(tuple(types), lambda k: fit_type(k, P, FN, TC, VN),
                  lambda f: f.max_resid <= tau, tau)  # fmt: skip


# ---------------------------------------------------------------- facet consistency ----------
def kappa_max(kind: str, g: dict, pts: np.ndarray) -> np.ndarray:
    """Upper bound of the principal curvature of the surface at ``pts`` (zero for a plane)."""
    n = len(pts)
    if kind == "plane":
        return np.zeros(n)
    if kind == "sphere":
        return np.full(n, 1.0 / g["R"])
    if kind == "cylinder":
        return np.full(n, 1.0 / g["R"])
    if kind == "cone":
        q = pts - g["apex"]
        h = q @ g["a"]
        r = np.maximum(np.linalg.norm(q - np.outer(h, g["a"]), axis=1), 1e-9)
        return abs(np.cos(g["beta"])) / r
    if kind == "bspline":  # largest principal curvature at the closest surface point
        return g["surface"].curvature_max(pts)
    return np.full(n, max(1.0 / g["r"], 1.0 / max(abs(g["R"] - g["r"]), 1e-9)))


def facet_distance(kind: str, g: dict, V: np.ndarray, tris: np.ndarray,
                   accept_mm=None) -> np.ndarray:  # fmt: skip
    """Per triangle: the largest distance of its centroid and edge midpoints to the surface.
    ``accept_mm`` (per triangle or scalar, B-spline only): the caller only asks whether the
    distances are within it, so a point within it is not searched further (exact above)."""
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    pts = np.concatenate([(a + b + c) / 3, 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)])
    if kind == "bspline" and accept_mm is not None:
        acc = np.tile(np.broadcast_to(np.asarray(accept_mm, float), (len(tris),)), 4)
        return np.abs(g["surface"].distance(pts, accept=acc)).reshape(4, -1).max(axis=0)
    return np.abs(residuals(kind, g, pts)).reshape(4, -1).max(axis=0)


def facet_ok(
    kind: str, g: dict, V: np.ndarray, tris: np.ndarray, tau: float, cap: float | None = None,
    exact: bool = False,
) -> np.ndarray:
    """Facet consistency of docs/research/02 section 9.3, per triangle.

    The distance of the centroid and of the three edge midpoints from the surface must not
    exceed c^2 kappa / 8 + tau (c: longest edge, kappa: surface curvature at the centroid).
    ``cap`` bounds the sagitta term by the mesh's own faceting error: on a long thin triangle
    c^2 kappa / 8 is far larger than any real chord error, which let a sphere through two
    boundary circles pass for the cone between them.

    ``exact``: ``tau`` is the band of exact vertices, far below the sagitta, and the sagitta's
    own bound has to hold: c^2 kappa / 8 is an edge midpoint's; a point of the facet is within
    rho = c / sqrt(3) of its smallest enclosing circle's centre (Jung), so up to the sagitta
    of a chord 2 rho, R - sqrt(R^2 - rho^2) with R = 1 / kappa: c^2 kappa / 6 to first order.
    """
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    longest = np.max(
        [
            np.linalg.norm(b - a, axis=1),
            np.linalg.norm(c - b, axis=1),
            np.linalg.norm(a - c, axis=1),
        ],
        axis=0,
    )
    cen = (a + b + c) / 3
    d = facet_distance(kind, g, V, tris)
    kap = kappa_max(kind, g, cen)
    if exact:
        rho2 = longest**2 / 3.0
        sag = kap * rho2 / (1.0 + np.sqrt(np.maximum(1.0 - kap * kap * rho2, 0.0)))
    else:
        sag = longest**2 * kap / 8.0
    if cap is not None:
        sag = np.minimum(sag, cap)
    return d <= sag + tau
