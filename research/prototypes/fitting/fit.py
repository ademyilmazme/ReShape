"""Analytic-surface fitting prototypes: faithful (Lukacs/Marshall) LM and orthogonal-distance LM.

Both methods start from the *same* closed-form / Gauss-map seeds so that only the
parametrisation differs. All data are translated to the centroid and scaled to unit size
(``prepare``) unless ``raw=True``. Reported residuals are always exact orthogonal distances.

Geometry dictionaries (see ``geom.dist``):
  plane {n, d}; sphere {c, R}; cylinder {p0, a, R}; cone {apex, a, beta} (a points from the
  apex towards the data); torus {C, a, R, r}.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from scipy.optimize import least_squares

from .geom import PARAM_COUNT, dist, unit

_REPO = Path(__file__).resolve().parents[3]


def _load_formulas():
    path = _REPO / "docs" / "research" / "support" / "check_fitting_formulas.py"
    spec = importlib.util.spec_from_file_location("check_fitting_formulas", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFF = _load_formulas()  # verified faithful-distance formulas (read-only import)
HALF_PI = math.pi / 2


# ------------------------------------------------------------------------ preparation --------
@dataclass
class Prep:
    centre: np.ndarray
    scale: float

    def fwd(self, x):
        return (np.asarray(x) - self.centre) / self.scale

    def inv(self, x):
        return np.asarray(x) * self.scale + self.centre


def prepare(points: np.ndarray, raw: bool = False) -> Prep:
    if raw:
        return Prep(np.zeros(3), 1.0)
    c = points.mean(axis=0)
    s = float(np.sqrt(np.mean(np.sum((points - c) ** 2, axis=1))))
    return Prep(c, s if s > 0 else 1.0)


def geom_to_local(kind: str, g: dict, pr: Prep) -> dict:
    out = {}
    for k, v in g.items():
        if k in ("p0", "apex", "C", "c"):
            out[k] = (v - pr.centre) / pr.scale
        elif k in ("R", "r"):
            out[k] = v / pr.scale
        elif k == "d":
            out[k] = (v - g["n"] @ pr.centre) / pr.scale
        else:
            out[k] = v
    return out


def geom_to_orig(kind: str, g: dict, pr: Prep) -> dict:
    out = {}
    for k, v in g.items():
        if k in ("p0", "apex", "C", "c"):
            out[k] = v * pr.scale + pr.centre
        elif k in ("R", "r"):
            out[k] = v * pr.scale
        elif k == "d":
            out[k] = v * pr.scale + g["n"] @ pr.centre
        else:
            out[k] = v
    return out


# ------------------------------------------------------------------------------ seeds ---------
def pratt(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Pratt circle/sphere fit (generalised eigenproblem); returns (centre, radius) or None."""
    m = points.shape[1]
    z = np.c_[np.sum(points**2, axis=1), points, np.ones(len(points))]
    mm = z.T @ z / len(points)
    b = np.zeros((m + 2, m + 2))
    b[1 : m + 1, 1 : m + 1] = np.eye(m)
    b[0, m + 1] = b[m + 1, 0] = -2.0
    w, v = eig(mm, b)
    best, best_val = None, np.inf
    for i in range(len(w)):
        if not np.isfinite(w[i]) or abs(w[i].imag) > 1e-9 * max(1.0, abs(w[i].real)):
            continue
        vec = v[:, i].real
        q = vec @ b @ vec
        if q <= 0:
            continue
        if abs(w[i].real) < best_val:
            best_val, best = abs(w[i].real), vec / math.sqrt(q)
    if best is None:
        return None
    a, bb, c = best[0], best[1 : m + 1], best[-1]
    if abs(a) < 1e-14:
        return None
    centre = -bb / (2 * a)
    r2 = centre @ centre - c / a
    if r2 <= 0:
        return None
    return centre, math.sqrt(r2)


def seed_plane(p: np.ndarray) -> dict:
    c = p.mean(axis=0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][-1]
    return {"n": n, "d": float(n @ c)}


def seed_sphere(p: np.ndarray) -> dict | None:
    r = pratt(p)
    if r is None or r[1] > 1e4:
        # nearly flat: large sphere tangent to the best plane
        pl = seed_plane(p)
        ext = float(np.max(np.linalg.norm(p - p.mean(axis=0), axis=1)))
        big = 20.0 * max(ext, 1e-3)
        return {"c": p.mean(axis=0) + big * pl["n"], "R": big}
    return {"c": r[0], "R": r[1]}


def seed_cylinder(p: np.ndarray, normals: np.ndarray) -> dict | None:
    w, v = np.linalg.eigh(normals.T @ normals)
    a = v[:, 0]
    e1 = unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0]))
    e2 = np.cross(a, e1)
    uv = np.c_[p @ e1, p @ e2]
    r = pratt(uv)
    if r is None or r[1] > 1e4:
        ext = float(np.max(np.linalg.norm(p - p.mean(axis=0), axis=1)))
        big = 20.0 * max(ext, 1e-3)
        n = unit(np.mean(normals, axis=0))
        n = unit(n - (n @ a) * a)
        centre = p.mean(axis=0) + big * n
        centre = centre - ((centre - p.mean(axis=0)) @ a) * a
        return {"p0": centre, "a": a, "R": big}
    centre = r[0][0] * e1 + r[0][1] * e2 + (p.mean(axis=0) @ a) * a
    return {"p0": centre, "a": a, "R": r[1]}


def seed_cone_gauss(p: np.ndarray, normals: np.ndarray) -> tuple[dict | None, float]:
    """Gauss-map seed: normals lie on a small circle; plane fit gives axis and half angle."""
    nm = normals.mean(axis=0)
    cov = (normals - nm).T @ (normals - nm)
    a = np.linalg.eigh(cov)[1][:, 0]
    c = float(nm @ a)
    sb = min(1.0, abs(c))
    if sb < 1e-6:
        return None, np.inf
    beta = math.asin(sb)
    sv = np.linalg.svd(normals, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    apex = np.linalg.lstsq(normals, np.sum(normals * p, axis=1), rcond=1e-12)[0]
    if np.mean((p - apex) @ a) < 0:
        a = -a
    g = {"apex": apex, "a": a, "beta": beta}
    ext = float(np.max(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    if not np.all(np.isfinite(apex)) or float(np.max(np.abs(dist("cone", g, p)))) > 2 * ext:
        return None, cond
    return g, cond


def seeds_cone_from_cylinder(cyl: dict, p: np.ndarray, beta0_deg: float = 1.0) -> list[dict]:
    out = []
    b0 = math.radians(beta0_deg)
    pc = p.mean(axis=0)
    pc_axis = cyl["p0"] + ((pc - cyl["p0"]) @ cyl["a"]) * cyl["a"]
    for sgn in (1.0, -1.0):
        a = sgn * cyl["a"]
        out.append({"apex": pc_axis - a * cyl["R"] / math.tan(b0), "a": a, "beta": b0})
    return out


# -------------------------------------------------------- faithful parametrisation conversion --
def _frame(x: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    y = y_hint - (y_hint @ x) * x
    if np.linalg.norm(y) < 1e-9:
        y = np.cross(x, [1.0, 0.0, 0.0] if abs(x[0]) < 0.9 else [0.0, 1.0, 0.0])
    y = unit(y)
    return np.array([x, y, np.cross(x, y)])


def geom_to_faithful(kind: str, g: dict, hint: np.ndarray | None = None):
    """Faithful parameters (base point = origin) and the rotation Rf (local -> faithful frame)."""
    hint = np.array([0.0, 1.0, 0.0]) if hint is None else hint
    if kind == "sphere":
        d = float(np.linalg.norm(g["c"]))
        n0 = g["c"] / d if d > 1e-12 else unit(hint)
        rf = _frame(n0, hint)
        return np.array([d - g["R"], 0.0, HALF_PI, 1.0 / g["R"]]), rf
    if kind == "cylinder":
        a = g["a"]
        v = g["p0"] - (g["p0"] @ a) * a
        d = float(np.linalg.norm(v))
        n0 = v / d if d > 1e-12 else unit(np.cross(a, hint))
        rf = _frame(n0, a)
        return np.array([d - g["R"], 0.0, HALF_PI, 1.0 / g["R"], HALF_PI]), rf
    if kind == "cone":
        a, be = g["a"], g["beta"]
        q = -g["apex"]
        hb = float(q @ a)
        rv = q - hb * a
        rb = float(np.linalg.norm(rv))
        u = rv / rb if rb > 1e-12 else unit(np.cross(a, hint))
        s = rb * math.sin(be) + hb * math.cos(be)
        if s <= 1e-9:
            return None
        rho0, h0 = s * math.sin(be), s * math.cos(be)
        n0 = -math.cos(be) * u + math.sin(be) * a
        p0 = g["apex"] + h0 * a + rho0 * u
        rho = float(p0 @ n0)
        k = math.cos(be) / rho0
        rf = _frame(n0, a)
        af = rf @ a
        return np.array([rho, 0.0, HALF_PI, k, math.atan2(af[1], af[0]), HALF_PI]), rf
    raise ValueError(kind)


def faithful_to_geom(kind: str, s: np.ndarray, rf: np.ndarray) -> dict | None:
    """Faithful parameters (in frame rf) back to a geometry dictionary in the local frame."""
    rho, phi, theta = s[0], s[1], s[2]
    n = CFF.unit_from_angles(phi, theta)
    if kind == "plane":
        return {"n": rf.T @ n, "d": float(rho)}
    k = s[3]
    if abs(k) < 1e-14:
        return None
    if kind == "sphere":
        return {"c": rf.T @ ((rho + 1 / k) * n), "R": abs(1 / k)}
    if kind == "cylinder":
        a = CFF.cylinder_axis(phi, theta, s[4])
        return {"p0": rf.T @ ((rho + 1 / k) * n), "a": rf.T @ a, "R": abs(1 / k)}
    if kind == "cone":
        _, a, apex, nu, _ = CFF.cone_frame(s)
        side = 1.0 if (rho * n - apex) @ a >= 0 else -1.0
        return {"apex": rf.T @ apex, "a": rf.T @ (side * a), "beta": math.asin(min(1.0, abs(nu)))}
    if kind == "torus":
        c, a, _, major, minor = CFF.torus_geometry(s)
        return {"C": rf.T @ c, "a": rf.T @ a, "R": float(major), "r": float(abs(minor))}
    raise ValueError(kind)


def torus_seeds(p: np.ndarray, cyl: dict | None, sph: dict | None, s0: float = 0.05):
    """Faithful torus seeds (s, Rf): near-cylinder (both signs of s) and near-sphere."""
    out = []
    if cyl is not None:
        sc, rfc = geom_to_faithful("cylinder", cyl)
        n0 = rfc[0]
        t = cyl["a"]
        rf = np.array([n0, np.cross(t, n0), t])
        for sg in (1.0, -1.0):
            out.append(
                (
                    f"torus_from_cylinder_{sg:+.0f}",
                    np.array([sc[0], 0.0, HALF_PI, sc[3], sg * s0, HALF_PI, HALF_PI]),
                    rf,
                )
            )
    if sph is not None:
        ss, rfs = geom_to_faithful("sphere", sph)
        n0 = rfs[0]
        q = p - p.mean(axis=0)
        w, v = np.linalg.eigh(q.T @ q)
        for j in (2, 1):
            rf = _frame(n0, v[:, j])
            out.append(
                (
                    f"torus_from_sphere_{j}",
                    np.array([ss[0], 0.0, HALF_PI, ss[3], ss[3] * 1.25, HALF_PI, HALF_PI]),
                    rf,
                )
            )
    return out


# ----------------------------------------------------------------------------- results --------
@dataclass
class Fit:
    kind: str
    method: str
    geom: dict | None  # original coordinates
    resid: np.ndarray | None  # exact signed distances at the points (original units)
    nfev: int = 0
    nstarts: int = 0
    success: bool = False
    cond: float = float("nan")
    seed: str = ""
    n_params: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def sse(self) -> float:
        return float(np.sum(self.resid**2)) if self.resid is not None else float("inf")

    @property
    def max_abs(self) -> float:
        return float(np.max(np.abs(self.resid))) if self.resid is not None else float("inf")

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.resid**2))) if self.resid is not None else float("inf")


def _safe(fun):
    def wrapped(x):
        try:
            r = fun(x)
        except FloatingPointError, ValueError, np.linalg.LinAlgError:
            return None
        return r

    return wrapped


class _Counter:
    def __init__(self, fun, n):
        self.fun, self.n, self.calls = fun, n, 0

    def __call__(self, x):
        self.calls += 1
        with np.errstate(all="ignore"):
            r = self.fun(x)
        return np.where(np.isfinite(r), r, 1e6)


def run_lm(fun, x0, tol: float):
    ctr = _Counter(fun, len(x0))
    res = least_squares(
        ctr,
        x0,
        method="lm",
        xtol=tol,
        ftol=tol,
        gtol=tol,
        x_scale="jac",
        max_nfev=150 * (len(x0) + 1),
    )
    try:
        cond = float(np.linalg.cond(res.jac))
    except np.linalg.LinAlgError:
        cond = float("inf")
    return res, ctr.calls, cond


# ------------------------------------------------------------------- faithful fitting --------
def _faithful_fun(kind: str, pf: np.ndarray):
    if kind == "sphere":
        return lambda s: CFF.sphere_faithful(s, pf)
    if kind == "cylinder":
        return lambda s: CFF.cylinder_faithful(s, pf)
    if kind == "cone":
        return lambda s: CFF.cone_faithful(s, pf)
    if kind == "torus":

        def f(s):
            eps = 1.0 if s[3] * (s[3] - s[4]) >= 0 else -1.0  # eps = sign(k(k-s)), re-evaluated
            return CFF.torus_faithful(s, pf, eps)

        return f
    raise ValueError(kind)


def fit_faithful(kind: str, p_loc: np.ndarray, starts: list, tol: float):
    """starts: list of (name, s0, Rf). Returns best (geom_local, nfev, cond, name, nstart)."""
    best = None
    total = 0
    for name, s0, rf in starts:
        pf = p_loc @ rf.T
        res, nf, cond = run_lm(_faithful_fun(kind, pf), s0, tol)
        total += nf
        g = faithful_to_geom(kind, res.x, rf)
        if g is None or not np.all(np.isfinite(res.x)):
            continue
        with np.errstate(all="ignore"):
            sse = float(np.sum(dist(kind, g, p_loc) ** 2))
        if not np.isfinite(sse):
            continue
        if best is None or res.cost < best[0]:
            best = (res.cost, g, cond, name, sse)
    if best is None:
        return None, total, float("nan"), "", len(starts)
    return best[1], total, best[2], best[3], len(starts)


# --------------------------------------------------------- orthogonal-distance fitting ---------
def _axis_frame(a: np.ndarray) -> np.ndarray:
    e1 = unit(np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]))
    return np.array([e1, np.cross(a, e1), a])


def _odf_pack(kind: str, g: dict):
    """Seed geometry -> (x0, frame rows, unpack(x, frame) -> geometry, residual builder)."""
    if kind == "sphere":
        return np.r_[g["c"], g["R"]], np.eye(3)
    fr = _axis_frame(g["a"])
    if kind == "cylinder":
        p0 = fr @ g["p0"]
        return np.array([p0[0], p0[1], 0.0, 0.0, g["R"]]), fr
    if kind == "cone":
        ap = fr @ g["apex"]
        return np.r_[ap, 0.0, 0.0, g["beta"]], fr
    if kind == "torus":
        c = fr @ g["C"]
        return np.r_[c, 0.0, 0.0, g["R"], g["r"]], fr
    raise ValueError(kind)


def _odf_unpack(kind: str, x: np.ndarray, fr: np.ndarray) -> dict:
    if kind == "sphere":
        return {"c": x[:3].copy(), "R": float(x[3])}
    if kind == "cylinder":
        a = unit(np.array([x[2], x[3], 1.0]))
        return {"p0": fr.T @ np.array([x[0], x[1], 0.0]), "a": fr.T @ a, "R": float(x[4])}
    if kind == "cone":
        a = unit(np.array([x[3], x[4], 1.0]))
        return {"apex": fr.T @ x[:3], "a": fr.T @ a, "beta": float(x[5])}
    if kind == "torus":
        a = unit(np.array([x[3], x[4], 1.0]))
        return {"C": fr.T @ x[:3], "a": fr.T @ a, "R": float(x[5]), "r": float(x[6])}
    raise ValueError(kind)


def fit_odf_one(kind: str, p_loc: np.ndarray, g0: dict, tol: float, restarts: int = 2):
    """Orthogonal-distance LM with the standard (centre/axis/radius) parametrisation."""
    g = g0
    total = 0
    cond = float("nan")
    for _ in range(restarts + 1):
        x0, fr = _odf_pack(kind, g)
        pf = p_loc @ fr.T if kind != "sphere" else p_loc

        if kind == "sphere":

            def fun(x, pf=pf):
                return np.linalg.norm(pf - x[:3], axis=1) - x[3]

        elif kind == "cylinder":

            def fun(x, pf=pf):
                a = x[2:4]
                d3 = unit(np.array([a[0], a[1], 1.0]))
                q = pf - np.array([x[0], x[1], 0.0])
                h = q @ d3
                return np.linalg.norm(q - h[:, None] * d3, axis=1) - x[4]

        elif kind == "cone":

            def fun(x, pf=pf):
                d3 = unit(np.array([x[3], x[4], 1.0]))
                q = pf - x[:3]
                h = q @ d3
                rho = np.linalg.norm(q - h[:, None] * d3, axis=1)
                return rho * math.cos(x[5]) - np.abs(h) * math.sin(x[5])

        else:

            def fun(x, pf=pf):
                d3 = unit(np.array([x[3], x[4], 1.0]))
                q = pf - x[:3]
                h = q @ d3
                rho = np.linalg.norm(q - h[:, None] * d3, axis=1)
                return np.hypot(rho - x[5], h) - x[6]

        res, nf, cond = run_lm(fun, x0, tol)
        total += nf
        if not np.all(np.isfinite(res.x)):
            break
        g_new = _odf_unpack(kind, res.x, fr)
        tilt = (
            float(np.max(np.abs(res.x[2:4])))
            if kind == "cylinder"
            else (float(np.max(np.abs(res.x[3:5]))) if kind in ("cone", "torus") else 0.0)
        )
        g = g_new
        if tilt < 0.02:
            break
    return g, total, cond


def fit_odf(kind: str, p_loc: np.ndarray, seed_geoms: list, tol: float):
    best = None
    total = 0
    for name, g0 in seed_geoms:
        try:
            g, nf, cond = fit_odf_one(kind, p_loc, g0, tol)
        except ValueError, FloatingPointError, np.linalg.LinAlgError:
            continue
        total += nf
        with np.errstate(all="ignore"):
            sse = float(np.sum(dist(kind, g, p_loc) ** 2))
        if np.isfinite(sse) and (best is None or sse < best[0]):
            best = (sse, g, cond, name)
    if best is None:
        return None, total, float("nan"), "", len(seed_geoms)
    return best[1], total, best[2], best[3], len(seed_geoms)


# ---------------------------------------------------------------------------- driver ----------
def make_seeds(p_loc: np.ndarray, normals: np.ndarray) -> dict:
    """Closed-form / Gauss-map seeds (local frame), shared by both fitting methods."""
    sd: dict = {"plane": seed_plane(p_loc)}
    sd["sphere"] = seed_sphere(p_loc)
    sd["cylinder"] = seed_cylinder(p_loc, normals)
    cones: list[tuple[str, dict]] = []
    gauss, cond = seed_cone_gauss(p_loc, normals)
    sd["gauss_cond"] = cond
    if gauss is not None:
        cones.append(("cone_gauss", gauss))
    if sd["cylinder"] is not None:
        for i, g in enumerate(seeds_cone_from_cylinder(sd["cylinder"], p_loc)):
            cones.append((f"cone_from_cylinder_{i}", g))
    sd["cones"] = cones
    sd["torus"] = torus_seeds(p_loc, sd["cylinder"], sd["sphere"])
    sd["gauss_sin_beta"] = math.sin(gauss["beta"]) if gauss is not None else float("nan")
    return sd


def fit_surface(
    kind: str,
    method: str,
    points: np.ndarray,
    normals: np.ndarray,
    *,
    tol: float = 1e-10,
    raw: bool = False,
    seeds: dict | None = None,
    prep: Prep | None = None,
) -> Fit:
    """Fit one analytic type with method 'faithful' or 'odf'; exact residuals in original units."""
    pr = prep or prepare(points, raw)
    p_loc = pr.fwd(points)
    sd = seeds if seeds is not None else make_seeds(p_loc, normals)
    nfev, cond, seed_name, nst = 0, float("nan"), "", 0
    if kind == "plane":
        g = sd["plane"]
        seed_name = "svd"
    elif method == "faithful":
        if kind == "sphere":
            starts = []
            if sd["sphere"] is not None:
                st = geom_to_faithful("sphere", sd["sphere"])
                starts = [("sphere_pratt", st[0], st[1])]
        elif kind == "cylinder":
            starts = []
            if sd["cylinder"] is not None:
                st = geom_to_faithful("cylinder", sd["cylinder"])
                starts = [("cylinder_normals", st[0], st[1])]
        elif kind == "cone":
            starts = []
            for nm, g0 in sd["cones"]:
                st = geom_to_faithful("cone", g0)
                if st is not None:
                    starts.append((nm, st[0], st[1]))
        else:
            starts = list(sd["torus"])
        g, nfev, cond, seed_name, nst = fit_faithful(kind, p_loc, starts, tol)
    else:
        if kind == "sphere":
            sg = [("sphere_pratt", sd["sphere"])] if sd["sphere"] is not None else []
        elif kind == "cylinder":
            sg = [("cylinder_normals", sd["cylinder"])] if sd["cylinder"] is not None else []
        elif kind == "cone":
            sg = list(sd["cones"])
        else:
            sg = []
            for nm, s0, rf in sd["torus"]:
                gg = faithful_to_geom("torus", s0, rf)
                if gg is not None:
                    sg.append((nm, gg))
        g, nfev, cond, seed_name, nst = fit_odf(kind, p_loc, sg, tol)
    if g is None:
        return Fit(kind, method, None, None, nfev, nst, False, cond, seed_name, PARAM_COUNT[kind])
    go = geom_to_orig(kind, g, pr)
    with np.errstate(all="ignore"):
        resid = dist(kind, go, points)
    ok = bool(np.all(np.isfinite(resid)))
    return Fit(kind, method, go, resid, nfev, nst, ok, cond, seed_name, PARAM_COUNT[kind])


# ------------------------------------------------------------------ type selection -----------
def g_aic(sse: float, n: int, m: int, eps: float, d: int = 2) -> float:
    """Kanatani geometric AIC for n points on a d-dimensional model manifold: J + 2(dn+m)eps^2."""
    return sse + 2.0 * (d * n + m) * eps**2


def g_mdl(sse: float, n: int, m: int, eps: float, scale: float, d: int = 2) -> float:
    """Geometric MDL (Matsunaga-Kanatani): J - (dn+m) eps^2 log((eps/L)^2), L = patch size."""
    return sse - (d * n + m) * eps**2 * math.log((eps / scale) ** 2)


def select_simplest(fits: dict, tau: float) -> str | None:
    """Simplest type (fewest parameters) whose maximum exact vertex distance is within tau."""
    ok = [k for k, f in fits.items() if f.resid is not None and f.max_abs <= tau]
    if ok:
        return min(ok, key=lambda k: (PARAM_COUNT[k], fits[k].sse))
    valid = [k for k, f in fits.items() if f.resid is not None]
    return min(valid, key=lambda k: fits[k].sse) if valid else None


def select_ic(fits: dict, eps: float, scale: float, kind: str = "aic") -> str | None:
    best, best_v = None, np.inf
    for k, f in fits.items():
        if f.resid is None:
            continue
        n = len(f.resid)
        v = (
            g_aic(f.sse, n, PARAM_COUNT[k], eps)
            if kind == "aic"
            else g_mdl(f.sse, n, PARAM_COUNT[k], eps, scale)
        )
        if v < best_v:
            best, best_v = k, v
    return best
