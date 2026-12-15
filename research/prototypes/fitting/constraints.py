"""E6: constraint acceptance. Constrained fits and the acceptance rules.

Constraints: perpendicular planes (q=1), coaxial cylinders (q=4), equal radii (q=1).
Free fit = independent fits; constrained fit = joint least squares with the constraint imposed.
All residuals are exact signed distances of the vertices to the fitted surfaces.
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt
from rsbench.occ_utils import tessellate
from scipy.optimize import least_squares
from scipy.stats import chi2

from . import fit as F
from . import geom as G

Q_DOF = {"perp": 1, "coaxial": 4, "equal_radius": 1}


# ---------------------------------------------------------------------------- geometry --------
def plane_face_mesh(size: float, lin: float = 0.01, ang: float = 0.1):
    """Square plane face (x,z in [0,size], y=0) with a circular hole of radius size/4."""
    poly = BRepBuilderAPI_MakePolygon()
    for x, z in ((0, 0), (size, 0), (size, size), (0, size)):
        poly.Add(gp_Pnt(x, 0, z))
    poly.Close()
    pln = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0))
    mk = BRepBuilderAPI_MakeFace(pln, poly.Wire(), True)
    circ = gp_Circ(gp_Ax2(gp_Pnt(size / 2, 0, size / 2), gp_Dir(0, 1, 0)), size / 4)
    hole = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()
    mk.Add(hole.Reversed())
    mesh = tessellate(mk.Face(), lin, ang)
    return mesh.vertices, mesh.triangles


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def cylinder_mesh(radius: float, length: float = 20.0, sweep: float = 120.0, lin=0.01, ang=0.1):
    p = G.make_patch("cylinder", dict(R=radius, sweep=sweep, length=length), lin, ang)
    return p["vertices"], p["triangles"]


def build_pair(kind: str, size: float, planted: float, rng: np.random.Generator):
    """Two surface meshes (vertices, triangles), exact; random rigid motion applied."""
    rot = G.random_rotation(rng)
    shift = rng.uniform(-50, 50, 3)
    if kind == "perp":
        v1, t1 = plane_face_mesh(size)
        v2, t2 = plane_face_mesh(size)
        v2 = v2 @ rot_z(90.0 + planted).T
    elif kind == "coaxial":
        r1, r2 = size, 1.5 * size if size < 20 else 1.33 * size
        v1, t1 = cylinder_mesh(r1)
        v2, t2 = cylinder_mesh(r2)
        v2 = v2 + np.array([0, 0, 25.0])
        ang = rng.uniform(0, 2 * math.pi)
        v2 = v2 + planted * np.array([math.cos(ang), math.sin(ang), 0])
    elif kind == "equal_radius":
        v1, t1 = cylinder_mesh(size)
        v2, t2 = cylinder_mesh(size + planted)
        r2 = G.random_rotation(rng)
        v2 = v2 @ r2.T + np.array([40.0, 0, 0])
    else:
        raise ValueError(kind)
    return (v1 @ rot.T + shift, t1), (v2 @ rot.T + shift, t2)


# ---------------------------------------------------------------------------- free fits -------
def free_fit(kind: str, m1, m2, tol: float = 1e-10):
    if kind == "perp":
        f = []
        for v, _ in (m1, m2):
            s = F.seed_plane(v)
            f.append({"n": s["n"], "d": s["d"], "resid": G.dist("plane", s, v)})
        return f
    f = []
    for v, t in (m1, m2):
        fit = F.fit_surface("cylinder", "odf", v, G.vertex_normals(v, t), tol=tol)
        f.append({**fit.geom, "resid": fit.resid})
    return f


def _tangent_basis(n):
    e1 = G.unit(np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]))
    return e1, np.cross(n, e1)


# ----------------------------------------------------------------------- constrained fits -----
def constrained_perp(free, m1, m2, tol=1e-12):
    v1, v2 = m1[0], m2[0]
    n10, n20 = free[0]["n"], free[1]["n"]
    e1, e2 = _tangent_basis(n10)
    r0 = n20 - (n20 @ n10) * n10
    r0 = G.unit(r0)

    def build(x):
        n1 = G.unit(n10 + x[0] * e1 + x[1] * e2)
        f1 = r0 - (r0 @ n1) * n1
        f1 = G.unit(f1)
        f2 = np.cross(n1, f1)
        n2 = math.cos(x[2]) * f1 + math.sin(x[2]) * f2
        return n1, n2

    def fun(x):
        n1, n2 = build(x)
        return np.r_[v1 @ n1 - x[3], v2 @ n2 - x[4]]

    c1, c2 = v1.mean(axis=0), v2.mean(axis=0)
    x0 = np.array([0.0, 0.0, 0.0, n10 @ c1, n20 @ c2])
    res = least_squares(fun, x0, method="lm", xtol=tol, ftol=tol, gtol=tol, x_scale="jac")
    n1, n2 = build(res.x)
    return np.r_[v1 @ n1 - res.x[3], v2 @ n2 - res.x[4]], len(v1)


def _cyl_params(g, fr):
    p0 = fr @ g["p0"]
    return p0[0], p0[1]


def constrained_coaxial(free, m1, m2, tol=1e-12):
    v1, v2 = m1[0], m2[0]
    a0 = G.unit(free[0]["a"] + np.sign(free[0]["a"] @ free[1]["a"]) * free[1]["a"])
    fr = F._axis_frame(a0)
    cen = np.vstack([v1, v2]).mean(axis=0)
    ps = []
    for g in free:
        q = g["p0"] - cen
        ps.append(g["p0"] - (q @ g["a"]) * g["a"])
    p_mid = 0.5 * (ps[0] + ps[1])
    pm = fr @ p_mid
    d1, d2 = v1 @ fr.T, v2 @ fr.T

    def fun(x):
        a = G.unit(np.array([x[2], x[3], 1.0]))
        out = []
        for d, r in ((d1, x[4]), (d2, x[5])):
            q = d - np.array([x[0], x[1], 0.0])
            h = q @ a
            out.append(np.linalg.norm(q - h[:, None] * a, axis=1) - r)
        return np.concatenate(out)

    x0 = np.array([pm[0], pm[1], 0.0, 0.0, free[0]["R"], free[1]["R"]])
    res = least_squares(fun, x0, method="lm", xtol=tol, ftol=tol, gtol=tol, x_scale="jac")
    return fun(res.x), len(v1) + len(v2)


def constrained_equal_radius(free, m1, m2, tol=1e-12):
    v1, v2 = m1[0], m2[0]
    fr = [F._axis_frame(g["a"]) for g in free]
    d = [v1 @ fr[0].T, v2 @ fr[1].T]
    p = [fr[i] @ free[i]["p0"] for i in range(2)]
    # axis point reduced to the plane z=0 of its frame (the component along the axis is free)

    def fun(x):
        out = []
        for i in range(2):
            a = G.unit(np.array([x[4 * i + 2], x[4 * i + 3], 1.0]))
            q = d[i] - np.array([x[4 * i], x[4 * i + 1], 0.0])
            h = q @ a
            out.append(np.linalg.norm(q - h[:, None] * a, axis=1) - x[8])
        return np.concatenate(out)

    x0 = np.array(
        [p[0][0], p[0][1], 0, 0, p[1][0], p[1][1], 0, 0, 0.5 * (free[0]["R"] + free[1]["R"])]
    )
    res = least_squares(fun, x0, method="lm", xtol=tol, ftol=tol, gtol=tol, x_scale="jac")
    return fun(res.x), len(v1) + len(v2)


# ---------------------------------------------------------------------- measures + tests ------
def deviation_measure(kind: str, free) -> float:
    """Raw deviation from the regularity (the quantity a fixed-threshold rule looks at)."""
    if kind == "perp":
        c = abs(float(free[0]["n"] @ free[1]["n"]))
        return abs(90.0 - math.degrees(math.acos(min(1.0, c))))
    if kind == "equal_radius":
        return abs(free[0]["R"] - free[1]["R"])
    raise ValueError(kind)


def coaxial_measures(free, v2):
    g1, g2 = free
    ang = G.axis_angle_deg(g1["a"], g2["a"])
    c2 = v2.mean(axis=0)
    # distance between axis 1 and axis 2 evaluated at the second patch's centre height
    q = c2 - g2["p0"]
    p2 = g2["p0"] + (q @ g2["a"]) * g2["a"]
    dist_mm = G.line_point_distance(g1["p0"], g1["a"], p2)
    return ang, dist_mm


def evaluate_constraint(kind: str, m1, m2, floor_sigma: float = 1e-6):
    free = free_fit(kind, m1, m2)
    r_free = np.concatenate([f["resid"] for f in free])
    if kind == "perp":
        r_c, n = constrained_perp(free, m1, m2)
        dev = {"angle_dev_deg": deviation_measure(kind, free)}
    elif kind == "coaxial":
        r_c, n = constrained_coaxial(free, m1, m2)
        ang, dm = coaxial_measures(free, m2[0])
        dev = {"axis_angle_deg": ang, "axis_offset_mm": dm}
    else:
        r_c, n = constrained_equal_radius(free, m1, m2)
        dev = {"radius_diff_mm": deviation_measure(kind, free)}
    j_f = float(np.sum(r_free**2))
    j_c = float(np.sum(r_c**2))
    q = Q_DOF[kind]
    n_par_free = {"perp": 6, "coaxial": 10, "equal_radius": 10}[kind]
    sigma_hat = math.sqrt(j_f / max(1, n - n_par_free))
    return {
        "J_free": j_f,
        "J_con": j_c,
        "dJ": max(0.0, j_c - j_f),
        "n": n,
        "q": q,
        "sigma_hat": max(sigma_hat, floor_sigma),
        "max_shift": float(np.max(np.abs(r_c - r_free))),
        "rms_shift": float(np.sqrt(np.mean((r_c - r_free) ** 2))),
        **dev,
    }


def fixed_accept(kind: str, ev: dict, t: float) -> bool:
    if kind == "perp":
        return ev["angle_dev_deg"] <= t
    if kind == "equal_radius":
        return ev["radius_diff_mm"] <= t
    return ev["axis_angle_deg"] <= t and ev["axis_offset_mm"] <= t


def stat_accept(
    ev: dict, tau: float, mode: str = "S3", alpha: float = 0.05, kappa: float = 3.0
) -> bool:
    """Statistical acceptance. dJ = J_constrained - J_free, q constraint DOF.

    S1: dJ / sigma_hat^2 <= chi2_q(1-alpha)                      (significance only)
    S2: max per-vertex shift <= tau                              (harm bound only)
    S3: dJ / (sigma_hat^2 + (tau/kappa)^2) <= chi2_q(1-alpha) and max shift <= tau
    """
    crit = float(chi2.ppf(1.0 - alpha, ev["q"]))
    if mode == "S1":
        return ev["dJ"] / ev["sigma_hat"] ** 2 <= crit
    if mode == "S2":
        return ev["max_shift"] <= tau
    return ev["dJ"] / (ev["sigma_hat"] ** 2 + (tau / kappa) ** 2) <= crit and ev["max_shift"] <= tau
