"""Closed-form distance, projection and (u, v) inversion for the five analytic surfaces.

Frames follow the OpenCascade convention used by ``morphing.analytic`` (``O``, ``z``, ``x``,
``y = z x x``, ``R``, ``r``, ``alpha``). The (u, v) conventions are those of the ``Geom_*``
surfaces, so a point projected with :func:`primitive_uv` can be evaluated again by the kernel.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.Geom import (
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

PERIODIC_U = {"plane": False, "cylinder": True, "cone": True, "sphere": True, "torus": True}
PERIODIC_V = {"plane": False, "cylinder": False, "cone": False, "sphere": False, "torus": True}


def _y(prm: dict) -> np.ndarray:
    return np.cross(prm["z"], prm["x"])


def normalize_cone(prm: dict) -> dict:
    """Same cone with a non-negative reference radius (``Geom_ConicalSurface`` needs R >= 0)."""
    if prm["R"] >= 0:
        return prm
    h = (abs(prm["R"]) - prm["R"]) / np.tan(prm["alpha"])  # height with radius |R|
    out = dict(prm)
    out["O"] = prm["O"] + h * prm["z"]
    out["R"] = abs(prm["R"])
    return out


def to_geom(kind: str, prm: dict):
    """``Geom_*`` surface of a primitive frame."""
    if kind == "cone":
        prm = normalize_cone(prm)
    ax = gp_Ax3(gp_Pnt(*prm["O"].tolist()), gp_Dir(*prm["z"].tolist()), gp_Dir(*prm["x"].tolist()))
    if kind == "plane":
        return Geom_Plane(ax)
    if kind == "cylinder":
        return Geom_CylindricalSurface(ax, float(prm["R"]))
    if kind == "cone":
        return Geom_ConicalSurface(ax, float(prm["alpha"]), float(prm["R"]))
    if kind == "sphere":
        return Geom_SphericalSurface(ax, float(prm["R"]))
    return Geom_ToroidalSurface(ax, float(prm["R"]), float(prm["r"]))


def _local(prm: dict, Y: np.ndarray):
    d = Y - prm["O"]
    return d, d @ prm["x"], d @ _y(prm), d @ prm["z"]


def primitive_distance(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """Signed distance of points to the primitive (analytic formulas, one sign convention)."""
    d, dx, dy, dz = _local(prm, Y)
    if kind == "plane":
        return dz
    rho = np.hypot(dx, dy)
    if kind == "cylinder":
        return rho - prm["R"]
    if kind == "sphere":
        return np.linalg.norm(d, axis=1) - prm["R"]
    if kind == "cone":
        a = prm["alpha"]
        return (rho - prm["R"]) * np.cos(a) - dz * np.sin(a)
    return np.hypot(rho - prm["R"], dz) - prm["r"]


def primitive_project(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """Closest points on the primitive."""
    d, dx, dy, dz = _local(prm, Y)
    org, x, y, z = prm["O"], prm["x"], _y(prm), prm["z"]
    rho = np.hypot(dx, dy)
    safe = np.where(rho > 1e-12, rho, 1.0)
    ex = np.where(rho > 1e-12, dx / safe, 1.0)
    ey = np.where(rho > 1e-12, dy / safe, 0.0)
    radial = ex[:, None] * x + ey[:, None] * y
    if kind == "plane":
        return Y - dz[:, None] * z
    if kind == "cylinder":
        return org + dz[:, None] * z + prm["R"] * radial
    if kind == "sphere":
        n = np.linalg.norm(d, axis=1, keepdims=True)
        n = np.where(n > 1e-12, n, 1.0)
        return org + prm["R"] * d / n
    if kind == "cone":
        a = prm["alpha"]
        s = (rho - prm["R"]) * np.sin(a) + dz * np.cos(a)
        return org + (prm["R"] + s * np.sin(a))[:, None] * radial + (s * np.cos(a))[:, None] * z
    c = org + prm["R"] * radial  # torus: point on the core circle
    w = Y - c
    n = np.linalg.norm(w, axis=1, keepdims=True)
    n = np.where(n > 1e-12, n, 1.0)
    return c + prm["r"] * w / n


def primitive_uv(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """(u, v) of the closest point (kernel parameterisation); u is NaN on the axis/poles."""
    d, dx, dy, dz = _local(prm, Y)
    rho = np.hypot(dx, dy)
    if kind == "plane":
        return np.c_[dx, dy]
    u = np.arctan2(dy, dx)
    if kind == "cylinder":
        v = dz
    elif kind == "cone":
        a = prm["alpha"]
        v = (rho - prm["R"]) * np.sin(a) + dz * np.cos(a)
    elif kind == "sphere":
        v = np.arcsin(np.clip(dz / np.maximum(np.linalg.norm(d, axis=1), 1e-300), -1, 1))
    else:
        v = np.arctan2(dz, rho - prm["R"])
    scale = max(abs(prm.get("R", 1.0)), abs(prm.get("r", 0.0)), 1.0)
    if kind == "cone":
        apex_rho = np.abs(rho)  # near the apex u is undefined
        u = np.where(apex_rho > 1e-9 * scale, u, np.nan)
    elif kind == "sphere":
        u = np.where(rho > 1e-9 * scale, u, np.nan)
    elif kind in ("cylinder", "torus"):
        u = np.where(rho > 1e-9 * scale, u, np.nan)
    return np.c_[u, v]


def _grad(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    h = 1e-6 * (1.0 + float(np.abs(Y).max()))
    g = np.zeros_like(Y)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        g[:, k] = (primitive_distance(kind, prm, Y + e) - primitive_distance(kind, prm, Y - e)) / (
            2 * h
        )
    return g


def snap_to_primitives(
    Y: np.ndarray, surfaces: list[tuple[str, dict]], iters: int = 60, tol: float = 1e-12
) -> np.ndarray:
    """Points moved (minimally, Gauss-Newton with a small damping) onto the intersection of the
    given primitives; alternating projection is the fallback if that diverges."""
    Y0 = np.array(Y, float)
    if not surfaces:
        return Y0
    if len(surfaces) == 1:
        return primitive_project(surfaces[0][0], surfaces[0][1], Y0)
    Y = Y0.copy()
    m = len(surfaces)
    for _ in range(iters):
        f = np.stack([primitive_distance(k, p, Y) for k, p in surfaces], axis=1)  # (n, m)
        if np.abs(f).max() < tol:
            break
        J = np.stack([_grad(k, p, Y) for k, p in surfaces], axis=1)  # (n, m, 3)
        A = J @ J.transpose(0, 2, 1) + 1e-10 * np.eye(m)
        lam = np.linalg.solve(A, -f[:, :, None])[:, :, 0]
        Y = Y + np.einsum("nm,nmk->nk", lam, J)
    ok = (
        np.abs(np.stack([primitive_distance(k, p, Y) for k, p in surfaces], axis=1)).max() < 1e-6
        and np.abs(Y - Y0).max() < 1.0
    )
    if ok:
        return Y
    Y = Y0.copy()
    for _ in range(200):
        Yp = Y
        for kind, prm in surfaces:
            Y = primitive_project(kind, prm, Y)
        if np.abs(Y - Yp).max() < tol:
            break
    return Y


def evaluate_primitive_uv(kind: str, prm: dict, uv: np.ndarray) -> np.ndarray:
    """Points of the primitive at (u, v) (numpy, kernel parameterisation)."""
    from morphing.analytic import eval_primitive

    return eval_primitive(kind, prm, uv[:, 0], uv[:, 1])
