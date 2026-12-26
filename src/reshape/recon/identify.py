"""Constrained analytic identifiability (report 36, priority 4).

A fit within ``fits.EXACT_FRACTION`` of the tolerance is taken as the part's own surface
(``selection.identified``). Two refinements of that rule:

- **blocked predictive validation** (``held_out_error``): the region's vertices are cut into
  ``BLOCKS`` slabs along their principal direction; the type is refitted without each slab
  (warm-started from the full fit) and judged on the slab it did not see. A surface that only
  interpolates its own samples (an over-flexible type on a small or curved patch) predicts
  its neighbourhood badly; the part's own surface predicts it to within the same small
  residual. Slabs, not random points: neighbouring vertices of a mesh are correlated, and a
  random hold-out is predicted by its neighbours whatever the type;
- **conditional identification through neighbours** (``rolling_ball``): a fillet between two
  identified faces is the constant-radius rolling-ball blend of them, a surface with ONE free
  parameter (its radius) once the neighbours and the convex or concave side are known. Two
  planes give a cylinder on the line of points ``r`` from both; a plane and a cylinder whose
  axis is normal to it give a torus coaxial with the cylinder, its tube centre ``r`` from the
  plane and its major radius the cylinder's ``+-r``. A narrow strip (two rows of a coarse
  tessellation) that no free cylinder or torus fits reliably is fitted, and identified, by its
  neighbours. Accepted only as any fit is: vertices within the tolerance and facets
  consistent (the caller's test).

The radius is the one parameter a coarse strip determines: least squares over a bounded
interval (``scipy.optimize.minimize_scalar``), deterministic.
"""

from __future__ import annotations

import math

import numpy as np

from . import fits as F

BLOCKS = 4
MIN_PER_DOF = 4  # vertices per parameter in each training set, else no prediction test
PARALLEL_SIN = math.sin(math.radians(5.0))  # two planes closer than this to parallel: no blend
COAXIAL_COS = math.cos(math.radians(1.0))  # a plane this close to normal to a cylinder axis
DOF = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}
QUADRIC_POINTS = 12  # vertices of a patch that are tested against all quadrics at once
QUADRIC_BANDS = 5.0  # bands of leeway of that first-order test


def on_quadric(P: np.ndarray, tau: float) -> bool:
    """May the points lie within about ``tau`` of one quadric (a plane, sphere, cylinder or cone
    is one)? Ten coefficients: the quadric of least algebraic residual, its distance from the
    points to first order. ``True`` for fewer than ``QUADRIC_POINTS`` points, which one always
    nearly holds. Microseconds, where fitting the four types to a freeform patch takes 70 ms."""
    if len(P) < QUADRIC_POINTS:
        return True
    c = P.mean(axis=0)
    size = float(np.abs(P - c).max())
    if size <= 0.0:
        return True
    x, y, z = ((P - c) / size).T
    D = np.column_stack([x * x, y * y, z * z, x * y, y * z, z * x, x, y, z, np.ones(len(P))])
    q = np.linalg.svd(D, full_matrices=False)[2][-1]
    g = np.column_stack([2 * q[0] * x + q[3] * y + q[5] * z + q[6],
                         2 * q[1] * y + q[3] * x + q[4] * z + q[7],
                         2 * q[2] * z + q[4] * y + q[5] * x + q[8]])  # fmt: skip
    slope = np.linalg.norm(g, axis=1)
    if slope.min() <= 1e-6 * max(float(slope.max()), 1e-300):
        return True  # a singular quadric (two planes, a cone's apex): no verdict
    return float((np.abs(D @ q) / slope).max()) * size <= QUADRIC_BANDS * tau


def flattened(ctx, faces: list, band: float) -> list:
    """``faces`` ``(triangles, kind, fit)`` with the curved ones made planes that a plane holds as
    well: within ``band`` every vertex that the curved surface holds so, and every other as nearly
    as that. A patch as flat as the mesh is exact is a cone of half angle 90 degrees as well, which
    follows the rounding of its vertices; with the apex in the patch it has no face (a turbine blade
    had seven). (Three points say nothing: a triangle left of a face stays on its surface.)"""
    out = []
    for tris, kind, fit in faces:
        if kind != "plane":
            P = ctx.V[np.unique(ctx.T[tris])]
            off = np.abs(F.residuals(kind, fit.params, P))
            held = off <= band
            plane = F.fit_plane(P[held]) if held.sum() > DOF["plane"] else None
            if plane is not None and plane.max_resid <= band:
                r = np.abs(F.residuals("plane", plane.params, P))
                if r.max() <= max(band, float(off.max())):  # (two lines are always on a plane)
                    kind = "plane"
                    fit = F.Fit(kind, plane.params, float(r.max()), float(np.sqrt((r * r).mean())))
        out.append((tris, kind, fit))
    return out


def held_out_error(kind: str, fit, P, FN, TC, VN) -> float | None:
    """Largest distance of a held-out slab's vertices from ``kind`` refitted without it
    (``None``: too few vertices, or a refit failed)."""
    P = np.asarray(P, float)
    if kind not in DOF or len(P) < BLOCKS * MIN_PER_DOF * DOF[kind]:
        return None
    c = P.mean(axis=0)
    _w, v = np.linalg.eigh((P - c).T @ (P - c))
    s = (P - c) @ v[:, -1]
    edges = np.quantile(s, np.linspace(0.0, 1.0, BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, BLOCKS - 1)
    # the triangles' blocks follow their centroids (the fitters take facet normals as well)
    st = (np.asarray(TC, float) - c) @ v[:, -1]
    tblk = np.clip(np.searchsorted(edges, st, side="right") - 1, 0, BLOCKS - 1)
    worst = 0.0
    for b in range(BLOCKS):
        train, ttrain = blk != b, tblk != b
        if not train.any() or not (~train).any():
            return None
        g = F.fit_type(kind, P[train], FN[ttrain], TC[ttrain], VN[train],
                       init=fit.params if kind != "plane" else None)  # fmt: skip
        if g is None:
            return None
        worst = max(worst, float(np.abs(F.residuals(kind, g.params, P[~train])).max()))
    return worst


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _best_radius(P, make, r_max: float):
    """The radius of the blend family ``make(r)`` closest to ``P`` (RMS), and its fit."""
    from scipy.optimize import minimize_scalar

    def rms(r):
        g = make(r)
        return float(np.sqrt(np.mean(F.residuals(g[0], g[1], P) ** 2)))

    res = minimize_scalar(rms, bounds=(1e-3, r_max), method="bounded",
                          options={"xatol": 1e-9 * max(r_max, 1.0)})  # fmt: skip
    kind, g = make(float(res.x))
    r = np.abs(F.residuals(kind, g, P))
    return F.Fit(kind, {**g, "blend": True}, float(r.max()), float(np.sqrt(np.mean(r * r))))


def _plane_plane(P, a: dict, b: dict, r_max: float):
    n1, n2 = np.asarray(a["n"], float), np.asarray(b["n"], float)
    ax = np.cross(n1, n2)
    if np.linalg.norm(ax) < PARALLEL_SIN:
        return []
    ax = _unit(ax)
    M = np.stack([n1, n2, ax])
    m = float(P.mean(axis=0) @ ax)
    out = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            def make(r, s1=s1, s2=s2):
                p0 = np.linalg.solve(M, np.array([a["d"] + s1 * r, b["d"] + s2 * r, m]))
                return "cylinder", {"p0": p0, "a": ax, "R": r}

            out.append(_best_radius(P, make, r_max))
    return out


def _plane_cylinder(P, pl: dict, cy: dict, r_max: float):
    n, axis = np.asarray(pl["n"], float), _unit(np.asarray(cy["a"], float))
    if abs(float(n @ axis)) < COAXIAL_COS:
        return []
    p0 = np.asarray(cy["p0"], float)
    t = (pl["d"] - float(n @ p0)) / float(n @ axis)
    o = p0 + t * axis  # where the axis meets the plane
    out = []
    for s1 in (-1.0, 1.0):  # the tube centre's side of the plane
        for s2 in (-1.0, 1.0):  # outside the cylinder (a boss's root) or inside (a hole's lip)
            def make(r, s1=s1, s2=s2):
                return "torus", {"c": o + s1 * r * n, "a": axis,
                                 "R": float(cy["R"]) + s2 * r, "r": r}  # fmt: skip

            out.append(_best_radius(P, make, min(r_max, float(cy["R"]) * 0.999)
                                    if s2 < 0 else r_max))  # fmt: skip
    return out


def rolling_ball(P, neighbours: list[tuple[str, dict]]):
    """Rolling-ball blends of each pair of identified neighbours ``[(kind, params)]`` fitted
    to ``P`` (their radius only), best first by largest vertex distance."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return []
    r_max = 2.0 * float(np.linalg.norm(P.max(axis=0) - P.min(axis=0))) + 1e-6
    out = []
    for i in range(len(neighbours)):
        for j in range(i + 1, len(neighbours)):
            (ka, ga), (kb, gb) = neighbours[i], neighbours[j]
            if ka == "plane" and kb == "plane":
                out += _plane_plane(P, ga, gb, r_max)
            elif {ka, kb} == {"plane", "cylinder"}:
                pl, cy = (ga, gb) if ka == "plane" else (gb, ga)
                out += _plane_cylinder(P, pl, cy, r_max)
    return sorted((f for f in out if math.isfinite(f.max_resid)), key=lambda f: f.max_resid)


__all__ = ["flattened", "held_out_error", "on_quadric", "rolling_ball"]
