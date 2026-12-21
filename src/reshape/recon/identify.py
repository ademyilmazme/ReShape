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


__all__ = ["held_out_error", "rolling_ball"]
