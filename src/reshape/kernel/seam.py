"""Placement of the seam (u = 0) of a periodic analytic face (``build.analytic_solid``).

The surfaces are the same for any reference direction; the seam decides where the face's
boundary crosses u = 0. A region that does not wrap around its axis gets the seam outside it
(``open_seam``): its one wire then never crosses the seam. A region that wraps gets it in the
largest angular gap between its corners (``seam_direction``): ShapeFix splits a boundary edge
where it crosses the seam, and next to a corner that piece would be shorter than the sewing
tolerance.
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.Geom import Geom_Plane
from OCC.Core.gp import gp_Dir, gp_Pnt

POLE_CLEAR_DEG = 20.0  # z is kept while its poles are this far from the region
POLE_NEAR_DEG = 5.0  # below this no axis clears the region: the pole goes to its middle
POLE_DIRECTIONS = 256  # directions tried over the half sphere (a Fibonacci spiral)


def sphere_axis(center: np.ndarray, pts) -> np.ndarray:
    """Polar axis of a sphere face, its poles away from the region. At a pole u is undefined,
    and a wire through or next to one makes a face of the wrong area (ABC 302: a 2.54 mm ball
    whose region crossed the pole of the fixed z axis; Fusion 117695: a ball cut on two
    opposite sides, a zone, whose axis is the one through the two cuts).

    z when its poles are ``POLE_CLEAR_DEG`` from every point of the region; else, of the
    region's principal axes, its mean direction and a spiral over the half sphere, the axis
    whose nearest pole is farthest from the region. A region that no axis clears by
    ``POLE_NEAR_DEG`` (a hemisphere: every axis has a pole in it or on its rim) gets a pole in
    its middle, as far from its rim as can be; a whole sphere keeps z."""
    z = np.array([0.0, 0.0, 1.0])
    q = np.asarray(pts, float).reshape(-1, 3) - np.asarray(center, float)
    nq = np.linalg.norm(q, axis=1)
    keep = nq > 1e-12
    q = q[keep] / nq[keep, None]
    if not len(q) or np.abs(q @ z).max() <= math.cos(math.radians(POLE_CLEAR_DEG)):
        return z
    mean = q.mean(axis=0)
    size = float(np.linalg.norm(mean))
    k = np.arange(POLE_DIRECTIONS) + 0.5
    h = k / POLE_DIRECTIONS
    t = np.pi * (1.0 + math.sqrt(5.0)) * k
    r = np.sqrt(1.0 - h * h)
    cand = np.concatenate([
        z[None],
        np.linalg.eigh(q.T @ q)[1].T,
        mean[None] / size if size > 1e-9 else z[None],
        np.column_stack([r * np.cos(t), r * np.sin(t), h]),
    ])  # fmt: skip
    near = np.abs(q @ cand.T).max(axis=0)  # cosine of each axis's nearest pole's angle
    b = int(np.argmin(near))
    if near[b] <= math.cos(math.radians(POLE_NEAR_DEG)):
        # a principal axis nearly as clear as the best is the region's own (a zone's rims are
        # then circles of constant latitude)
        own = near[1:4]
        a = 1 + int(np.argmin(own))
        return cand[a] if own.min() <= 0.5 * (near[b] + 1.0) else cand[b]
    if size < 0.05:
        return z
    mean /= size
    return z if abs(float(mean @ z)) > math.cos(math.radians(1.0)) else mean


def surface_axis(kind: str, g: dict, P=None) -> tuple[np.ndarray, np.ndarray] | None:
    """Origin and axis of a periodic primitive (its seam turns about the axis); a sphere's
    polar axis is ``g["axis"]`` when given (its rims', ``buildface.rim_axis``), else it depends
    on its region's points ``P`` (``sphere_axis``; z without them)."""
    if kind == "cylinder":
        return np.asarray(g["p0"], float), np.asarray(g["a"], float)
    if kind == "sphere":
        c = np.asarray(g["c"], float)
        if g.get("axis") is not None:
            return c, np.asarray(g["axis"], float)
        return c, (sphere_axis(c, P) if P is not None else np.array([0.0, 0.0, 1.0]))
    if kind == "torus":
        return np.asarray(g["c"], float), np.asarray(g["a"], float)
    if kind == "cone":
        return np.asarray(g["apex"], float), np.asarray(g["a"], float)
    return None


def turns(kind: str, g: dict, P: np.ndarray) -> np.ndarray:
    """Where the points ``P`` are round the axis of a surface (``surface_axis``), in turns, 0 to 1
    (NaN on the axis)."""
    return (_angles(*surface_axis(kind, g), P) / (2.0 * np.pi)) % 1.0


def half_plane(kind: str, g: dict, at: float) -> Geom_Plane:
    """The plane through the axis of a surface and the place ``at`` round it (``turns``)."""
    origin, axis = surface_axis(kind, g)
    e1, e2 = _frame(axis)
    t = 2.0 * np.pi * at
    return Geom_Plane(gp_Pnt(*origin.tolist()),
                      gp_Dir(*(np.cos(t) * e2 - np.sin(t) * e1).tolist()))  # fmt: skip


def _frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = axis / np.linalg.norm(axis)
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, h)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def _angles(origin: np.ndarray, axis: np.ndarray, pts) -> np.ndarray:
    """Angles of ``pts`` about the axis (NaN on the axis)."""
    e1, e2 = _frame(axis)
    q = np.asarray(pts, float) - origin
    x, y = q @ e1, q @ e2
    t = np.arctan2(y, x)
    t[np.hypot(x, y) <= 1e-9] = np.nan
    return t


def seam_direction(origin: np.ndarray, axis: np.ndarray, pts) -> np.ndarray | None:
    """Reference direction (u = 0, the seam) of a periodic surface about ``axis``, in the
    middle of the largest angular gap between the points ``pts`` (a face's corners)."""
    t = _angles(origin, axis, pts)
    t = np.sort(t[~np.isnan(t)])
    if not len(t):
        return None
    gaps = np.diff(np.r_[t, t[0] + 2.0 * np.pi])
    k = int(np.argmax(gaps))
    mid = t[k] + 0.5 * gaps[k]
    e1, e2 = _frame(axis)
    return np.cos(mid) * e1 + np.sin(mid) * e2


def open_seam(origin: np.ndarray, axis: np.ndarray, V: np.ndarray, tris: np.ndarray):
    """Seam direction outside a region that does not wrap around the axis: the middle of the
    largest angular gap of its vertices when no triangle of the region spans it (a C-shaped
    band; a seam through the face would make its one wire cross the seam, which BRepCheck
    rejects and ShapeFix 'repairs' by taking the complement); ``None`` when the region
    wraps."""
    th = _angles(origin, axis, V[tris].reshape(-1, 3)).reshape(-1, 3)
    t = np.sort(th[~np.isnan(th)])
    if len(t) < 3:
        return None
    gaps = np.diff(np.r_[t, t[0] + 2.0 * np.pi])
    k = int(np.argmax(gaps))
    mid = t[k] + 0.5 * gaps[k]
    d = np.angle(np.exp(1j * (th - mid)))  # in (-pi, pi]
    lo, hi = np.nanmin(d, axis=1), np.nanmax(d, axis=1)
    if bool(((lo < 0) & (hi > 0) & (hi - lo < np.pi)).any() or np.isnan(th).any()):
        return None  # a triangle spans the gap, or touches the axis: the region wraps
    e1, e2 = _frame(axis)
    return np.cos(mid) * e1 + np.sin(mid) * e2


__all__ = ["half_plane", "open_seam", "seam_direction", "surface_axis", "turns"]
