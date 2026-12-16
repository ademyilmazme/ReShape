"""Placement of the seam (u = 0) of a periodic analytic face (``build.analytic_solid``).

The surfaces are the same for any reference direction; the seam decides where the face's
boundary crosses u = 0. A region that does not wrap around its axis gets the seam outside it
(``open_seam``): its one wire then never crosses the seam. A region that wraps gets it in the
largest angular gap between its corners (``seam_direction``): ShapeFix splits a boundary edge
where it crosses the seam, and next to a corner that piece would be shorter than the sewing
tolerance.
"""

from __future__ import annotations

import numpy as np


def surface_axis(kind: str, g: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Origin and axis of a periodic primitive (its seam turns about the axis)."""
    if kind == "cylinder":
        return np.asarray(g["p0"], float), np.asarray(g["a"], float)
    if kind == "sphere":
        return np.asarray(g["c"], float), np.array([0.0, 0.0, 1.0])
    if kind == "torus":
        return np.asarray(g["c"], float), np.asarray(g["a"], float)
    if kind == "cone":
        return np.asarray(g["apex"], float), np.asarray(g["a"], float)
    return None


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


__all__ = ["open_seam", "seam_direction", "surface_axis"]
