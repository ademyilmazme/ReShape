"""NACA 4-digit aerofoil: closed-form section and B-spline section curves."""

from __future__ import annotations

import numpy as np
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_HArray1OfPnt


def thickness(x: np.ndarray, t: float) -> np.ndarray:
    """Half thickness of the NACA 4-digit section with closed trailing edge (chord 1)."""
    x = np.asarray(x, dtype=np.float64)
    return (
        5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )


def camber(x: np.ndarray, m: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Camber line y_c(x) and slope dy_c/dx for max camber ``m`` at position ``p``."""
    x = np.asarray(x, dtype=np.float64)
    if m == 0.0 or p == 0.0:
        return np.zeros_like(x), np.zeros_like(x)
    front = x < p
    yc = np.where(
        front, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2)
    )
    dyc = np.where(front, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    return yc, dyc


def section_points(m: float, p: float, t: float, n: int = 41) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower surface points, each (n, 2), from leading to trailing edge.

    ``n`` points with cosine spacing in x. Closed form of the standard NACA
    definition (upper/lower points displaced normal to the camber line).
    """
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = thickness(x, t)
    yc, dyc = camber(x, m, p)
    th = np.arctan(dyc)
    upper = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])
    lower = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])
    upper[0] = lower[0] = (0.0, 0.0)
    upper[-1] = lower[-1] = (1.0, 0.0)
    return upper, lower


def transform_section(
    pts: np.ndarray, chord: float, twist_rad: float, z: float, pivot: float = 0.25
) -> np.ndarray:
    """Scale by ``chord``, rotate by ``twist_rad`` about the pivot chord fraction, lift to ``z``."""
    xy = (pts - np.array([pivot, 0.0])) * chord
    c, s = np.cos(twist_rad), np.sin(twist_rad)
    rot = xy @ np.array([[c, s], [-s, c]])
    return np.column_stack([rot, np.full(len(rot), z)])


def interpolate_curve(points3d: np.ndarray) -> Geom_BSplineCurve:
    arr = TColgp_HArray1OfPnt(1, len(points3d))
    for i, p in enumerate(points3d, start=1):
        arr.SetValue(i, gp_Pnt(*map(float, p)))
    interp = GeomAPI_Interpolate(arr, False, 1e-9)
    interp.Perform()
    return interp.Curve()
