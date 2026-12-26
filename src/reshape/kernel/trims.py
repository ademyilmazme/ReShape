"""The trimming curve of a new edge on a freeform surface (report 39).

Left to itself the kernel projects the edge on the surface at some points, each from the one before.
On a plate 0.4 mm thick with rounded edges a foot changed to the other side: the trimming curve was
0.417 mm from its edge, which the kernel stated as the edge's tolerance, and the face enclosed a
hundredth of its area. Here every point has the nearest of all its feet, points are added until
the curve follows them to ``TRIM_MM``, and a curve round a closed surface goes round once.

All feet are searched at ``N_FIRST`` points. The others start between those of their neighbours,
and the search is only repeated where a foot is farther than theirs.

Where an edge is farther from the surface than this is bent, the nearest foot jumps as well: on a
coarse mesh whose long triangles left a wavy surface 0.05 to 0.17 mm off its edges, by 0.1 mm. The
kernel's own curve was then up to 7.3 mm from the edge, stated as 0.22 mm, and ran through a hole
of the face (ABC 2562). There the feet of the first points are joined, unless the way between two
leads farther from the edge than they are, or round the end of a plate: an edge through the part
has no curve on its surface. In a small fold, whose sides are closer to each other than the surface
is to the edge elsewhere, the way is looked at closely: on a freeform face of a turbine blade the
joined curve was 0.08 mm from its edge, and the kernel's own 0.27 mm. A smooth curve can swing out
at such a step, then the feet are joined by lines."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.gp import gp_Vec2d
from OCC.Core.TopLoc import TopLoc_Location

from ..geometry.bcurve import Curve
from ..surfnet.skeleton import interpolate
from .lines import polyline
from .realize import trim_to_geom

TRIM_MM = 1e-5  # the trimming curve follows the feet of the edge to this distance
N_FIRST = 257  # points that tell the way round a closed surface
FARTHER, FARTHER_MM = 1.5, 1e-3  # a foot this much farther than its neighbours' may not be nearest
JOINED = 0.1  # of the largest gap: how closely a curve follows the joined feet
DETOUR = 1.4  # times the distance of two feet: a longer way between them on the surface is a detour
CLOSELY = 33  # points of a detour


def trim_curve(fs, curve) -> Curve | None:
    """The trimming curve of an edge on the 3D curve ``curve`` in the parameters of the freeform
    surface ``fs``; ``None`` when none was found that follows it (the kernel makes one itself)."""
    a, b = float(curve.FirstParameter()), float(curve.LastParameter())

    def points(t: np.ndarray) -> np.ndarray:
        return np.array([curve.Value(float(x)).Coord() for x in t])

    def on(uv: np.ndarray) -> np.ndarray:
        return fs.evaluate(np.mod(uv[:, 0], 1.0) if fs.closed else uv[:, 0], uv[:, 1])

    first = np.linspace(a, b, N_FIRST)
    X = points(first)
    at, gap = fs.closest(X)
    way, across = at.T
    if fs.closed:
        way = np.unwrap(way, period=1.0)
        way -= np.floor(0.5 * (way.min() + way.max()))

    def feet(t: np.ndarray) -> np.ndarray:
        P, near = points(t), np.interp(t, first, way)
        start = np.c_[np.mod(near, 1.0) if fs.closed else near, np.interp(t, first, across)]
        uv, d = fs.newton(P, start)
        far = np.abs(d) > FARTHER * np.interp(t, first, np.abs(gap)) + FARTHER_MM
        if far.any():
            uv[far] = fs.closest(P[far])[0]
        if fs.closed:
            uv[:, 0] += np.round(near - uv[:, 0])
        return np.c_[uv, np.zeros(len(uv))]  # (a curve has three coordinates)

    def joined(t: np.ndarray) -> np.ndarray:
        return np.c_[np.interp(t, first, way), np.interp(t, first, across), np.zeros(len(t))]

    def apart(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.linalg.norm(on(p) - on(q), axis=1)

    length = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
    trim, off = interpolate(feet, a, b, length, TRIM_MM, apart, over_jumps=True)
    if off <= 10.0 * TRIM_MM:
        return trim
    gap_mm = float(np.abs(gap).max())
    t = np.linspace(a, b, 4 * (N_FIRST - 1) + 1)
    Y = on(joined(t))
    way_mm = np.linalg.norm(np.diff(Y, axis=0), axis=1).reshape(-1, 4).sum(axis=1)
    feet_mm = np.linalg.norm(np.diff(Y[::4], axis=0), axis=1)
    k = np.flatnonzero(way_mm > DETOUR * feet_mm + JOINED * gap_mm)
    if (feet_mm[k] > gap_mm).any():  # (inside a plate it is twice that from side to side)
        return None
    t = np.union1d(t, np.linspace(first[k], first[k + 1], CLOSELY))
    smooth = interpolate(joined, a, b, length, JOINED * gap_mm, apart)[0]
    for trim in (smooth, polyline(joined(first), first)):
        off = np.linalg.norm(on(trim.evaluate(t)) - points(t), axis=1)
        if off.max() <= FARTHER * gap_mm:
            return trim
    return None


def add_trim(edge, surface, trim: Curve | None, begin: float | None = None) -> None:
    """Give the new ``edge`` its trimming curve ``trim`` on ``surface``, the kernel's form of the
    freeform surface it was made on, which may ``begin`` at another parameter of that."""
    if trim is None:
        return
    curve = trim_to_geom(trim)
    if begin is not None:
        ends = curve.Value(curve.FirstParameter()).X(), curve.Value(curve.LastParameter()).X()
        curve.Translate(gp_Vec2d(-begin - np.floor(0.5 * sum(ends) - begin), 0.0))
    BRep_Builder().UpdateEdge(edge, curve, surface, TopLoc_Location(), BRep_Tool.Tolerance(edge))


__all__ = ["add_trim", "trim_curve"]
