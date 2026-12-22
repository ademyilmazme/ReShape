"""The curve of an edge between two fitted surfaces (report 37).

The curve interpolates points that lie on both surfaces, the vertices of the mesh boundary moved
onto them. It is exact at these points only. Where the mesh is coarse for the radius of the edge
(the trailing edge of a vane, a bore of twelve segments) it leaves the surfaces in between: by up
to 0.031 mm on the NASA vanes, with 0.0016 mm as the edge's tolerance, because OpenCascade measures
that at a few points only. The two faces then cross beside their edge, outside its tolerance.

So the curve is measured between its points, and points are added, each moved onto both surfaces,
until it stays within ``EDGE_FIT_MM`` of them.

Not where the surfaces cross at a small angle ``a`` (a sharp trailing edge): an error ``e`` of a fit
moves their intersection by ``e / sin(a)``, away from the part, and only at the mesh vertices do the
points hold it. Followed exactly, the edges between an aerofoil's two sides (15 to 50 degrees) left
the true shape by 0.19 mm instead of 0.07 mm. The tolerance band of such an edge is as much wider
(``sharedband``). An analytic surface has no waves between the vertices: its limit is lower."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TColStd import TColStd_HArray1OfReal

from .tangency import project_point

EDGE_FIT_MM = 1e-4  # a fifth of the narrowest band beside an edge (``sharedband.TIGHT_MM``)
AT = (0.25, 0.5, 0.75)  # where the curve is measured between two points
ROUNDS = 8
MAX_POINTS = 4000
SHALLOW_DEG = 30.0  # surfaces that cross at less than this keep to the mesh vertices
SHALLOW_FREE_DEG = 60.0  # the same where one of them is a B-spline
PARALLEL_DEG = 1.0  # at a point found as the one where they are tangent
MIN_STEP_MM = 0.005  # points closer than this are not parted any further


def _interpolated(q: np.ndarray, periodic: bool):
    """Cubic spline through ``q`` by chord length, and the parameters of the points (of a
    periodic curve the end of the period as well); ``None`` when OpenCascade refuses."""
    loop = np.r_[q, q[:1]] if periodic else q
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    pts, par = TColgp_HArray1OfPnt(1, len(q)), TColStd_HArray1OfReal(1, len(t))
    for i, p in enumerate(q):
        pts.SetValue(i + 1, gp_Pnt(*map(float, p)))
    for i, x in enumerate(t):
        par.SetValue(i + 1, float(x))
    try:
        itp = GeomAPI_Interpolate(pts, par, periodic, 1e-9)
        itp.Perform()
        return (itp.Curve(), t) if itp.IsDone() else None
    except (RuntimeError, IndexError):  # Standard_OutOfRange is an IndexError
        return None


def _off(surfs, p: np.ndarray) -> float:
    """Distance of ``p`` from the surface that is farther from it."""
    return max(float(np.linalg.norm(project_point(s, p)[0] - p)) for s in surfs)


def _shallow(surfs, p: np.ndarray, limit_deg: float) -> bool:
    """Do the surfaces cross at ``p``, a point of both, at less than ``limit_deg``? Not where they
    are tangent: that edge is where they are parallel, which is as well determined as any."""
    n1, n2 = (project_point(s, p)[1] for s in surfs)
    c = abs(float(n1 @ n2))
    return np.cos(np.radians(limit_deg)) < c < np.cos(np.radians(PARALLEL_DEG))


def edge_curve(
    q: np.ndarray,
    periodic: bool,
    surfs,
    moved: Callable[[np.ndarray], np.ndarray] | None,
    *,
    free: bool = False,
):
    """The curve through ``q`` (points on ``surfs``, in order) that also follows the surfaces
    between them; ``moved(p)``: ``p`` moved onto both (``None``: only ``q`` is asked for). The best
    one found when the limit is not reached, ``None`` when not even ``q`` can be interpolated. An
    end that is not on the surfaces itself (a corner of four faces) allows twice that beside it.
    ``free``: one of the surfaces is a B-spline."""
    q = np.asarray(q, float)
    found = _interpolated(q, periodic)
    if found is None or moved is None:
        return found and found[0]
    best, at_points = (np.inf, found[0]), np.array([_off(surfs, p) for p in q])
    for _ in range(ROUNDS):
        c, t = found
        ends = np.r_[at_points, at_points[:1]] if periodic else at_points
        allowed = np.maximum(EDGE_FIT_MM, 2.0 * np.maximum(ends[:-1], ends[1:]))
        off = np.empty((len(t) - 1, len(AT)))
        X = np.empty((*off.shape, 3))
        for i in range(len(t) - 1):
            for k, a in enumerate(AT):
                X[i, k] = c.Value(float((1.0 - a) * t[i] + a * t[i + 1])).Coord()
                off[i, k] = _off(surfs, X[i, k])
        over = off.max(axis=1) / allowed
        if over.max() < best[0]:
            best = (float(over.max()), c)
        split = np.flatnonzero((over > 1.0) & (np.diff(t) > 2.0 * MIN_STEP_MM))
        if not len(split) or len(q) + len(split) > MAX_POINTS:
            break
        near = {}
        for i in split:
            p = moved(X[i, 1])
            if np.linalg.norm(p - X[i, 1]) >= 0.25 * (t[i + 1] - t[i]):
                continue
            if not _shallow(surfs, p, SHALLOW_FREE_DEG if free else SHALLOW_DEG):
                near[int(i) + 1] = p
        if not near:
            break
        where, new = list(near), np.array(list(near.values()))
        q = np.insert(q, where, new, axis=0)
        at_points = np.insert(at_points, where, [_off(surfs, p) for p in new])
        found = _interpolated(q, periodic)
        if found is None:
            break
    return best[1]


__all__ = ["EDGE_FIT_MM", "edge_curve"]
