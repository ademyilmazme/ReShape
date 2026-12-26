"""Edges along the mesh's own lines: the last way to make one in a large network (report 42).

A smooth curve needs room to turn. The border of a region that is a few facets, or that runs in
teeth of 0.06 mm through a strip of long thin triangles, gives it none: the curve through its
vertices swings over the next one or makes a loop at the tip of a tooth, and there is no face. The
lines between the vertices cross nothing, for the border of a mesh region does not cross itself. On
a turbine blade 24 regions could not be made with smooth curves, and with lines all but three.

Such an edge is one curve of degree 1. The kernel's own trimming curve for it is smooth, and has
the same loops; it gets one of degree 1 through the feet of the same vertices. A line in space is
none in the parameters of a surface, so it has more feet between two vertices that are far apart:
without them it was 0.37 mm beside an edge that crosses a cone in 1.33 mm. On a cone the feet are
those on the half its region is on (``fitsurface.make_surface``: the one with positive radii). The
other half may be nearer beside the apex of a flat one; an edge that passed the apex of one of 85
degrees at 0.37 mm jumped there and back."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from OCC.Core.Geom import Geom_ConicalSurface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt

from ..geometry.bcurve import Curve
from .borders import needed
from .crossing import whose
from .realize import curve_to_geom

LINE_MM = 1e-4  # vertices no farther than this from the line of the others are left out, and the
#                trimming line is as close to the feet of the edge
HALVINGS = 14  # of the way between two vertices, until it is
MOST = 40  # a region with more borders than this has lines only where it crosses itself
ROUND = {"cylinder": (0,), "cone": (0,), "sphere": (0,), "torus": (0, 1)}  # parameters by angle


def _spline(fs) -> tuple[Callable, Callable, tuple[int, ...], float]:
    """Of a freeform surface: its points at parameters, the parameters of the feet of points, which
    parameters go round, and their period."""

    def on(uv: np.ndarray) -> np.ndarray:
        return fs.evaluate(np.mod(uv[:, 0], 1.0) if fs.closed else uv[:, 0], uv[:, 1])

    return on, lambda X: fs.closest(X)[0].copy(), (0,) if fs.closed else (), 1.0


def _analytic(surface, kind: str) -> tuple[Callable, Callable, tuple[int, ...], float]:
    """The same of one of the kernel's."""

    def on(uv: np.ndarray) -> np.ndarray:
        return np.array([surface.Value(*p).Coord() for p in uv.tolist()])

    apex = -np.inf  # the least parameter v
    if kind == "cone":
        cone = Geom_ConicalSurface.DownCast(surface)
        apex = -cone.RefRadius() / np.sin(cone.SemiAngle()) - 1e-9

    def foot(p: list[float]) -> tuple[float, float]:
        near = GeomAPI_ProjectPointOnSurf(gp_Pnt(*p), surface)
        found = [(near.Distance(i + 1), *near.Parameters(i + 1)) for i in range(near.NbPoints())]
        found = [x for x in found if x[2] >= apex]
        if not found:
            raise ValueError("a point without a foot")
        return min(found)[1:]

    def feet(X: np.ndarray) -> np.ndarray:
        return np.array([foot(p) for p in X.tolist()])

    return on, feet, ROUND.get(kind, ()), 2.0 * np.pi


def polyline(P: np.ndarray, s: np.ndarray) -> Curve:
    """The curve of degree 1 that is at ``P[i]`` (three coordinates) at the parameter ``s[i]``."""
    return Curve(P, np.ones(len(P)), np.r_[s[0], s, s[-1]], 1)


def line_curve(X: np.ndarray):
    """The curve along the points ``X``, by its length."""
    X = X[needed(X, LINE_MM)]
    step = np.linalg.norm(np.diff(X, axis=0), axis=1)
    X, step = X[np.r_[True, step > 0.0]], step[step > 0.0]
    if not len(step):
        raise ValueError("edge without length")
    return curve_to_geom(polyline(X, np.r_[0.0, np.cumsum(step)]))


def line_trim(kind: str, g: dict, surface, curve) -> Curve | None:
    """The trimming curve on ``surface``, made from the fit ``(kind, g)``, of an edge on ``curve``
    (``line_curve``); ``None`` on a plane, which needs none."""
    if kind == "plane":
        return None
    on, feet, turns, period = (_spline(g["surface"]) if kind == "bspline"
                               else _analytic(surface, kind))  # fmt: skip

    def points(t: np.ndarray) -> np.ndarray:
        return np.array([curve.Value(float(x)).Coord() for x in t])

    s = np.array([curve.Knot(i + 1) for i in range(curve.NbKnots())])
    uv = feet(points(s))
    for k in turns:
        uv[:, k] = np.unwrap(uv[:, k], period=period)
    left = np.arange(len(s) - 1)  # the points before the ways that are to be looked at
    for _ in range(HALVINGS):
        t, way = 0.5 * (s[left] + s[left + 1]), 0.5 * (uv[left] + uv[left + 1])
        foot = feet(points(t))
        for k in turns:
            foot[:, k] += period * np.round((way[:, k] - foot[:, k]) / period)
        off = np.linalg.norm(on(foot) - on(way), axis=1) > LINE_MM
        if not off.any():
            break
        at = left[off] + 1
        s, uv = np.insert(s, at, t[off]), np.insert(uv, at, foot[off], axis=0)
        left = np.repeat(at + np.arange(len(at)), 2) - np.tile([1, 0], len(at))
    if kind == "bspline" and turns:
        uv[:, 0] -= np.floor(0.5 * (uv[:, 0].min() + uv[:, 0].max()))
    return polyline(np.c_[uv, np.zeros(len(uv))], s)


def lined_keys(loop_keys: list, edges: dict, across: list) -> list:
    """Which edges of a region (``loop_keys``: its vertex chains; ``edges`` by chain) are to be
    lines when it cannot be made with smooth curves: those of ``across``, where its border crosses
    itself, else all, but none of a region with more than ``MOST``."""
    own = [k for k in loop_keys if k in edges]
    told = {k for e in across for k in whose(e, own, edges)}
    return [k for k in own if k in told] or (loop_keys if len(loop_keys) <= MOST else [])


__all__ = ["line_curve", "line_trim", "lined_keys", "polyline"]
