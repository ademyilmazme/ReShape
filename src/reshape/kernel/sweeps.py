"""Bezier patches of surfaces that a curve sweeps, round an axis or along a line (S4, 1.1).

Each Bezier piece of the profile gives a patch: along a line its control points at both ends; for a
turn by ``2 h`` about an axis the rational quadratic with the weights ``1, cos h, 1``, whose middle
control point is linear in the homogeneous point that turns, as its ends are. So the patches are
exact, and their parameters are known: the profile's own one, and the angle of the arc
(``bezier.native``).

OpenCascade converts such surfaces too, but does not say what becomes of the angle. That was
measured before, which proves nothing, and a turned face had no boxes beside its edges
(``validation.edgebox``): the pairs of ABC 2238 where a cylinder runs smoothly into one stayed
undecided (report 39)."""

from __future__ import annotations

from itertools import product

import numpy as np
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_Conic,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
)
from OCC.Core.GeomConvert import geomconvert

from . import splines
from .curvehull import bezier_pieces, spline_part


def swept_patches(surface, bounds) -> tuple[np.ndarray, np.ndarray, tuple] | None:
    """The control points, rectangles and arcs (``bezier.FacePatches``) of a surface of revolution
    or extrusion over ``bounds``; ``None`` for another one, and for a profile that is no line,
    circle, ellipse, parabola or spline with positive weights."""
    kind = surface.DynamicType().Name()
    if kind == "Geom_SurfaceOfRevolution":
        s = Geom_SurfaceOfRevolution.DownCast(surface)
        profile = _profile(s.BasisCurve(), *bounds[2:])
        if profile is None:
            return None
        Q, tv, angle = profile
        tu = splines.arcs(*bounds[:2])
        axis = s.Axis()
        ctrl = _turned(Q, *(np.array(x.Coord()) for x in (axis.Location(), axis.Direction())), tu)
        arcs = tu, tv if angle else None
    elif kind == "Geom_SurfaceOfLinearExtrusion":
        s = Geom_SurfaceOfLinearExtrusion.DownCast(surface)
        profile = _profile(s.BasisCurve(), *bounds[:2])
        if profile is None:
            return None
        Q, tu, angle = profile
        tv = np.array(bounds[2:], float)
        way = tv[:, None] * np.array([*s.Direction().Coord(), 0.0])
        ctrl, arcs = Q[:, :, None] + Q[..., 3, None, None] * way, (tu if angle else None, None)
    else:
        return None
    u, v = np.stack([tu[:-1], tu[1:]], 1), np.stack([tv[:-1], tv[1:]], 1)
    return ctrl, np.array([(*a, *b) for a, b in product(u, v)]), arcs


def _profile(curve, f: float, last: float) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """The Bezier pieces of a curve between two parameters, homogeneous ``(n, degree + 1, 4)``,
    the parameters ``(n + 1,)`` at their ends, and whether that is an angle."""
    curve = splines.untrimmed(curve)
    kind = curve.DynamicType().Name()
    if kind == "Geom_Line":
        return _points(curve, [f, last])[None], np.array([f, last]), False
    if kind in ("Geom_Circle", "Geom_Ellipse"):
        t = splines.arcs(f, last)
        P, M = _points(curve, t), _points(curve, 0.5 * (t[:-1] + t[1:]))
        share = np.cos(0.5 * np.diff(t))[:, None]
        M[:, :3] += (share - 1.0) * np.array(Geom_Conic.DownCast(curve).Location().Coord())
        M[:, 3:] = share
        return np.stack([P[:-1], M, P[1:]], 1), t, True
    if kind == "Geom_Parabola":
        a, m, b = _points(curve, [f, 0.5 * (f + last), last])
        return np.stack([a, 2.0 * m - 0.5 * (a + b), b])[None], np.array([f, last]), False
    if kind == "Geom_BezierCurve":
        curve = geomconvert.CurveToBSplineCurve(curve)
    elif kind != "Geom_BSplineCurve":
        return None
    form = P, t, p = spline_part(Geom_BSplineCurve.DownCast(curve), 3, f, last)
    (Q,) = bezier_pieces([form])
    return None if Q is None else (Q, np.unique(t[p : len(P) + 1]), False)


def _points(curve, at) -> np.ndarray:
    return np.array([[*curve.Value(float(t)).Coord(), 1.0] for t in at])


def _turned(Q: np.ndarray, at: np.ndarray, axis: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The pieces ``Q`` turned about the ``axis`` through ``at``, in the arcs between the angles
    ``t``: ``(arcs * pieces, 3, degree + 1, 4)``."""
    foot = Q[..., 3:] * at
    foot = foot + ((Q[..., :3] - foot) @ axis)[..., None] * axis
    x = Q[..., :3] - foot
    y = np.cross(axis, x)
    c = np.cos(0.5 * np.diff(t))
    rows = []
    for a, share in ((t[:-1], 0 * c + 1), (0.5 * (t[:-1] + t[1:]), c), (t[1:], 0 * c + 1)):
        a, share = a[:, None, None, None], share[:, None, None, None]
        X = share * foot + np.cos(a) * x + np.sin(a) * y
        rows.append(np.concatenate([X, share * Q[..., 3:]], axis=-1))
    return np.stack(rows, 2).reshape(-1, 3, *Q.shape[1:])


__all__ = ["swept_patches"]
