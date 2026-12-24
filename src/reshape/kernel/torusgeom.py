"""How far a surface of revolution lies from the torus it should be (report 39).

A STEP file holds a torus whose tube is larger than its ring as a surface of revolution, and its
circle as a spline: 1.2e-7 mm from it at a radius of 5 mm. In the plane of the profile a point
``(r, h)`` is ``|g| / (distance from the centre + tube)`` from the circle, with
``g = (r - ring)^2 + h^2 - tube^2``, and ``g`` is not larger than its Bernstein coefficients."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_SurfaceOfRevolution, Geom_ToroidalSurface, Geom_TrimmedCurve
from OCC.Core.GeomConvert import geomconvert

from ..geometry.bernstein import product, restricted
from . import splines

KINDS = ["Geom_SurfaceOfRevolution", "Geom_ToroidalSurface"]
PROFILES = {"Geom_BezierCurve", "Geom_BSplineCurve", "Geom_Circle", "Geom_Ellipse"}
PIECES = 8  # of every span: the coefficients are 64 times nearer to the function than its own


def torus_bound(fa, fb) -> float | None:
    """Bound of the distance of the turned profile from the torus, for two faces of which one lies
    on a surface of revolution and the other one on a torus; ``None`` for others."""
    faces = {}
    for f in (fa, fb):
        s = splines.untrimmed(BRep_Tool.Surface(f))
        faces[s.DynamicType().Name()] = f, s
    if sorted(faces) != KINDS:
        return None
    (face, s), (_, t) = (faces[k] for k in KINDS)
    turned, torus = Geom_SurfaceOfRevolution.DownCast(s), Geom_ToroidalSurface.DownCast(t).Torus()
    H = _profile(turned.BasisCurve(), *breptools.UVBounds(face)[2:])
    if H is None:
        return None
    axis, own = turned.Axis(), torus.Axis()
    o, z, c, n = (np.array(x.Coord()) for x in (axis.Location(), axis.Direction(),
                                                own.Location(), own.Direction()))  # fmt: skip
    ring, tube, w = torus.MajorRadius(), torus.MinorRadius(), H[..., 3]
    at = o + (c - o) @ z * z  # the centre of the torus, on the axis of the other surface
    X = H[..., :3] - w[..., None] * at
    aside = X - (X @ z)[..., None] * z
    far = np.linalg.norm(aside / w[..., None], axis=-1)
    e = aside.reshape(-1, 3)[int(far.argmax())]
    if not np.linalg.norm(e) > 0.0:
        return None
    e = e / np.linalg.norm(e)
    r, h, beside = X @ e, X @ z, np.abs(X @ np.cross(z, e) / w).max()
    off = []
    for side in (1.0, -1.0):  # the profile may be that of the inner sheet, beyond the axis
        g = product(r - side * ring * w, r - side * ring * w) + product(h, h)
        g = np.abs(g - tube * tube * product(w, w)).max((1, 2))
        g = float((g / w.min((1, 2)) ** 2).max())
        off.append(g / (tube + max(tube * tube - g, 0.0) ** 0.5))
    moved = min(np.linalg.norm(z - n), np.linalg.norm(z + n)) * (ring + tube)
    return float(min(off) + beside + np.linalg.norm(c - at) + moved)


def _profile(curve, first: float, last: float) -> np.ndarray | None:
    """The homogeneous poles ``(n, degree + 1, 1, 4)`` of the pieces of a part of the curve."""
    if splines.untrimmed(curve).DynamicType().Name() not in PROFILES:
        return None
    if not curve.IsPeriodic():
        first, last = max(first, curve.FirstParameter()), min(last, curve.LastParameter())
    c = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(curve, first, last))
    if c.IsPeriodic():
        c.SetNotPeriodic()
    p = c.Degree()
    c.IncreaseMultiplicity(1, c.NbKnots(), p)
    H = np.array([[*c.Pole(i).Coord(), 1.0] for i in range(1, c.NbPoles() + 1)])
    H *= np.array([[c.Weight(i)] for i in range(1, c.NbPoles() + 1)])
    H = H[np.arange(0, len(H) - 1, p)[:, None] + np.arange(p + 1)][:, :, None]
    cut = np.linspace(0.0, 1.0, PIECES + 1)
    a, b = (np.tile(x, len(H)) for x in (cut[:-1], cut[1:]))
    return restricted(np.repeat(H, PIECES, axis=0), 1, a, b)


__all__ = ["torus_bound"]
