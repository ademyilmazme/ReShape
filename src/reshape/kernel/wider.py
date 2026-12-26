"""The surface of a face as a face of its own that reaches beyond it (reports 40 and 43).

A CAD system that gives a face another surface trims that surface with the faces around it, so it
has to end outside of them. Planes, cylinders, cones, spheres and tori only need wider bounds; a
spline surface is led on by its own curvature where the face comes near its end. What is closed
stays closed."""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import (
    Geom_BSplineSurface,
    Geom_ConicalSurface,
    Geom_RectangularTrimmedSurface,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.GeomLib import geomlib

from .guard import occ_guard
from .ownperiod import uv_bounds
from .shapes import ShapeHandle
from .splines import untrimmed

WIDER = 0.1  # of the size of the face: how far the surface reaches beyond it
WHOLE_TURN = 2.0 * math.pi
ANALYTIC = ("Geom_Plane", "Geom_CylindricalSurface", "Geom_ConicalSurface",
            "Geom_SphericalSurface", "Geom_ToroidalSurface")  # fmt: skip


def led_on(s: Geom_BSplineSurface, used: tuple[float, ...],
           by: float = WIDER) -> Geom_BSplineSurface:  # fmt: skip
    """A spline surface that goes on where the bounds ``used`` come near its end."""
    ends = s.Bounds()
    corner = [np.array(s.Value(u, v).Coord()) for u in ends[:2] for v in ends[2:]]
    for way, (a, b) in enumerate(((0, 1), (2, 3))):
        if (s.IsUClosed, s.IsVClosed)[way]():
            continue
        length = np.linalg.norm(corner[2 - way] - corner[0]) + 1e-9
        for after, (end, last) in enumerate(((ends[a], used[a]), (ends[b], used[b]))):
            if abs(end - last) < by * abs(ends[b] - ends[a]):
                s = geomlib.ExtendSurfByLength(s, by * length, 2, way == 0, bool(after))
                s = Geom_BSplineSurface.DownCast(s)
    return s


def _wide(low: float, high: float, by: float, turn: bool) -> tuple[float, float]:
    """The bounds and as much more; in an angle never more than one turn."""
    width = high - low
    if not turn:
        return low - by * width, high + by * width
    if width >= WHOLE_TURN - 1e-6:
        return low, low + WHOLE_TURN
    more = min(by * width, (WHOLE_TURN - width) / 3.0)
    return low - more, high + more


def _wide_bounds(s, name: str, used: tuple[float, ...], by: float) -> tuple[float, ...]:
    u0, u1, v0, v1 = used
    a = _wide(u0, u1, by, turn=name != "Geom_Plane")
    b = _wide(v0, v1, by, turn=name == "Geom_ToroidalSurface")
    if name == "Geom_ConicalSurface":  # not beyond its tip
        cone = Geom_ConicalSurface.DownCast(s)
        tip = -cone.RefRadius() / math.sin(cone.SemiAngle())
        b = (max(b[0], 0.5 * (v0 + tip)), b[1]) if tip < v0 else (b[0], min(b[1], 0.5 * (v1 + tip)))
    if name == "Geom_SphericalSurface":
        b = max(b[0], -0.5 * math.pi), min(b[1], 0.5 * math.pi)
    return (*a, *b)


def wider_face(handle: ShapeHandle, k: int, by: float = WIDER) -> ShapeHandle | None:
    """The surface of face ``k`` (0-based) as a face of its own that reaches beyond it by the share
    ``by`` of its size; ``None`` where the kernel finds none."""
    with occ_guard("wider_face"):
        face = handle.index.face(handle.index.faces[k])
        s, used = untrimmed(BRep_Tool.Surface(face)), uv_bounds(face)
        name = s.DynamicType().Name()
        if name in ANALYTIC:
            made = BRepBuilderAPI_MakeFace(s, *_wide_bounds(s, name, used, by), 1e-7)
        else:
            if name != "Geom_BSplineSurface":
                cut = Geom_RectangularTrimmedSurface(s, *used)
                s = geomconvert.SurfaceToBSplineSurface(cut)
            spline = Geom_BSplineSurface.DownCast(s.Copy())
            if spline.IsUPeriodic():
                spline.SetUNotPeriodic()
            if spline.IsVPeriodic():
                spline.SetVNotPeriodic()
            made = BRepBuilderAPI_MakeFace(led_on(spline, used, by), 1e-7)
        return ShapeHandle.from_shape(made.Face(), "wider face") if made.IsDone() else None


__all__ = ["WIDER", "led_on", "wider_face"]
