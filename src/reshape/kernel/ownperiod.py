"""Faces that reach over the end of their surface's period (report 40).

A closed spline surface has a beginning, and a face on it may lie across that: the wall of a vane
from 0.475 to 1.475 of the period. The same face on the same surface, begun at the face's own first
parameter, has the same points and parameters, and is understood where the other is not:

- **by the integrals.** OpenCascade's adaptive ones are wrong on a face across the end without
  telling: of 108 solids from ReShape 4 had volumes 0.2 to 5 % off (a vane: 9692 mm^3 to 1e-9, 9345
  to 1e-6; its mesh has 9667), a bar whose wall begins 0.9 periods on 20 %. With the surface begun
  at the face they agree to 1e-6 (9670.27).
- **by other CAD systems.** Siemens NX drops the seam edge of such a wall from a STEP file now and
  then, and with it the whole wall: a wing of 1.65e8 mm^3 arrived with 187 mm^3, as a valid solid.
"""

from __future__ import annotations

import math

from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.TColStd import TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_MapOfShape

from .splines import untrimmed

SAME = 1e-9  # of the period: parameters this close are the same


def _surface(face) -> Geom_BSplineSurface | None:
    """The spline surface the face refers to, not a copy (``None``: it is of another kind)."""
    s = untrimmed(BRep_Tool.Surface(face, TopLoc_Location()))
    if s.DynamicType().Name() != "Geom_BSplineSurface":
        return None
    return Geom_BSplineSurface.DownCast(s)


def _across(face) -> list[tuple[int, float, float, float]]:
    """The ways (0: u, 1: v) in which ``face`` reaches over the end of its surface's period, with
    the ends of that and the face's first parameter."""
    s = _surface(face)
    if s is None:
        return []
    ends, box, out = s.Bounds(), breptools.UVBounds(face), []
    for way, periodic in enumerate((s.IsUPeriodic(), s.IsVPeriodic())):
        first, last = ends[2 * way : 2 * way + 2]
        lo, hi = box[2 * way : 2 * way + 2]
        slack = SAME * (last - first)
        if periodic and (lo < first - slack or hi > last + slack):
            out.append((way, first, last, lo))
    return out


def _begin(s: Geom_BSplineSurface, way: int, first: float, last: float, lo: float) -> None:
    """The surface itself is changed: it begins at ``lo`` in ``way`` and is the same as before."""
    w, period = "UV"[way], last - first
    knot, count = getattr(s, f"{w}Knot"), getattr(s, f"Nb{w}Knots")
    turns = math.floor((lo - first) / period + SAME)
    at = lo - turns * period
    if min(abs(knot(i) - at) for i in range(1, count() + 1)) > SAME * period:
        getattr(s, f"Insert{w}Knot")(at, 1, SAME * period, False)
    i = min(range(1, count() + 1), key=lambda i: abs(knot(i) - at))
    if 1 < i < count():
        getattr(s, f"Set{w}Origin")(i)
    if turns:
        knots = TColStd_Array1OfReal(1, count())
        for i in range(1, count() + 1):
            knots.SetValue(i, knot(i) + turns * period)
        getattr(s, f"Set{w}Knots")(knots)


def _faces(shape: TopoDS_Shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(topods.Face(ex.Current()))
        ex.Next()
    return out


def begun_at_faces(shape: TopoDS_Shape) -> TopoDS_Shape:
    """``shape``, or a copy of it in which the spline surfaces of such faces begin at the face's
    first parameter. The points, the parameters, the trimming curves, the edges and the tolerances
    stay what they are."""
    if not any(_across(f) for f in _faces(shape)):
        return shape
    out = BRepBuilderAPI_Copy(shape).Shape()  # every face with a surface of its own
    done = TopTools_MapOfShape()
    for face in _faces(out):
        if done.Add(face):
            s = _surface(face)
            for todo in _across(face):
                _begin(s, *todo)
    return out


def begun_at_face(face):
    """The same for one face."""
    out = begun_at_faces(face)
    return face if out is face else topods.Face(out)


def measurable(shape: TopoDS_Shape) -> TopoDS_Shape:
    """What the integrals of the volume and the area of ``shape`` are taken over: ``shape`` itself
    or, with a face as described above, its faces alone, that one replaced (``begun_at_face``).
    ``shape`` is not changed."""
    if shape.IsNull():
        return shape
    old = _faces(shape)
    faces = [begun_at_face(f) for f in old]
    if all(a is b for a, b in zip(old, faces, strict=True)):
        return shape
    build, out = BRep_Builder(), TopoDS_Compound()
    build.MakeCompound(out)
    for face in faces:
        build.Add(out, face)
    return out


__all__ = ["begun_at_face", "begun_at_faces", "measurable"]
