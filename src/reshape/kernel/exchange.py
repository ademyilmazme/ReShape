"""A solid in forms that another CAD system takes rightly where its STEP file alone is not enough
(report 40). ``write_step`` has already put it into the form that all systems read
(``stepfile.writable``); what is left depends on the system:

- ``within_radius``: circles above the largest radius the system knows. NX refuses them (10 km,
  a face that needs one is lost): an arc of 10 mm on a circle of 93 km becomes a spline curve.
- ``turned``: every torus as the surface that its circle makes when it is turned, with the same
  points and parameters. NX takes both, and integrates a torus between edges on splines wrongly now
  and then: a groove of 246 mm^2 on a bent shaft counted 0.05 mm^2, and the shaft weighed 4 % less.
- ``halved``: every closed face and every closed edge in two halves, each edge on a curve of its
  own. A closed face is where a system must find out which part of a surface is meant; a half leaves
  nothing to find out. Without curves of their own two halves lie on the same closed curve, and NX
  took the wrong part of it (2.9 mm off, valid all the same).

The points of the solid stay what they are; ``shape`` is never changed.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepLib import breplib
from OCC.Core.Convert import Convert_QuasiAngular
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_Circle,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.ShapeUpgrade import (
    ShapeUpgrade_ShapeDivideClosed,
    ShapeUpgrade_ShapeDivideClosedEdges,
)
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .guard import occ_guard
from .splines import untrimmed
from .swept import put_on

SAME = 1e-9  # of a curve's range: parameters this close are the same
MATCH_MM = 1e-6  # the curve in space and those on the faces agree to this after halving


def _edges(shape: TopoDS_Shape) -> Iterator:
    found = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, found)
    for i in range(1, found.Size() + 1):
        edge = topods.Edge(found.FindKey(i))
        if not BRep_Tool.Degenerated(edge):
            yield edge


def _radius(edge) -> float:
    """The (larger) radius of an edge on a circle or an ellipse, 0 on any other curve."""
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() == GeomAbs_Circle:
        return curve.Circle().Radius()
    return curve.Ellipse().MajorRadius() if curve.GetType() == GeomAbs_Ellipse else 0.0


def _on_curve(edge, curve: Geom_BSplineCurve) -> None:
    build = BRep_Builder()
    build.UpdateEdge(edge, curve, BRep_Tool.Tolerance(edge))
    build.Range(edge, curve.FirstParameter(), curve.LastParameter(), True)


def within_radius(shape: TopoDS_Shape, limit_mm: float) -> TopoDS_Shape:
    """``shape`` without circles and ellipses of a radius above ``limit_mm``: such edges lie on
    spline curves with the same points at the same parameters. ``shape`` itself without any."""
    if not any(_radius(e) > limit_mm for e in _edges(shape)):
        return shape
    with occ_guard("within_radius"):
        out = BRepBuilderAPI_Copy(shape).Shape()
        for edge in list(_edges(out)):
            if _radius(edge) > limit_mm:
                curve, a, b = BRep_Tool.Curve(edge)
                arc = Geom_TrimmedCurve(curve, a, b)
                _on_curve(edge, geomconvert.CurveToBSplineCurve(arc, Convert_QuasiAngular))
    return out


def _torus(face) -> Geom_ToroidalSurface | None:
    s = untrimmed(BRep_Tool.Surface(face, TopLoc_Location()))
    return Geom_ToroidalSurface.DownCast(s) if s.IsKind("Geom_ToroidalSurface") else None


def _turned(torus: Geom_ToroidalSurface) -> Geom_SurfaceOfRevolution:
    """The circle of the torus in the plane of its axis, turned about it."""
    t = torus.Torus()
    frame, o = t.Position(), t.Location()
    x, y, z = (np.array(d.Coord())
               for d in (frame.XDirection(), frame.YDirection(), frame.Direction()))  # fmt: skip
    middle = gp_Pnt(*(np.array(o.Coord()) + t.MajorRadius() * x).tolist())
    plane = gp_Ax2(middle, gp_Dir(*np.cross(x, z).tolist()), frame.XDirection())
    way = z if np.cross(z, x) @ y > 0 else -z  # a frame may be left-handed
    return Geom_SurfaceOfRevolution(
        Geom_Circle(plane, t.MinorRadius()), gp_Ax1(o, gp_Dir(*way.tolist()))
    )


def turned(shape: TopoDS_Shape) -> TopoDS_Shape:
    """``shape`` with every torus as a turned circle; ``shape`` itself where there is none."""
    def faces(of):
        found = TopTools_IndexedMapOfShape()
        topexp.MapShapes(of, TopAbs_FACE, found)
        return [topods.Face(found.FindKey(i)) for i in range(1, found.Size() + 1)]

    with occ_guard("turned"):
        if not any(_torus(f) for f in faces(shape)):
            return shape
        out = BRepBuilderAPI_Copy(shape).Shape()
        for face in faces(out):
            if torus := _torus(face):
                put_on(face, _turned(torus))
    return out


def halved(shape: TopoDS_Shape) -> TopoDS_Shape:
    """``shape`` with every closed face and edge in two halves, each edge on a curve of its own."""
    with occ_guard("halved"):
        for divide in (ShapeUpgrade_ShapeDivideClosed, ShapeUpgrade_ShapeDivideClosedEdges):
            work = divide(shape)
            work.SetNbSplitPoints(1)
            work.Perform()
            shape = work.Result()
        out = BRepBuilderAPI_Copy(shape).Shape()
        for edge in list(_edges(out)):
            curve, a, b = BRep_Tool.Curve(edge)
            if curve.DynamicType().Name() != "Geom_BSplineCurve":
                continue
            own = Geom_BSplineCurve.DownCast(curve.Copy())
            first, last = own.FirstParameter(), own.LastParameter()
            if not own.IsPeriodic():  # rounding may put an end of the edge just beyond the curve's
                a, b = max(a, first), min(b, last)
            if a - first > SAME * (last - first) or last - b > SAME * (last - first):
                own.Segment(a, b)
                _on_curve(edge, own)
        breplib.SameParameter(out, MATCH_MM, True)
    return out


__all__ = ["halved", "turned", "within_radius"]
