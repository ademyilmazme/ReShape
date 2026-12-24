"""A solid in forms that another CAD system takes rightly where its STEP file alone is not enough
(report 40). ``write_step`` has already put it into the form that all systems read
(``stepfile.writable``); what is left depends on the system:

- ``within_radius``: circles above the largest radius the system knows. NX refuses them (10 km,
  a face that needs one is lost): an arc of 10 mm on a circle of 93 km becomes a spline curve.
- ``halved``: every closed face and every closed edge in two halves, each edge on a curve of its
  own. A closed face is where a system must find out which part of a surface is meant; a half leaves
  nothing to find out. Without curves of their own two halves lie on the same closed curve, and NX
  took the wrong part of it (2.9 mm off, valid all the same).

The points of the solid stay what they are; ``shape`` is never changed.
"""

from __future__ import annotations

from collections.abc import Iterator

from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepLib import breplib
from OCC.Core.Convert import Convert_QuasiAngular
from OCC.Core.Geom import Geom_BSplineCurve, Geom_TrimmedCurve
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.ShapeUpgrade import (
    ShapeUpgrade_ShapeDivideClosed,
    ShapeUpgrade_ShapeDivideClosedEdges,
)
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .guard import occ_guard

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


__all__ = ["halved", "within_radius"]
