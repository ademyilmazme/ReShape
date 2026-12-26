"""Edges that lie on a part of a spline get that part as their own curve.

The kernel puts the seam of a tube where one of its rims begins, and cuts the other rim there. Both
parts of it keep the whole closed curve, and a STEP file says of each only where it begins and ends:
on a closed curve that is not enough. The kernel's reader gave one part the trimming curve of the
other, 0.67 mm off, on 71 of the 194 film holes and pins of a turbine blade: their faces came back
with a tenth or twice of their area. With curves of their own there is nothing to guess. The parts
are exact (knots are inserted), and the parameters stay the same."""

from __future__ import annotations

from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.Geom2d import Geom2d_BSplineCurve
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from . import splines

SAME = 1e-9  # parameters no farther apart are one


def own_pieces(shape) -> int:
    """Give every edge of ``shape`` that uses a part of a spline this part alone, in space and on
    its faces, in place; the number of edges changed."""
    faces_of, changed = TopTools_IndexedDataMapOfShapeListOfShape(), 0
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, faces_of)
    for i in range(1, faces_of.Size() + 1):
        edge = topods.Edge(faces_of.FindKey(i))
        changed += _own_piece(edge, [topods.Face(f) for f in faces_of.FindFromIndex(i)])
    return changed


def _own_piece(edge, faces: list) -> bool:
    if BRep_Tool.Degenerated(edge) or not edge.Location().IsIdentity():
        return False
    curve, a, b = BRep_Tool.Curve(edge)
    whole = _spline(curve, Geom_BSplineCurve)
    if whole is None or a < whole.FirstParameter() - SAME or b > whole.LastParameter() + SAME:
        return False
    if a <= whole.FirstParameter() + SAME and b >= whole.LastParameter() - SAME:
        return False
    trims = []
    for face in faces:
        here = TopLoc_Location()
        surface = BRep_Tool.Surface(face, here)
        trim, first, last = BRep_Tool.CurveOnSurface(edge, face)
        if BRep_Tool.IsClosed(edge, face) or max(abs(first - a), abs(last - b)) > SAME:
            return False  # (a seam has two trimming curves)
        if (own := _spline(trim, Geom2d_BSplineCurve)) is not None:
            trims.append((_part(own, a, b), surface, here))
    build, tolerance = BRep_Builder(), BRep_Tool.Tolerance(edge)
    for trim, surface, here in trims:
        build.UpdateEdge(edge, trim, surface, here, tolerance)
    build.UpdateEdge(edge, _part(whole, a, b), TopLoc_Location(), tolerance)
    build.Range(edge, a, b)
    return True


def _spline(curve, cls):
    """The spline under a curve, ``None`` for another kind."""
    under = splines.untrimmed(curve)
    return cls.DownCast(under) if under.DynamicType().Name() == cls.__name__ else None


def _part(curve, a: float, b: float):
    """The curve between two of its parameters."""
    out = type(curve).DownCast(curve.Copy())
    out.Segment(max(a, out.FirstParameter()), min(b, out.LastParameter()))
    return out


__all__ = ["own_pieces"]
