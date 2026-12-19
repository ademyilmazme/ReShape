"""Split Face along a parameter line of the face's surface (``reshape.edit``, report 31): the
u- or v-iso line through a picked point, imprinted by OpenCascade's general fuse
(``BRepAlgoAPI_Splitter`` with the line as a tool edge lying on the face), and the face's
normal at a point (Split Face by two points cuts with the plane through both points that
contains that normal)."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Splitter
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom2d import Geom2d_Line, Geom2d_TrimmedCurve
from OCC.Core.Geom2dAPI import Geom2dAPI_InterCurveCurve
from OCC.Core.GeomAbs import GeomAbs_Plane
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.gp import gp_Dir, gp_Dir2d, gp_Lin, gp_Pnt, gp_Pnt2d
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape

from .edit_ops import finish
from .guard import occ_guard
from .shapes import ShapeHandle


def _face(handle: ShapeHandle, k: int):
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(handle.shape, TopAbs_FACE, m)
    return topods.Face(m.FindKey(int(k) + 1))


def face_normal_at(handle: ShapeHandle, k: int, point) -> np.ndarray | None:
    """Outward unit normal of face ``k`` (0-based) at its point nearest ``point``."""
    with occ_guard("face_normal_at"):
        face = _face(handle, k)
        surf = BRep_Tool.Surface(face)
        uv = ShapeAnalysis_Surface(surf).ValueOfUV(gp_Pnt(*map(float, point)), 1e-7)
        props = GeomLProp_SLProps(surf, uv.X(), uv.Y(), 1, 1e-9)
        if not props.IsNormalDefined():
            return None
        n = np.array(props.Normal().Coord())
        return -n if face.Orientation() == TopAbs_REVERSED else n


def face_normals(handle: ShapeHandle, faces) -> np.ndarray:
    """Outward unit normals of faces ``faces`` (0-based) at the middle of their parameter boxes
    (a plane's own normal; NaN where a face has none there)."""
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(handle.shape, TopAbs_FACE, m)
    out = np.full((len(faces), 3), np.nan)
    with occ_guard("face_normals"):
        for i, k in enumerate(faces):
            face = topods.Face(m.FindKey(int(k) + 1))
            ad = BRepAdaptor_Surface(face, False)
            if ad.GetType() == GeomAbs_Plane:
                n = np.array(ad.Plane().Axis().Direction().Coord())
            else:
                u0, u1, v0, v1 = breptools.UVBounds(face)
                props = GeomLProp_SLProps(BRep_Tool.Surface(face), 0.5 * (u0 + u1),
                                          0.5 * (v0 + v1), 1, 1e-9)  # fmt: skip
                if not props.IsNormalDefined():
                    continue
                n = np.array(props.Normal().Coord())
            out[i] = -n if face.Orientation() == TopAbs_REVERSED else n
    return out


def face_ray_point(handle: ShapeHandle, k: int, ray) -> np.ndarray | None:
    """The point of face ``k`` (0-based) a click picked: ``ray`` is ``(x, y, z, dx, dy, dz)``,
    a point of the view's line through the click and the viewing direction (towards the
    scene); of the line's crossings with the face, the one nearest the eye (the visible one)."""
    o, d = np.asarray(ray[:3], float), np.asarray(ray[3:6], float)
    if float(np.linalg.norm(d)) <= 0.0:
        return None
    with occ_guard("face_ray_point"):
        inter = IntCurvesFace_ShapeIntersector()
        inter.Load(_face(handle, k), 1e-7)
        inter.Perform(gp_Lin(gp_Pnt(*o), gp_Dir(*d)), -1e12, 1e12)
        if not inter.IsDone() or not inter.NbPnt():
            return None
        best = min(range(1, inter.NbPnt() + 1), key=inter.WParameter)
        return np.array(inter.Pnt(best).Coord())


def _inside(face, line, lo: float, hi: float) -> list[tuple[float, float]]:
    """The stretches ``(t0, t1)`` of the 2D ``line`` (parameters in ``[lo, hi]``) inside
    ``face``: cut where the line crosses the parameter curves of the face's edges, kept where
    their midpoint is inside (a trimmed face's parameter box is larger than the face)."""
    seg = Geom2d_TrimmedCurve(line, lo, hi)
    o, d = line.Location(), line.Direction()
    ts = [lo, hi]
    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        c2d, a, b = BRep_Tool.CurveOnSurface(topods.Edge(ex.Current()), face)
        if c2d is not None and b > a:
            hit = Geom2dAPI_InterCurveCurve(seg, Geom2d_TrimmedCurve(c2d, a, b), 1e-9)
            for i in range(1, hit.NbPoints() + 1):
                q = hit.Point(i)
                ts.append((q.X() - o.X()) * d.X() + (q.Y() - o.Y()) * d.Y())
        ex.Next()
    ts = np.unique(np.clip(np.round(ts, 12), lo, hi))
    out = []
    for t0, t1 in zip(ts[:-1], ts[1:], strict=True):
        if t1 - t0 <= 1e-9 * max(hi - lo, 1.0):
            continue
        mid = line.Value(0.5 * (t0 + t1))
        if BRepClass_FaceClassifier(face, mid, 1e-7).State() == TopAbs_IN:
            out.append((float(t0), float(t1)))
    return out


def split_face_by_iso(handle: ShapeHandle, k: int, point, direction: str
                      ) -> tuple[ShapeHandle | None, str]:  # fmt: skip
    """Face ``k`` (0-based) split along the iso line of its surface through the point of the
    face nearest ``point``: ``direction`` ``"u"`` (u constant, the line runs in v) or ``"v"``.
    Only the stretches of the line inside the face cut (``_inside``), as edges on its surface
    imprinted by the general fuse. The neighbours keep their faces; ``(None, reason)`` when the
    line does not divide the face (one straight line on a closed face) or the result is not a
    valid solid."""
    with occ_guard("split_face_by_iso"):
        face = _face(handle, k)
        surf = BRep_Tool.Surface(face)
        uv = ShapeAnalysis_Surface(surf).ValueOfUV(gp_Pnt(*map(float, point)), 1e-7)
        u0, u1, v0, v1 = breptools.UVBounds(face)
        if direction == "u":
            line, hi = Geom2d_Line(gp_Pnt2d(uv.X(), v0), gp_Dir2d(0.0, 1.0)), v1 - v0
        elif direction == "v":
            line, hi = Geom2d_Line(gp_Pnt2d(u0, uv.Y()), gp_Dir2d(1.0, 0.0)), u1 - u0
        else:
            raise ValueError(f"direction must be 'u' or 'v', got {direction!r}")
        stretches = _inside(face, line, 0.0, hi)
        if not stretches:
            return None, "the iso line through the point does not cross the face"
        args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
        args.Append(handle.shape)
        for t0, t1 in stretches:
            mk = BRepBuilderAPI_MakeEdge(line, surf, t0, t1)
            if not mk.IsDone():
                return None, "no iso line through the point"
            edge = mk.Edge()
            breplib.BuildCurves3d(edge)
            tools.Append(edge)
        sp = BRepAlgoAPI_Splitter()
        sp.SetArguments(args)
        sp.SetTools(tools)
        sp.Build()
        if not sp.IsDone():
            return None, "the face could not be split along the line"
        out = sp.Shape()
    return finish(out, handle, f"split:{handle.origin}")


__all__ = ["face_normal_at", "face_normals", "face_ray_point", "split_face_by_iso"]
