"""Canonical edge curves for the CAD repair workspace (report 33, item 26): an edge whose faces
all lie on planes, cylinders, cones, spheres or tori, but whose 3D curve is a B-spline (as
after ``NurbsConvert``, a STEP export through splines, or Simplify moving faces onto analytic
surfaces with their edges kept), re-expressed as a line, circle or ellipse.

``GeomConvert_CurveToAnaCurve`` (OpenCascade's own recognition; the minimum-gap policy) gives
the candidate conic. It is accepted only where it is measured within the budget of the old curve
and of every face's surface (points along it), and its ends within the budget of the edge's
vertices. The new edge keeps the old vertices (a vertex tolerance is raised to the measured
distance of the new curve's end where needed, never beyond the budget) and the old edge's
parameter curves on its faces (valid on the faces as they are), which
``ShapeFix_Edge.FixSameParameter`` reparametrises to the conic (measuring the edge tolerance);
a missing one is projected (``FixAddPCurve``). Seam edges keep their curve: a recognised
periodic surface's own seam may lie elsewhere, and two parameter curves on it would not close.
The caller judges the solid as for any edit (change, tolerances, validity).
Analysis Situs converts curves with the surfaces in its canonical conversion
(``asiAlgo_ConvertCanonicalMod``); that code derives from OpenCascade's LGPL
``ShapeCustom``, so only the idea is used here.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Line
from OCC.Core.GeomAdaptor import GeomAdaptor_Curve
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCC.Core.GeomConvert import GeomConvert_CurveToAnaCurve, GeomConvert_MinGap
from OCC.Core.ShapeBuild import ShapeBuild_ReShape
from OCC.Core.ShapeFix import ShapeFix_Edge
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Edge, topods
from OCC.Core.TopTools import TopTools_MapOfShape

from .analytic import surface_primitive
from .edit_surface import surface_distance
from .guard import occ_guard
from .shapes import ShapeHandle

CONICS = (GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse)
CHECK_POINTS = 33  # points along a candidate conic where it is measured


def _curve_gap(old, new, a: float, b: float) -> float:
    """Largest distance from points of ``new`` on ``[a, b]`` to the curve ``old``."""
    worst = 0.0
    for t in np.linspace(a, b, CHECK_POINTS):
        pr = GeomAPI_ProjectPointOnCurve(new.Value(float(t)), old)
        worst = max(worst, pr.LowerDistance() if pr.NbPoints() else np.inf)
    return worst


def _candidate(edge, faces, budget: float):
    """``(conic, first, last)`` for ``edge`` within ``budget`` of its curve and faces, or None."""
    curve, a, b = BRep_Tool.Curve(edge)
    if curve is None or GeomAdaptor_Curve(curve).GetType() in CONICS:
        return None
    conv = GeomConvert_CurveToAnaCurve(curve)
    conv.SetConvType(GeomConvert_MinGap)
    try:
        ok, conic, c0, c1 = conv.ConvertToAnalytical(float(budget), None, float(a), float(b))
    except RuntimeError:
        return None
    if not ok or conic is None or conv.Gap() > budget:
        return None
    if _curve_gap(curve, conic, c0, c1) > budget:
        return None
    pts = np.array([conic.Value(float(t)).Coord() for t in np.linspace(c0, c1, CHECK_POINTS)])
    for face in faces:
        if float(surface_distance(BRep_Tool.Surface(face), pts).max()) > budget:
            return None
    return conic, float(c0), float(c1)


def canonical_edges(handle: ShapeHandle, tol_mm: float, budget_share: float = 0.5
                    ) -> tuple[ShapeHandle | None, dict]:  # fmt: skip
    """``handle`` with the B-spline edges of elementary faces as lines, circles and ellipses (see
    the module notes; ``budget_share`` of ``tol_mm`` is the conversion budget), or
    ``(None, info)`` when no edge converts. ``info``: converted, tried, by type."""
    budget = budget_share * float(tol_mm)
    info = {"tried": 0, "converted": 0, "line": 0, "circle": 0, "ellipse": 0}
    with occ_guard("canonical_edges"):
        work = ShapeHandle.from_shape(BRepBuilderAPI_Copy(handle.shape).Shape(), handle.origin)
        idx = work.index
        bld, reshape = BRep_Builder(), ShapeBuild_ReShape()
        new_edges: list[TopoDS_Edge] = []
        for e, fs in enumerate(idx.edge_faces):
            if not fs or any(idx.flags[(e, f)].degenerate or idx.flags[(e, f)].seam for f in fs):
                continue  # a seam stays: a recognised surface's own seam may lie elsewhere
            faces = [idx.face(idx.faces[f]) for f in fs]
            if any(surface_primitive(BRep_Tool.Surface(face)) is None for face in faces):
                continue
            edge = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            info["tried"] += 1
            got = _candidate(edge, faces, budget)
            if got is None:
                continue
            conic, c0, c1 = got
            v0, v1 = topexp.FirstVertex(edge), topexp.LastVertex(edge)
            p0, p1 = conic.Value(c0), conic.Value(c1)
            d0, d1 = p0.Distance(BRep_Tool.Pnt(v0)), p1.Distance(BRep_Tool.Pnt(v1))
            if max(d0, d1) > budget:
                continue
            new = TopoDS_Edge()
            bld.MakeEdge(new, conic, BRep_Tool.Tolerance(edge))
            bld.Add(new, v0.Oriented(TopAbs_FORWARD))
            bld.Add(new, v1.Oriented(TopAbs_REVERSED))
            bld.Range(new, c0, c1)
            for face in faces:  # the old edge's parameter curves
                pf, a1, b1 = BRep_Tool.CurveOnSurface(edge, face)
                bld.UpdateEdge(new, pf, face, BRep_Tool.Tolerance(edge))
                bld.Range(new, face, float(a1), float(b1))
            bld.SameRange(new, False)  # reparametrised to the conic by SameParameter below
            bld.SameParameter(new, False)
            for v, d in ((v0, d0), (v1, d1)):
                if d > BRep_Tool.Tolerance(v):  # the measured need, within the budget
                    bld.UpdateVertex(v, d * 1.01 + 1e-9)
            reshape.Replace(edge, new)
            new_edges.append(new)
            kind = GeomAdaptor_Curve(conic).GetType()
            info["line" if kind == GeomAbs_Line else "circle" if kind == GeomAbs_Circle
                 else "ellipse"] += 1  # fmt: skip
            info["converted"] += 1
        if not new_edges:
            return None, info
        shape = reshape.Apply(work.shape)
        news = TopTools_MapOfShape()
        for n in new_edges:
            news.Add(n)
        fix = ShapeFix_Edge()
        ex = TopExp_Explorer(shape, TopAbs_FACE)
        while ex.More():  # parameter curves of the new edges on their faces (both on a seam)
            face = topods.Face(ex.Current())
            ee = TopExp_Explorer(face, TopAbs_EDGE)
            while ee.More():
                edge = topods.Edge(ee.Current())
                if news.Contains(edge) and BRep_Tool.CurveOnSurface(edge, face)[0] is None:
                    fix.FixAddPCurve(edge, face, BRep_Tool.IsClosed(edge, face), 1e-7)
                ee.Next()
            ex.Next()
        ex = TopExp_Explorer(shape, TopAbs_EDGE)
        while ex.More():  # the measured tolerance of each new edge
            edge = topods.Edge(ex.Current())
            if news.Contains(edge):
                fix.FixSameParameter(edge)
            ex.Next()
    return ShapeHandle.from_shape(shape, f"edges:{handle.origin}"), info


__all__ = ["canonical_edges"]
