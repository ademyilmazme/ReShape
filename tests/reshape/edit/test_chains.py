# ruff: noqa: PT018
"""Runs of edges joined into one curve (Remove Extra Edges; report 33 items 18 and 19): exact
concatenation of tangent chains of curves, a fit for faceted polylines."""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_NurbsConvert,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosedEdges
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.edit import edge_chains, merge_faces, remove_extra_edges
from reshape.kernel import ShapeHandle
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.edit_graph import face_graph
from reshape.kernel.edit_ops import merge_edge_chains

TOL = 0.1


def _split_bspline_cylinder() -> ShapeHandle:
    """A cylinder (radius 10, height 20) as B-splines whose two circles are each cut into two
    edges on two separate (equal) curves: no exact merge joins them, the joints are tangent."""
    cyl = BRepBuilderAPI_NurbsConvert(BRepPrimAPI_MakeCylinder(10.0, 20.0).Shape(), True).Shape()
    div = ShapeUpgrade_ShapeDivideClosedEdges(cyl)
    div.SetNbSplitPoints(1)
    div.Perform()
    shape = div.Result()
    b, ex = BRep_Builder(), TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        c, _, _ = BRep_Tool.Curve(e)
        if c is not None:
            b.UpdateEdge(e, Geom_BSplineCurve.DownCast(c.Copy()), BRep_Tool.Tolerance(e))
        ex.Next()
    return ShapeHandle.from_shape(shape, "test")


def _prism(n: int) -> ShapeHandle:
    poly = BRepBuilderAPI_MakePolygon()
    for k in range(n):
        t = 2 * math.pi * k / n
        poly.Add(gp_Pnt(10 * math.cos(t), 10 * math.sin(t), 0.0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 20)).Shape(), "test")


def _valid(h: ShapeHandle) -> bool:
    return analyzer_report(h).valid and not closure_report(h).free_edges


def test_a_tangent_chain_of_curves_is_joined_exactly():
    h = _split_bspline_cylinder()
    assert face_graph(h).n_edges == 5  # two circles of two edges each, and the seam
    out, o = remove_extra_edges(h, None, TOL)
    assert o.ok and o.edges_after == 3 and _valid(out)
    assert "2 joined exactly" in o.method
    # the geometry is unchanged: no refit within half the tolerance
    assert o.change_mm < 1e-6 and o.max_tolerance_mm < 1e-6


def _cylinder_with_polygon_caps() -> ShapeHandle:
    """The 24-sided prism with its sides merged into one cylinder: its caps' polygons are runs
    of 24 straight edges between the same two faces."""
    h = _prism(24)
    g = face_graph(h)
    side = [k for k in range(g.n_faces) if abs(g.centre[k][2] - 10.0) < 1e-6]
    out, o = merge_faces(h, side, 0.5)
    assert o.ok and "cylinder" in o.method, o.message
    return out


def test_a_faceted_polyline_is_fitted_not_concatenated():
    h = _cylinder_with_polygon_caps()
    g = face_graph(h)
    bottom = [j for j in range(g.n_edges) if abs(g.edge_mid[j][2]) < 1e-9]
    runs = edge_chains(g, bottom, 95.0, g.edge_tangents)  # the polygon as one closed run
    assert [len(c) for c, _ in runs] == [24]
    out, why, info = merge_edge_chains(h, runs, 1.0)
    assert out is not None, why
    assert info["merged"] == 1 and info["exact"] == 0
    assert 0.0 < info["deviation_mm"] <= 1.0


def test_tangent_joints_are_those_of_curves_not_of_polygons():
    from reshape.kernel.edit_chains import tangent_joints

    h = _split_bspline_cylinder()
    g = face_graph(h)
    runs = [r for r in edge_chains(g, None, 20.0, g.edge_tangents) if len(r[0]) == 2]
    assert len(runs) == 2 and all(tangent_joints(h, c, f) for c, f in runs)
    p = _cylinder_with_polygon_caps()
    gp = face_graph(p)
    bottom = [j for j in range(gp.n_edges) if abs(gp.edge_mid[j][2]) < 1e-9]
    ((chain, fwd),) = edge_chains(gp, bottom, 95.0, gp.edge_tangents)
    assert not tangent_joints(p, chain, fwd)  # 15 degrees at every corner


def test_the_fitted_curve_ends_on_the_run_vertices_and_holds_its_points():
    from OCC.Core.gp import gp_Pnt

    from reshape.kernel.edit_chains import fitted_chain_curve

    k = np.arange(17)
    V = np.c_[10 * np.cos(np.pi * k / 32), 10 * np.sin(np.pi * k / 32), 0 * k] + 5000.0
    w = np.linspace(0.0, 1.0, 24)[1:, None]
    P = np.concatenate([V[:1], *(a + w * (b - a) for a, b in zip(V[:-1], V[1:], strict=True))])
    ends = (gp_Pnt(*map(float, V[0])), gp_Pnt(*map(float, V[-1])))
    curve, dev = fitted_chain_curve(P, TOL, ends)
    assert curve is not None and curve.Degree() == 3
    assert curve.StartPoint().Distance(ends[0]) < 1e-9
    assert curve.EndPoint().Distance(ends[1]) < 1e-9
    assert dev <= 0.5 * TOL
