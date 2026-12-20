"""Exact join of B-spline faces sharing a whole boundary (``kernel.edit_join``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_NurbsConvert,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt

from reshape.edit import merge_faces
from reshape.kernel import ShapeHandle
from reshape.kernel.checks import analyzer_report
from reshape.kernel.edit_graph import face_graph

TOL = 0.1


def _wavy_prism() -> ShapeHandle:
    """A prism whose top is a wavy B-spline profile made of two curve segments (two faces on two
    surfaces that share the joint line), every face converted to a B-spline."""
    xs = np.linspace(0.0, 40.0, 9)
    pts = TColgp_Array1OfPnt(1, len(xs))
    for i, x in enumerate(xs):
        pts.SetValue(i + 1, gp_Pnt(float(x), 10.0 + 2.0 * np.sin(x / 6.0), 0.0))
    curve = GeomAPI_PointsToBSpline(pts).Curve()
    a, b = curve.FirstParameter(), curve.LastParameter()
    halves = []
    for lo, hi in ((a, 0.5 * (a + b)), (0.5 * (a + b), b)):
        c = Geom_BSplineCurve.DownCast(curve.Copy())
        c.Segment(lo, hi)
        halves.append(c)
    p0, p1 = halves[0].StartPoint(), halves[1].EndPoint()
    w = BRepBuilderAPI_MakeWire()
    w.Add(BRepBuilderAPI_MakeEdge(halves[0]).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(halves[1]).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(p1, gp_Pnt(p1.X(), 0.0, 0.0)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(p1.X(), 0.0, 0.0), gp_Pnt(p0.X(), 0.0, 0.0)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(p0.X(), 0.0, 0.0), p0).Edge())
    prism = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire()).Face(), gp_Vec(0, 0, 10))
    return ShapeHandle.from_shape(BRepBuilderAPI_NurbsConvert(prism.Shape(), True).Shape(), "t")


def test_two_bspline_faces_on_one_curve_join_exactly():
    h = _wavy_prism()
    g = face_graph(h)
    top = sorted(range(g.n_faces), key=lambda k: -g.centre[k][1])[:2]
    out, o = merge_faces(h, top, TOL, method="join")
    assert o.ok, o.message
    assert o.faces_after == g.n_faces - 1
    assert analyzer_report(out).valid
    assert o.change_mm == pytest.approx(0.0, abs=1e-6)  # the faces' own poles: no refit
    assert "joined exactly" in o.method
    out2, o2 = merge_faces(h, top, TOL)  # Auto takes the same route
    assert o2.ok
    assert "joined exactly" in o2.method


def test_faces_that_do_not_share_a_whole_boundary_are_not_joined():
    h = _wavy_prism()
    g = face_graph(h)
    top = sorted(range(g.n_faces), key=lambda k: -g.centre[k][1])[:1]
    bottom = sorted(range(g.n_faces), key=lambda k: g.centre[k][1])[:1]
    out, o = merge_faces(h, top + bottom, TOL, method="join")
    assert out is None
    assert "do not share whole boundaries" in o.message
