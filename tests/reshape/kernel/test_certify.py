"""Every edge of a shape against its faces over its complete length (report 39)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_CylindricalSurface,
    Geom_RectangularTrimmedSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
)
from OCC.Core.Geom2d import Geom2d_Line
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.geometry.unroll import OVERSHOOT
from reshape.kernel import ShapeHandle
from reshape.kernel.certify import (
    boundary_spans,
    edge_gap,
    pcurve_form,
    span_summary,
    span_verdict,
    surface_form,
)
from reshape.kernel.convert import nurbs_convert
from reshape.surfnet.span import SpanStatus


def _drilled_block():
    box = BRepPrimAPI_MakeBox(40.0, 30.0, 10.0).Shape()
    tilted = gp_Ax2(gp_Pnt(20, 15, -5), gp_Dir(0.2, 0, 1))
    cut = BRepAlgoAPI_Cut(box, BRepPrimAPI_MakeCylinder(tilted, 5.0, 30.0).Shape()).Shape()
    return ShapeHandle.from_shape(cut, "test")


def test_exact_primitives_are_proven_exact():
    for shape in (
        BRepPrimAPI_MakeBox(1.0, 2.0, 3.0),
        BRepPrimAPI_MakeCylinder(5.0, 9.0),
        BRepPrimAPI_MakeCone(5.0, 2.0, 9.0),
        BRepPrimAPI_MakeSphere(4.0),
        BRepPrimAPI_MakeTorus(9.0, 2.0),
    ):
        uses, left = boundary_spans(ShapeHandle.from_shape(shape.Shape(), "test"))
        assert left == 0
        assert {u.bound.status for u in uses} == {SpanStatus.WITHIN}
        assert max(u.bound.upper_mm for u in uses) < 1e-9


def test_every_edge_of_an_intersection_is_bounded_and_its_nurbs_copy_too():
    h = _drilled_block()
    for shape in (h, nurbs_convert(h).handle):
        s = span_summary(*boundary_spans(shape))
        assert s["estimated"] == 0
        assert s["max_deviation_mm"]["of"] == s["edge_uses"] == 30
        assert s["max_deviation_mm"]["at_least"] <= s["max_deviation_mm"]["at_most"] < 1e-3
        assert span_verdict(s, 0.1) == "pass"
        assert span_verdict(s, 1e-12) == "fail"


def test_fillets_are_read_as_well():
    shape = BRepPrimAPI_MakeBox(20.0, 20.0, 20.0).Shape()
    mk = BRepFilletAPI_MakeFillet(shape)
    idx = ShapeHandle.from_shape(shape, "test").index
    for e in idx.edges:
        mk.Add(3.0, idx.edge(e))
    s = span_summary(*boundary_spans(ShapeHandle.from_shape(mk.Shape(), "test")))
    assert s["estimated"] == 0
    assert s["max_deviation_mm"]["at_most"] < 1e-3


def _array(cls, values, base: int = 1):
    out = cls(base, base + len(values) - 1)
    for i, x in enumerate(values):
        out.SetValue(base + i, x)
    return out


def _spline(closed: bool) -> Geom_BSplineCurve:
    """A plane cubic with single knots; closed, its seam is as smooth as the others."""
    n = 9
    a = np.arange(n) * 2 * math.pi / n if closed else np.linspace(0.3, 2.5, n)
    r = 6.0 + np.array([0.0, 1, -1, 0.5, 1, 0, -1, 1, 0.5])
    poles = [gp_Pnt(float(x), float(y), 0.0) for x, y in zip(r * np.cos(a), r * np.sin(a),
                                                            strict=True)]  # fmt: skip
    knots = [float(i) for i in range(n + 1 if closed else n - 2)]
    mults = [1] * len(knots) if closed else [4, *([1] * (len(knots) - 2)), 4]
    return Geom_BSplineCurve(_array(TColgp_Array1OfPnt, poles), _array(TColStd_Array1OfReal, knots),
                             _array(TColStd_Array1OfInteger, mults), 3, closed)  # fmt: skip


def _swept(closed: bool) -> Geom_BSplineSurface:
    """The spline of ``_spline`` ruled to a shifted copy of itself."""
    c = _spline(closed)
    n = c.NbPoles()
    poles = TColgp_Array2OfPnt(1, n, 1, 2)
    for i in range(1, n + 1):
        P = c.Pole(i)
        poles.SetValue(i, 1, P)
        poles.SetValue(i, 2, gp_Pnt(1.2 * P.X(), P.Y() + 1.0, 8.0))
    return Geom_BSplineSurface(poles, c.Knots(), _array(TColStd_Array1OfReal, [0.0, 1.0]),
                               c.Multiplicities(), _array(TColStd_Array1OfInteger, [2, 2]), 3, 1,
                               closed, False)  # fmt: skip


def _seamed_cylinder():
    tube = Geom_RectangularTrimmedSurface(Geom_CylindricalSurface(gp_Ax3(), 5.0), -20, 20, False)
    return geomconvert.SurfaceToBSplineSurface(tube)


AXIS = gp_Ax1(gp_Pnt(0, -20, 0), gp_Dir(1, 0, 0))
OFF_THE_KNOTS = {  # a surface and a pcurve that leaves its knots: across a seam, or a little
    "the exact cylinder": (_seamed_cylinder, (-1.0, 0.0), (1.0, 0.4), 6.0),
    "a smooth seam": (lambda: _swept(True), (7.0, 0.1), (1.0, 0.1), 8.0),
    "a border": (lambda: _swept(False), (5.0, 0.2), (1.0, 0.1), 1.11),
    "a closed profile extruded": (
        lambda: Geom_SurfaceOfLinearExtrusion(_spline(True), gp_Dir(0, 0, 1)),
        (7.0, 0.0), (1.0, 0.3), 14.0),
    "an open profile extruded": (
        lambda: Geom_SurfaceOfLinearExtrusion(_spline(False), gp_Dir(0, 0, 1)),
        (0.1, 0.0), (-1.0, 0.3), 0.22),
    "a closed profile revolved": (
        lambda: Geom_SurfaceOfRevolution(_spline(True), AXIS), (0.3, 7.0), (0.1, 1.0), 6.0),
    "an open profile revolved": (
        lambda: Geom_SurfaceOfRevolution(_spline(False), AXIS), (0.3, 5.9), (0.1, 1.0), 0.21),
}  # fmt: skip


@pytest.mark.parametrize("name", OFF_THE_KNOTS)
def test_a_surface_is_followed_beyond_its_knots_as_the_kernel_evaluates_it(name):
    """The kernel wraps the parameter at a seam and goes on past a border. Continued at the seam
    instead, the airfoil of the HPT vane had a gap of 1 mm that is not there; joined to itself
    without its seam knots, a smooth ring had one of 0.139 mm, and with the ends of its profile
    held an exact prism had one of 30 mm."""
    make, at, along, end = OFF_THE_KNOTS[name]
    s = make()
    line = Geom2d_Line(gp_Pnt2d(*at), gp_Dir2d(*along))
    q = pcurve_form(line)
    on = surface_form(s).over(q, 0.0, end)
    t = np.linspace(0.0, end, 301)
    got = on.at(q.at(t)[0])[0]
    want = np.array([s.Value(*line.Value(float(x)).Coord()).Coord() for x in t])
    assert np.abs(got - want).max() < 1e-11


def test_far_beyond_a_border_nothing_is_claimed():
    """The knots end at 6: beyond that the end polynomials go on as far as ``OVERSHOOT`` says."""
    q = pcurve_form(Geom2d_Line(gp_Pnt2d(5.0, 0.2), gp_Dir2d(1.0, 0.0)))
    swept = surface_form(_swept(False))
    assert swept.over(q, 0.0, 1.0 + 0.9 * OVERSHOOT * 6.0) is not None
    assert swept.over(q, 0.0, 1.0 + 1.1 * OVERSHOOT * 6.0) is None


def test_a_prism_over_the_seam_of_its_profile_is_proven_exact():
    """An exact solid. Its edges and its wall run across the seam of the closed spline."""
    c = _spline(True)
    a, b = 6.0, 12.0
    arc = BRepBuilderAPI_MakeEdge(c, a, b).Edge()
    chord = BRepBuilderAPI_MakeEdge(c.Value(b), c.Value(a)).Edge()
    wire = BRepBuilderAPI_MakeWire(arc, chord).Wire()
    face = BRepBuilderAPI_MakeFace(wire).Face()
    solid = ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5)).Shape(), "test")
    uses, left = boundary_spans(solid)
    assert left == 0
    assert len(uses) == 12
    assert {u.bound.status for u in uses} == {SpanStatus.WITHIN}
    assert max(u.bound.upper_mm for u in uses) < 1e-9


def _opened_cone(by_mm: float) -> ShapeHandle:
    """A cone as a B-spline face; the poles of its apex but for the one of the seam are moved."""
    h = nurbs_convert(ShapeHandle.from_shape(BRepPrimAPI_MakeCone(5.0, 0.0, 9.0).Shape(), "t"))
    for f in h.handle.index.faces:
        s = Geom_BSplineSurface.DownCast(BRep_Tool.Surface(h.handle.index.face(f)))
        n, m = s.NbUPoles(), s.NbVPoles()
        for j in (1, m):
            row = [s.Pole(i, j) for i in range(1, n + 1)]
            if n > 2 and max(row[0].Distance(p) for p in row) < 1e-9:
                for i in range(2, n):
                    s.SetPole(i, j, gp_Pnt(row[0].X() + by_mm, row[0].Y(), row[0].Z()))
    return h.handle


def test_a_collapsed_side_that_has_opened_is_found():
    """The image of an edge without length has to stay at its vertex: no curve tells it."""
    shut = span_summary(*boundary_spans(_opened_cone(0.0)))
    assert span_verdict(shut, 0.1) == "pass"
    assert shut["edge_uses"] == 5  # the rim twice, the seam twice, the apex
    gap = span_summary(*boundary_spans(_opened_cone(0.5)))
    assert span_verdict(gap, 0.1) == "fail"
    assert 0.25 < gap["max_deviation_mm"]["at_least"] < 0.5 + 1e-9


def test_work_left_out_is_never_counted_as_proven():
    uses, left = boundary_spans(_drilled_block(), max_pieces=3)
    s = span_summary(uses, left)
    assert left > 0
    assert span_verdict(s, 1.0) == "inconclusive"
    assert math.isfinite(s["max_deviation_mm"]["at_most"])


def test_the_gap_of_a_solid_is_its_worst_edge_or_unknown():
    h = _drilled_block()
    gap = edge_gap(h)
    uses, _left = boundary_spans(h)
    assert gap == max(u.bound.upper_mm for u in uses)
    assert 0.0 < gap < 1e-3
    assert edge_gap(ShapeHandle.from_shape(BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape(), "t")) < 1e-9
    assert edge_gap(h, max_pieces=3) == math.inf  # not examined to the end: no bound
