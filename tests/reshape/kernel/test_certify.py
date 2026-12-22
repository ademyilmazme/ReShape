"""Every edge of a shape against its faces over its complete length (report 39)."""

from __future__ import annotations

import math

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import ShapeHandle
from reshape.kernel.certify import boundary_spans, span_summary, span_verdict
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


def test_work_left_out_is_never_counted_as_proven():
    uses, left = boundary_spans(_drilled_block(), max_pieces=3)
    s = span_summary(uses, left)
    assert left > 0
    assert span_verdict(s, 1.0) == "inconclusive"
    assert math.isfinite(s["max_deviation_mm"]["at_most"])
