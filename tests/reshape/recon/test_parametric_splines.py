"""Borders of sections as sketch loops, and extrusions whose walls are freeform."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Vec

from reshape.ir.history import FeatureHistory, HistoryFeature
from reshape.kernel import ShapeHandle
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.queries import volume
from reshape.kernel.sections import SectionCurve
from reshape.recon.parametric_check import deviation, rebuilt
from reshape.recon.parametric_frame import Frame
from reshape.recon.parametric_loops import loop_of
from reshape.recon.parametric_slabs import layered

TOL = 0.1
FLAT = Frame.at(np.array([0.0, 0.0, 1.0]))


def ellipse(a, b, *ends):
    """The edge of an ellipse about the origin with its long axis along x."""
    curve = gp_Elips(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), a, b)
    return BRepBuilderAPI_MakeEdge(curve, *ends).Edge()


def line(p, q):
    return BRepBuilderAPI_MakeEdge(gp_Pnt(*p, 0.0), gp_Pnt(*q, 0.0)).Edge()


def swept(height, *edges):
    wire = BRepBuilderAPI_MakeWire()
    for e in edges:
        wire.Add(e)
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, float(height))).Shape()
    return ShapeHandle.from_shape(solid, "test")


def recognised(body):
    plans, why = layered(body, describe_solid(body)[0], TOL, lambda: False)
    assert plans, why
    (f,) = plans[0]
    again = rebuilt(plans[0], None, TOL)
    assert deviation(again, body, TOL) == ""
    assert volume(again) == pytest.approx(volume(body), rel=1e-3)
    return f


def check_spline(s, degree=3):
    """Clamped, its ends on the first and last pole, as many knots as the poles ask for."""
    assert s.kind == "spline"
    assert (s.start, s.end) == (s.poles[0], s.poles[-1])
    assert s.multiplicities[0] == s.multiplicities[-1] == s.degree + 1 == degree + 1
    assert sum(s.multiplicities) == len(s.poles) + s.degree + 1
    assert len(s.knots) == len(s.multiplicities)
    assert all(b > a for a, b in zip(s.knots, s.knots[1:], strict=False))
    assert 0.0 <= s.deviation_mm <= 0.1 * TOL


def test_a_closed_smooth_wall_is_two_splines_that_go_on_into_each_other():
    f = recognised(swept(12, ellipse(20.0, 7.0)))
    assert f.params["distance"] == pytest.approx(12.0)
    ((one, two),) = f.sketch.loops
    check_spline(one)
    check_spline(two)
    assert (one.end, two.end) == (two.start, one.start)
    assert abs(one.start[0]) == pytest.approx(20.0, abs=0.01)  # the ends of the long axis
    assert abs(two.start[0]) == pytest.approx(20.0, abs=0.01)
    before, after = np.subtract(one.poles[-1], one.poles[-2]), np.subtract(*two.poles[1::-1])
    cosine = before @ after / np.linalg.norm(before) / np.linalg.norm(after)
    assert cosine > math.cos(math.radians(0.01))
    assert len(one.poles) + len(two.poles) < 40


def test_splines_end_at_kinks_and_lines_stay_lines():
    """Two quarters of an ellipse that meet at right angles, closed by two lines."""
    right = ellipse(20.0, 10.0, 0.0, 0.5 * math.pi)
    f = recognised(swept(5, right, line((0, 10), (0, 0)), line((0, 0), (20, 0))))
    (loop,) = f.sketch.loops
    assert sorted(s.kind for s in loop) == ["line", "line", "spline"]
    check_spline(next(s for s in loop if s.kind == "spline"))
    for a, b in zip(loop, loop[1:] + loop[:1], strict=True):
        assert a.end == b.start


def test_a_spline_profile_survives_the_file():
    f = recognised(swept(5, ellipse(20.0, 7.0)))
    h = FeatureHistory((HistoryFeature("F1", f.kind, f.params, f.sketch),), "extrude", {})
    assert FeatureHistory.from_json(h.to_json()).features == h.features


# -- borders as loops --------------------------------------------------------------------------
def straight(*points):
    p = [np.array([*q, 0.0]) for q in points]
    return [SectionCurve("line", np.linspace(a, b, 9), float(np.linalg.norm(b - a)))
            for a, b in zip(p, p[1:], strict=False)]  # fmt: skip


def test_a_split_side_is_one_line_wherever_the_border_begins():
    border = straight((5, 0), (10, 0), (10, 8), (0, 8), (0, 0), (5, 0.01))
    loop = loop_of(border, FLAT, TOL)
    assert [s.kind for s in loop] == ["line"] * 4
    assert loop[0].start == pytest.approx((0.0, 0.0), abs=0.01)


def test_a_curve_with_a_kink_is_two_splines():
    x = np.linspace(-20.0, 20.0, 201)
    for slope, kinds in ((0.0, ["spline"]), (0.5, ["spline", "spline"])):
        y = 0.01 * x * np.abs(x) + slope * np.maximum(x, 0.0)  # it may leave the origin at an angle
        curve = SectionCurve("other", np.stack([x, y, 0.0 * x], axis=1), 42.0)
        sides = straight((20, y[-1]), (20, -30), (-20, -30), (-20, y[0]))
        loop = loop_of([curve, *sides], FLAT, TOL)
        assert [s.kind for s in loop] == [*kinds, "line", "line", "line"]
        assert loop[0].end == pytest.approx((0.0, 0.0) if slope else (20.0, y[-1]), abs=1e-9)


def test_a_line_alone_is_no_border():
    with pytest.raises(ValueError, match="single line"):
        loop_of(straight((0, 0), (10, 0), (0, 0)), FLAT, TOL)
