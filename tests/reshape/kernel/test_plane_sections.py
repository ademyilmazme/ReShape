"""Plane sections compared with each other and read as curves, and the material ahead of a cut."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.ir.history import Segment, Sketch, SketchPlane
from reshape.kernel import ShapeHandle
from reshape.kernel.cut_reach import gaps, span_along
from reshape.kernel.sections import common, leaning, minus, outlines, section

UP = np.array([0.0, 0.0, 1.0])


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def solid(shape):
    return ShapeHandle.from_shape(shape, "test")


def test_sections_lie_in_one_plane_and_can_be_compared():
    block = solid(BRepAlgoAPI_Cut(box(0, 0, 0, 40, 30, 20), cylinder(20, 15, 10, 5, 11)).Shape())
    low, high = section(block, UP, 5.0), section(block, UP, 15.0)
    assert low.area == pytest.approx(1200.0)
    assert high.area == pytest.approx(1200.0 - 25.0 * math.pi)
    (hole,) = minus(low, high, 0.05).pieces()
    assert hole.area == pytest.approx(25.0 * math.pi)
    assert not minus(high, low, 0.05)
    assert common(low, high, 0.05).area == pytest.approx(high.area)
    assert not common(hole, high, 0.05)
    assert high.pieces()[0].filled().area == pytest.approx(1200.0)
    assert not section(block, UP, 25.0)


def test_what_is_narrower_than_the_noise_is_no_difference():
    a = section(solid(box(0, 0, 0, 40, 30, 20)), UP, 5.0)
    b = section(solid(box(0, 0, 0, 40.03, 30, 20)), UP, 5.0)
    assert minus(b, a, 0.0).area == pytest.approx(0.9)
    assert not minus(b, a, 0.05)


def test_borders_come_as_lines_and_circles_the_outer_one_first():
    holed = BRepAlgoAPI_Cut(box(0, 0, 0, 40, 30, 20), cylinder(20, 15, -1, 5, 22)).Shape()
    outer, inner = outlines(section(solid(holed), UP, 3.0).pieces()[0])
    assert [c.kind for c in outer] == ["line"] * 4
    assert [(c.kind, round(c.radius, 9)) for c in inner] == [("circle", 5.0)]
    assert inner[0].length == pytest.approx(10.0 * math.pi)


def test_a_round_wall_that_is_a_spline_gives_a_circle():
    spline = BRepBuilderAPI_NurbsConvert(cylinder(3, 4, 0, 7, 10)).Shape()
    (border,) = outlines(section(solid(spline), UP, 5.0).pieces()[0])
    assert {c.kind for c in border} == {"circle"}
    for c in border:
        assert c.radius == pytest.approx(7.0, abs=1e-3)
        assert np.linalg.norm(c.center - [3.0, 4.0, 0.0]) < 1e-3


def test_leaning_tells_a_swept_wall_from_a_cone():
    wall = solid(BRepBuilderAPI_NurbsConvert(cylinder(0, 0, 0, 7, 10)).Shape())
    cone = solid(BRepPrimAPI_MakeCone(7.0, 5.0, 10.0).Shape())
    assert min(leaning(wall, k, UP) for k in range(3)) < 1e-9
    steep = math.sin(math.atan(0.2))
    assert sorted(leaning(cone, k, UP) for k in range(3))[0] == pytest.approx(steep, abs=1e-6)


def test_the_material_ahead_of_a_cut():
    """A profile of two flanges, 5 mm each, with 20 mm between them; a circle through the upper."""
    u = solid(BRepAlgoAPI_Cut(box(0, 0, 0, 40, 30, 30), box(5, -1, 5, 40, 32, 20)).Shape())
    assert span_along(u, UP) == pytest.approx((0.0, 30.0))

    def ahead(x, height, distance):
        circle = Segment("circle", center=(x, -15.0), radius=4.0)
        plane = SketchPlane((0.0, 0.0, height), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
        return gaps(u, Sketch(plane, ((circle,),)), -UP, distance, 0.05)

    assert ahead(20.0, 30.0, 5.0) == pytest.approx((math.inf, 20.0))
    assert ahead(20.0, 5.0, 5.0) == pytest.approx((20.0, math.inf))
    assert ahead(20.0, 30.0, 30.0) == (math.inf, math.inf)
    assert ahead(80.0, 20.0, 5.0) == (math.inf, math.inf)  # beside the body
    assert ahead(20.0, 28.0, 1.0) == pytest.approx((0.0, 0.0))  # inside the flange
