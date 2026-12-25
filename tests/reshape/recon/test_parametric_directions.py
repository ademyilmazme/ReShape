"""Solids of prisms in several directions and turned parts with something cut from them."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import ShapeHandle
from reshape.kernel.booleans import boolean
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.history_build import _merged
from reshape.kernel.leftover import leftover
from reshape.kernel.queries import volume
from reshape.kernel.sections import half_section, outlines
from reshape.recon.parametric_check import deviation, rebuilt
from reshape.recon.parametric_cuts import from_the_other_end
from reshape.recon.parametric_directions import in_directions, no_prism
from reshape.recon.parametric_slabs import layered

TOL = 0.1


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def cone(z, r, s, h):
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), r, s, h).Shape()


def solid(shape, *tools, kind=BRepAlgoAPI_Fuse):
    for t in tools:
        shape = _merged(boolean(kind, shape, t))
    return ShapeHandle.from_shape(shape, "test")


def features(body):
    F, E = describe_solid(body)
    found = in_directions(body, F, E, TOL, lambda: False)
    assert found, [f.kind for f in no_prism(body, F, E, TOL)]
    again = rebuilt(found, None, TOL)
    assert deviation(again, body, TOL) == ""
    assert volume(again) == pytest.approx(volume(body), rel=1e-9)
    return found


def test_a_foot_and_an_eye_that_were_extruded_in_two_directions():
    foot = box(0, 0, 0, 40, 20, 5)
    round_foot = solid(foot, cylinder(0, 10, 0, 10, 5)).shape  # rounded at one end, along z
    eye = solid(box(20, 8, 5, 12, 4, 15), cylinder(26, 8, 20, 6, 4, (0, 1, 0))).shape  # along y
    base, add = features(solid(round_foot, eye))
    assert base.params["distance"] == pytest.approx(5.0)
    assert np.abs(base.params["direction"]) == pytest.approx([0, 0, 1])
    assert add.params["operation"] == "add"
    assert np.abs(add.params["direction"]) == pytest.approx([0, 1, 0])
    assert add.params["distance"] == pytest.approx(4.0)
    assert sorted(s.kind for s in add.sketch.loops[0]) == ["arc", "line", "line", "line"]


def test_a_keyway_in_a_chamfered_shaft():
    shaft = solid(cylinder(0, 0, 1, 10, 38), cone(0, 9, 10, 1), cone(39, 10, 9, 1)).shape
    base, key = features(solid(shaft, box(6, -3, 8, 14, 6, 17), kind=BRepAlgoAPI_Cut))
    assert (base.kind, base.params["angle_deg"]) == ("revolve", 360.0)
    assert len(base.sketch.loops[0]) == 6  # the axis, two ends, two chamfers and the shell
    assert key.params["operation"] == "cut"
    assert key.params["direction"] == pytest.approx([-1, 0, 0])
    assert key.params["distance"] == pytest.approx(4.0)  # from the top of the shaft to its floor
    assert key.params["margin"] > 0.2  # along the shaft it would be closed at both ends
    sides = np.array([s.start for s in key.sketch.loops[0]])
    assert sorted(np.ptp(sides, axis=0)) == pytest.approx([6.0, 17.0])


def test_a_slot_through_the_edge_of_a_link_is_cut_from_outside():
    """As a box it could be cut in any of three directions; along one it is open, at both ends."""
    link = solid(box(0, 0, 0, 40, 4, 20), cylinder(0, 0, 10, 10, 4, (0, 1, 0))).shape
    slotted = solid(link, box(30, 1, -1, 5, 2, 30), kind=BRepAlgoAPI_Cut)
    base, slot = features(slotted)
    assert base.params["distance"] == pytest.approx(4.0)
    assert np.abs(slot.params["direction"]) == pytest.approx([0, 0, 1])
    assert slot.params["distance"] == pytest.approx(20.0)
    assert slot.params["through"]
    assert slot.params["margin"] == pytest.approx(0.2)


def test_faces_that_no_prism_has():
    ball = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 12.0).Shape()
    corner = solid(box(0, 0, 0, 10, 10, 10), ball, kind=BRepAlgoAPI_Common)
    F, E = describe_solid(corner)
    assert [f.kind for f in no_prism(corner, F, E, TOL)] == ["sphere"]
    assert in_directions(corner, F, E, TOL, lambda: False) == ()


# -- the parts it is made of -------------------------------------------------------------------
def test_a_turned_cone_that_a_flat_goes_through():
    """The piece cut off has the face of the cone, and no prism has: it is cut from outside."""
    shaft = solid(cylinder(0, 0, 0, 10, 40), cone(40, 10, 8, 2)).shape
    base, flat = features(solid(shaft, box(6, -20, 30, 20, 40, 20), kind=BRepAlgoAPI_Cut))
    assert base.kind == "revolve"
    assert flat.params["distance"] == pytest.approx(12.0)


def test_a_cone_in_two_halves_is_not_cut_through():
    halves = [
        BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(x, 0, 0)),
                             10.0, 6.0, 8.0, math.pi).Shape()
        for x in (1.0, -1.0)
    ]  # fmt: skip
    both = ShapeHandle.from_shape(boolean(BRepAlgoAPI_Fuse, *halves), "test")
    F, E = describe_solid(both)
    assert [f.kind for f in F].count("cone") == 2
    assert no_prism(both, F, E, TOL) == []


def test_a_prism_drawn_on_its_other_end_is_the_same():
    quarter = solid(box(0, 0, 0, 8, 5, 6), cylinder(0, 0, 0, 8, 5, (0, 1, 0)))
    (plan,), _ = layered(quarter, describe_solid(quarter)[0], TOL, lambda: False)
    back = from_the_other_end(plan[0])
    assert np.add(back.params["direction"], plan[0].params["direction"]) == pytest.approx([0] * 3)
    assert deviation(rebuilt((back,), None, TOL), quarter, 1e-6) == ""


def test_what_is_left_over_and_what_is_too_thin():
    a, b = solid(box(0, 0, 0, 30, 10, 10)), solid(box(10, -1, -1, 5, 12, 10.98))
    assert [round(volume(p), 6) for p in leftover(a, b, 0.0)] == [3000.0 - 500.0 + 1.0]
    c = solid(box(10, -1, -1, 5, 12, 12))
    assert [round(volume(p)) for p in leftover(a, c, 0.05)] == [1500, 1000]
    assert leftover(solid(box(0, 0, 0, 30, 10, 10.02)), a, 0.05) == []


def test_a_half_section_begins_at_the_axis():
    body = solid(cylinder(3, 4, 0, 10, 20), cylinder(3, 4, -1, 2, 9), kind=BRepAlgoAPI_Cut)
    foot, up, x = np.array([3.0, 4.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    half = half_section(body, foot, up, x)
    assert half.area == pytest.approx(10.0 * 20.0 - 2.0 * 8.0)
    points = np.vstack([c.points for c in outlines(half)[0]])
    assert points[:, 0].min() == pytest.approx(3.0)
    assert np.ptp(points[:, 1]) < 1e-9


def test_a_boolean_leaves_the_tolerances_of_its_arguments():
    """The two cylinders nearly touch along a line: that intersection is found only roughly."""
    a = cylinder(0, 0, 0, 10, 20)
    b = cylinder(19.9999, 0, 5, 10, 10)

    def largest(shape):
        h = ShapeHandle.from_shape(shape, "test")
        return max(BRep_Tool.Tolerance(h.index.face(k)) for k in h.index.faces)

    before = largest(a), largest(b)
    assert boolean(BRepAlgoAPI_Cut, a, b) is not None
    assert (largest(a), largest(b)) == before
    assert math.isfinite(before[0])
