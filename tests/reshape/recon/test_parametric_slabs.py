"""Solids of several prisms along one direction: what is the base, what is added, what is cut and
from where, and which cuts may go through everything."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.ir.history import FeatureHistory, HistoryFeature, Segment, Sketch, SketchPlane
from reshape.kernel import ShapeHandle
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.history_build import _merged, replay
from reshape.kernel.queries import volume
from reshape.recon.parametric import build_history
from reshape.recon.parametric_check import deviation, rebuilt
from reshape.recon.parametric_cuts import cut_margin, with_through_all
from reshape.recon.parametric_slabs import heights_across, layered


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def united(shape, *more):
    for m in more:
        shape = _merged(BRepAlgoAPI_Fuse(shape, m).Shape())
    return shape


def without(shape, *tools):
    for t in tools:
        shape = _merged(BRepAlgoAPI_Cut(shape, t).Shape())
    return shape


def prisms(shape):
    """The first plan for a shape, checked against it."""
    body = ShapeHandle.from_shape(shape, "test")
    plans, why = layered(body, describe_solid(body)[0], 0.1, lambda: False)
    assert plans, why
    again = rebuilt(plans[0], None, 0.1)
    assert deviation(again, body, 0.1) == ""
    assert volume(again) == pytest.approx(volume(body), rel=1e-9)
    return plans[0]


@pytest.mark.parametrize(("low", "high"), [(0.0, 1.6), (1.6, 0.0)])
def test_a_level_is_where_its_largest_face_is(low, high):
    """Copper pads of 0.035 mm are nothing at a tolerance of 0.1; the board stays 1.6 mm thick."""
    side = 1.0 if high > low else -1.0
    board = united(box(0, 0, 0, 80, 40, 1.6),
                   *(box(x, 10, 1.6 if side > 0 else -0.035, 10, 10, 0.035) for x in (10, 50)))
    F = describe_solid(ShapeHandle.from_shape(board, "board"))[0]
    caps = [f for f in F if f.kind == "plane" and abs(f.frame["z"][2]) > 0.9]
    assert heights_across(caps, np.array([0.0, 0.0, 1.0]), 0.1) == pytest.approx((0.0, 1.6))


def short(f):
    """Operation, direction along z, where it begins, how far it goes, segments per loop."""
    p, sk = f.params, f.sketch
    return (p.get("operation", "new"), round(p["direction"][2]), round(sk.plane.origin[2], 9),
            round(p["distance"], 9), [len(loop) for loop in sk.loops])  # fmt: skip


def test_bosses_stand_on_the_plate():
    """The plate is the base, not a block around everything with the air cut from it."""
    plate = box(0, 0, 0, 60, 40, 10)
    base, *bosses = prisms(united(plate, box(10, 10, 10, 20, 20, 15), cylinder(45, 20, -6, 6, 6)))
    assert short(base) == ("new", 1, 0.0, 10.0, [4])
    assert sorted(map(short, bosses)) == [("add", -1, 0.0, 6.0, [1]), ("add", 1, 10.0, 15.0, [4])]


def test_a_flange_around_a_post_is_drawn_by_its_outline():
    base, flange = prisms(united(cylinder(0, 0, -7, 8, 24), cylinder(0, 0, 0, 30, 10)))
    assert short(base) == ("new", 1, -7.0, 24.0, [1])
    assert short(flange) == ("add", 1, 0.0, 10.0, [1])
    assert flange.sketch.loops[0][0].radius == pytest.approx(30.0)


def test_a_cut_begins_on_its_open_side():
    """In a disc: a slot from below, a square from top to bottom and a chamber inside."""
    slot, square = box(-30, 5, 0, 20, 8, 4), box(10, 10, 0, 10, 10, 30)
    chamber = box(-20, -20, 10, 30, 10, 8)
    disc = without(cylinder(0, 0, 0, 40, 30), slot, square, chamber)
    base, *cuts = prisms(disc)
    assert short(base) == ("new", 1, 0.0, 30.0, [1, 4])  # the square belongs to the outline
    (one, two) = sorted(cuts, key=lambda f: f.params["distance"])
    assert short(one) == ("cut", 1, 0.0, 4.0, [4])
    assert not one.params["through"]
    assert one.params["margin"] == pytest.approx(0.05 * 8.0)
    assert short(two)[0] == "cut"
    assert short(two)[3] == 8.0
    assert two.params["margin"] == 0.0


def test_a_margin_goes_no_farther_than_halfway_to_the_next_material():
    """A round pocket under a lid that is 0.3 mm above it."""
    foot = without(cylinder(0, 0, 0, 40, 10), cylinder(25, 0, 6, 5, 4))
    spool = united(foot, cylinder(0, 0, 10, 10, 0.3), cylinder(0, 0, 10.3, 40, 5))
    pocket = next(f for f in prisms(spool) if f.kind == "hole")
    assert pocket.params["margin"] == pytest.approx(0.15)
    assert pocket.params["direction"] == [0.0, 0.0, -1.0]
    assert (pocket.params["depth"], pocket.params["through"]) == (pytest.approx(4.0), False)
    assert cut_margin(100.0, math.inf) == 5.0
    assert cut_margin(1.0, math.inf) == 0.2


def test_what_leans_is_no_prism():
    tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 1, 1)), 5.0, 60.0).Shape()
    body = ShapeHandle.from_shape(without(box(0, 0, 0, 30, 30, 30), tool), "test")
    plans, why = layered(body, describe_solid(body)[0], 0.1, lambda: False)
    assert plans == []
    assert "neither across nor along the direction: 1 (cylinder)" in why


def test_a_history_of_prisms_with_a_hole_is_verified():
    shape = without(united(box(0, 0, 0, 60, 40, 10), box(0, 0, 10, 10, 40, 30)),
                    cylinder(40, 20, -1, 5, 20))  # fmt: skip
    shape = united(shape, box(10, 15, 10, 8, 10, 5))  # so that it is no L profile along y
    h = build_history(ShapeHandle.from_shape(shape, "test"), tolerance_mm=0.1).history
    assert h.verified
    assert [f.kind for f in h.features] == ["extrude", "extrude", "hole"]
    assert h.features[-1].params["through_all"] is True
    assert set(h.verification["volumes_mm3"]) == {"F1", "F2", "F3"}


# -- through all -------------------------------------------------------------------------------
def hole(name, x, y, entry, depth):
    return HistoryFeature(name, "hole", {
        "diameter": 8.0, "depth": depth, "through": True, "entry": [x, y, entry],
        "direction": [0.0, 0.0, -1.0], "margin": 0.4, "through_all": False})  # fmt: skip


def measured(*features):
    """``through_all`` of the holes of a history on a U profile: flanges at 0..5 and 25..30."""
    u = ShapeHandle.from_shape(without(box(0, 0, 0, 40, 30, 30), box(5, -1, 5, 40, 32, 20)), "u")
    all_of = (HistoryFeature("F1", "imported_body", {}), *features)
    steps: dict[str, ShapeHandle] = {}
    replay(FeatureHistory(all_of, "imported", {}), {"F1": u}, steps=steps)
    marked = with_through_all(all_of, steps, 0.05)
    return [f.params["through_all"] for f in marked if f.kind == "hole"]


def test_through_all_means_nothing_else_in_the_way():
    upper, lower = hole("F2", 20, 15, 30.0, 5.0), hole("F3", 20, 15, 5.0, 5.0)
    assert measured(upper) == [False]  # the other flange is behind it
    assert measured(upper, lower) == [False, True]  # by the second the first is open
    assert measured(hole("F2", 20, 15, 30.0, 30.0)) == [True]


def test_through_all_holds_for_every_hole_of_a_pattern():
    """Two holes about (5, 15): the seed at x = 25 in the upper flange has the lower one behind
    it, and so has no copy; at x = 2 it goes through the web, its copy (x = 8) does not."""
    turn = {"count": 2, "angle_step_deg": 180.0, "axis_direction": [0.0, 0.0, 1.0]}
    web = hole("F2", 2, 15, 30.0, 30.0)
    slim = HistoryFeature("F2", "hole", web.params | {"diameter": 2.0})
    assert measured(slim) == [True]
    copy = HistoryFeature("F3", "pattern_circular",
                          turn | {"seed": "F2", "axis_point": [5.0, 15.0, 0.0]})  # fmt: skip
    short_one = HistoryFeature("F2", "hole", slim.params | {"depth": 5.0, "entry": [8, 15, 30.0]})
    assert measured(slim, copy) == [True]
    assert measured(short_one, copy) == [False]


def test_through_all_ends_where_something_is_added_later():
    """A bar across the U is put under the hole after it was made."""
    corners = [(15.0, 0.0), (25.0, 0.0), (25.0, -30.0), (15.0, -30.0)]
    sides = tuple(Segment("line", a, b)
                  for a, b in zip(corners, corners[1:] + corners[:1], strict=True))  # fmt: skip
    plane = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    down = {"direction": [0.0, 0.0, -1.0], "distance": 4.0, "operation": "add"}
    bar = HistoryFeature("F3", "extrude", down, Sketch(plane, (sides,)))
    whole = hole("F2", 20, 15, 30.0, 30.0)
    assert measured(whole) == [True]
    assert measured(whole, bar) == [False]
