"""Whole parts of prisms in several directions, as a designer would draw them: how many features
their histories have, and which. Each was found wrong, or not at all, in a review."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeHalfSpace,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt, gp_Vec
from test_parametric_directions import TOL, box, cone, cylinder, solid

from reshape.kernel import ShapeHandle
from reshape.kernel.booleans import boolean
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.guard import watched
from reshape.kernel.queries import volume
from reshape.recon import parametric_directions as module
from reshape.recon.parametric import build_history
from reshape.recon.parametric_check import deviation, rebuilt
from reshape.recon.parametric_directions import in_directions, no_prism


def features(body):
    F, E = describe_solid(body)
    found = in_directions(body, F, E, TOL, lambda: False)
    assert found, [f.kind for f in no_prism(body, F, E, TOL)]
    again = rebuilt(found, None, TOL)
    assert deviation(again, body, 1e-4) == ""
    assert volume(again) == pytest.approx(volume(body), rel=1e-7)
    return found


def named(found):
    """How each feature is made: its kind, and what it does."""
    return [(f.kind, f.params.get("operation", "new")) for f in found]


def hexagon(width, z, height, turn=0.0):
    """A hexagonal prism, ``width`` across its flats."""
    outline = BRepBuilderAPI_MakePolygon()
    for k in range(6):
        a, r = math.radians(60.0 * k + turn), width / math.sqrt(3.0)
        outline.Add(gp_Pnt(r * math.cos(a), r * math.sin(a), z))
    outline.Close()
    face = BRepBuilderAPI_MakeFace(outline.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape()


def test_a_screw_with_a_chamfered_head_that_is_turned_by_an_odd_angle():
    """No section through its axis at a regular angle goes through a corner of the head."""
    head = boolean(BRepAlgoAPI_Common, hexagon(17.0, 40, 7, 7.3), cone(40, 15.8, 8.8, 7))
    bolt, _, *more = features(solid(cylinder(0, 0, 0, 5, 40), head))
    assert (bolt.kind, len(more)) in (("extrude", 1), ("revolve", 0))
    blanks = [f for f in (bolt, *more) if f.kind == "revolve"]
    assert len(blanks) == 1  # the chamfer is one turned cut, or the blank has it


def test_a_socket_with_a_countersink_and_a_drill_point():
    """It is one hexagon and two turned cuts, not a round bore of a wrong size and six corners."""
    blank = solid(cylinder(0, 0, 0, 6.5, 8), cylinder(0, 0, -20, 4, 20)).shape
    socket = solid(hexagon(6.0, 4, 5, 11.0), cone(7.5, 3.0, 4.0, 1.0), cone(3, 0.0, 3.0, 1)).shape
    found = features(solid(blank, socket, kind=BRepAlgoAPI_Cut))
    assert named(found)[0] == ("revolve", "new")
    assert [f.kind for f in found[1:]].count("extrude") == 1
    (cut,) = [f for f in found if f.kind == "extrude"]
    assert len(cut.sketch.loops[0]) == 6
    sides = [math.dist(s.start, s.end) for s in cut.sketch.loops[0]]
    assert sides == pytest.approx([6.0 / math.sqrt(3.0)] * 6, abs=1e-5)


def test_a_clevis_is_a_blank_and_a_slot():
    """The bore through its lugs is taken off before. The slot goes on beyond the round of the head
    for the prism of its profile, and a point in the middle of that did not tell."""
    head = solid(cylinder(0, 0, 0, 10, 40), cylinder(0, 0, 40, 20, 45)).shape
    found = features(solid(head, box(-7, -30, 55, 14, 60, 60), kind=BRepAlgoAPI_Cut))
    assert named(found) == [("revolve", "new"), ("extrude", "cut")]


@pytest.mark.parametrize("angle", [0.0, 22.0])
def test_a_fork_with_a_round_end_however_it_is_turned(angle):
    ball = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 20.0).Shape()
    turned = [solid(ball, cylinder(0, 0, -60, 12, 60)).shape]
    a = math.radians(angle)
    plane = gp_Dir(-math.sin(a), math.cos(a), 0)
    for side in (1.0, -1.0):
        at = gp_Pnt(*(side * 10.0 * c for c in plane.Coord()))
        cheek = BRepBuilderAPI_MakeFace(gp_Pln(at, plane), -90, 90, -90, 90).Face()
        far = gp_Pnt(*(side * 11.0 * c for c in plane.Coord()))
        turned.append(BRepPrimAPI_MakeHalfSpace(cheek, far).Solid())
    slot = solid(box(-40, -40, -4, 80, 80, 90), *turned[1:], kind=BRepAlgoAPI_Cut).shape
    found = features(solid(turned[0], slot, kind=BRepAlgoAPI_Cut))
    assert named(found) == [("revolve", "new"), ("extrude", "cut")]


def test_a_pin_that_was_left_on_the_floor_of_a_window():
    """No one prism is what was cut, as the pin is shorter than the window is deep. It is a window
    with an island in its sketch, and a round cut that shortens the pin."""
    bar = solid(cylinder(0, 0, 0, 40, 100), box(30, -20, 20, 50, 40, 60), kind=BRepAlgoAPI_Cut)
    found = features(solid(bar.shape, cylinder(29, 0, 50, 1.5, 6, (1, 0, 0))))
    assert found[0].kind == "revolve"
    assert all(f.kind == "hole" or f.params["operation"] == "cut" for f in found[1:])
    assert len(found) <= 4


def test_a_block_with_bosses_in_the_middle_of_three_sides():
    """The sections through the middle of a boss are no sections of the block."""
    block, pins = box(0, 0, 0, 60, 40, 30), []
    for at, d in (((60, 20, 15), (1, 0, 0)), ((30, 40, 15), (0, 1, 0)), ((30, 20, 30), (0, 0, 1))):
        pins.append(cylinder(*at, 6, 12, d))
    found = features(solid(block, *pins))
    assert named(found) == [("extrude", "new")] + [("extrude", "add")] * 3
    assert all(f.params["distance"] == pytest.approx(12.0) for f in found[1:])


def test_two_equal_cylinders_that_cross():
    found = features(solid(cylinder(0, 0, -40, 12, 80), cylinder(-40, 0, 0, 12, 80, (1, 0, 0))))
    assert len(found) in (2, 3)
    assert all(f.params.get("operation", "new") != "cut" for f in found)


def test_the_strip_that_two_flats_leave_of_a_chamfer_may_be_a_plane():
    """A mesh gives such a strip any surface that fits it."""
    shaft = solid(cylinder(0, 0, 0, 15, 49), cone(49, 15, 14, 1)).shape
    flats = [box(0.7, -20, 30, 40, 40, 40), box(-40.7, -20, 30, 40, 40, 40)]
    keel = solid(shaft, *flats, kind=BRepAlgoAPI_Cut).shape
    n = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
    middle = np.array([0.0, 14.5, 49.5]) - 0.01 * n
    plane = gp_Pln(gp_Pnt(*middle), gp_Dir(*n))
    face = BRepBuilderAPI_MakeFace(plane, -90, 90, -90, 90).Face()
    above = BRepPrimAPI_MakeHalfSpace(face, gp_Pnt(*(middle + n))).Solid()
    body = ShapeHandle.from_shape(boolean(BRepAlgoAPI_Cut, keel, above), "keel")
    F, E = describe_solid(body)
    assert any(f.kind == "plane" and abs(f.normal @ n) > 0.999 for f in F)
    assert no_prism(body, F, E, TOL) == []


def test_a_turned_blank_with_two_flats():
    """As two prisms, the second with two flat sides, and a turned chamfer it is as long, and has
    the diameter twice."""
    shaft = solid(cylinder(0, 0, 0, 15, 49), cone(49, 15, 14, 1)).shape
    flats = [box(12, -20, 35, 20, 40, 20), box(-32, -20, 35, 20, 40, 20)]
    found = features(solid(shaft, *flats, kind=BRepAlgoAPI_Cut))
    assert named(found) == [("revolve", "new")] + [("extrude", "cut")] * 2


def test_a_shaft_with_a_slot_in_its_end():
    """While its bases were looked for, the shaft itself was changed (see ``_merged``)."""
    steps = [cylinder(0, 0, 1, 20, 29), cylinder(0, 0, 30, 25, 25), cylinder(0, 0, 55, 10, 13.5)]
    shaft = solid(cone(0, 19, 20, 1), *steps, cone(68.5, 10, 8.5, 1.5)).shape
    body = solid(shaft, box(-2, -60, 60, 4, 120, 20), kind=BRepAlgoAPI_Cut)
    before = volume(body)
    assert named(features(body)) == [("revolve", "new"), ("extrude", "cut")]
    assert volume(body) == pytest.approx(before, rel=1e-12)


def test_an_eccentric_is_a_disc_on_a_shaft():
    """A blank turned about the axis of the shaft has a crescent too much and one too little."""
    shaft = solid(cylinder(0, 0, 0, 12, 85), cylinder(5, 0, 30, 20, 15)).shape
    found = features(solid(shaft, box(8.5, -2.5, 52, 10, 5, 26), kind=BRepAlgoAPI_Cut))
    disc = [f for f in found if f.params.get("operation") == "add"]
    assert len(found) == 3
    assert [s.radius for f in disc for s in f.sketch.loops[0]] == [pytest.approx(20.0)]


def test_joined_solids_that_share_a_wall():
    """A plate with a lug whose cheek is flush with the edge of the plate."""
    plate = solid(box(0, 0, 0, 80, 40, 8), box(0, 32, 8, 30, 8, 25)).shape
    eye = cylinder(15, 32, 33, 15, 8, (0, 1, 0))
    found = features(solid(BRepAlgoAPI_Fuse(plate, eye).Shape()))
    assert named(found) == [("extrude", "new"), ("extrude", "add")]


def test_a_small_boss_on_a_flat_of_a_shaft():
    """Turned, with a flat that spares the boss. A history that is roughly right had been taken
    for the end of the search, and this shaft for five prisms."""
    shaft = solid(cylinder(0, 0, 0, 30, 60), cylinder(0, 0, 60, 20, 50)).shape
    flat = solid(shaft, box(25, -50, 15, 50, 100, 30), kind=BRepAlgoAPI_Cut).shape
    blank, *cuts = features(solid(flat, cylinder(24, 0, 30, 4, 4, (1, 0, 0))))
    assert blank.kind == "revolve"
    assert len(cuts) == 2
    assert all(f.kind == "hole" or f.params["operation"] == "cut" for f in cuts)


def test_half_a_ring_was_not_turned():
    """The saddle of a pipe clamp, with a slot in each foot: a turned ring would lose half of it
    again."""
    back = solid(cylinder(0, 0, 0, 20, 20, (0, 1, 0)), box(-40, 0, 0, 80, 20, 4)).shape
    under = box(-100, -1, -50, 200, 40, 50), cylinder(0, -1, 0, 16, 40, (0, 1, 0))
    slots = [solid(box(x - 2.5, 7, -1, 5, 6, 10), cylinder(x, 7, -1, 2.5, 10),
                   cylinder(x, 13, -1, 2.5, 10)).shape for x in (-31, 31)]  # fmt: skip
    found = features(solid(back, *under, *slots, kind=BRepAlgoAPI_Cut))
    assert named(found) == [("extrude", "new")] + [("extrude", "cut")] * 2


def test_a_bent_pipe_is_refused_at_once_and_a_groove_is_not():
    """Nothing here makes the bend of an elbow. Where most of the pipe is bent it was taken for a
    turned part, and the search for that took all of its time."""

    def pipe(r):
        about = gp_Ax2(gp_Pnt(40, 0, 0), gp_Dir(0, -1, 0), gp_Dir(-1, 0, 0))
        bend = BRepPrimAPI_MakeTorus(about, 40, r, 0.5 * math.pi).Shape()
        return solid(cylinder(0, 0, -20, r, 20), bend, cylinder(40, 0, 40, r, 20, (1, 0, 0))).shape

    elbow = solid(pipe(12), pipe(9), kind=BRepAlgoAPI_Cut)
    assert [f.kind for f in no_prism(elbow, *describe_solid(elbow), TOL)] == ["torus"] * 2
    ring = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 15), gp_Dir(0, 0, 1)), 12, 2).Shape()
    shaft = solid(cylinder(0, 0, 0, 12, 40), ring, box(9, -20, -1, 9, 40, 60), kind=BRepAlgoAPI_Cut)
    assert not no_prism(shaft, *describe_solid(shaft), TOL)


def test_the_chamfers_of_a_nut():
    """Six small patches of a cone about the direction of the hexagon belong to no prism."""
    both = solid(cone(0, 8.8, 14.6, 5), cone(5, 14.6, 8.8, 5)).shape
    nut = boolean(BRepAlgoAPI_Common, hexagon(17.0, 0, 10, 7.3), both)
    found = features(ShapeHandle.from_shape(nut, "nut"))
    assert named(found) == [("extrude", "new")] + [("revolve", "cut")] * 2


def test_a_boss_that_stands_aslant_on_a_plate():
    """It leaves two pieces, above the plate and below, and is one feature, not two."""
    q = math.sqrt(0.5)
    found = features(solid(box(-40, -25, 0, 80, 50, 12), cylinder(0, 0, 6, 10, 34, (q, 0, q))))
    assert named(found) == [("extrude", "new"), ("extrude", "add")]
    assert found[1].params["distance"] == pytest.approx(34.0)


def test_a_slot_between_two_flats():
    """What is cut hangs together, and may as well be a cut of ten sides as deep as the slot, with
    the other half of each flat below it."""
    shaft = solid(cylinder(0, 0, 0, 8, 23.5), cone(23.5, 8, 6.5, 1.5)).shape
    slot = box(-20, -2, 15, 40, 4, 20)
    flats = [box(x, -20, -1, 13.6, 40, 40) for x in (6.4, -20)]
    blank, *cuts = features(solid(shaft, slot, *flats, kind=BRepAlgoAPI_Cut))
    assert blank.kind == "revolve"
    assert len(cuts) == 3
    lengths = sorted(f.params["distance"] for f in cuts if len(f.sketch.loops[0]) != 4)
    assert lengths == pytest.approx([25.0, 25.0])  # both flats, each from end to end


# -- turned parts that prisms along their axis make as well ----------------------------------
def whole(body):
    found = build_history(body, tolerance_mm=TOL)
    assert found.history.verification["distance_mm"] < 1e-6
    return found.history.features


def test_a_clevis_with_the_hole_of_its_pin():
    """Its hole is taken off first. A bar turned down by a ring, and slotted, makes the rest."""
    head = solid(cylinder(0, 0, 0, 12, 50), cylinder(0, 0, 50, 20, 40)).shape
    pin = cylinder(-30, 0, 78, 5, 60, (1, 0, 0))
    part = solid(head, box(-6, -30, 62, 12, 60, 60), pin, kind=BRepAlgoAPI_Cut)
    assert [f.kind for f in whole(part)] == ["revolve", "extrude", "hole"]


def test_the_keyway_of_a_hub_is_one_cut():
    """Not a corner in the bore of the hub, and the same one in that of its flange."""
    hub = solid(cylinder(0, 0, 0, 40, 10), cylinder(0, 0, 10, 20, 30)).shape
    tools = cylinder(0, 0, -1, 10, 50), box(-3, 0, -1, 6, 12.8, 50)
    blank, key = whole(solid(hub, *tools, kind=BRepAlgoAPI_Cut))
    assert blank.kind == "revolve"
    assert key.params["operation"] == "cut"


def test_prisms_stay_where_a_blank_is_no_simpler():
    """A round boss on a plate, and a bar with a groove across its end: that is no turned part, and
    this one is as easy to change as it is."""
    boss = whole(solid(box(-30, -20, 0, 60, 40, 10), cylinder(0, 0, 10, 15, 20)))
    assert [f.kind for f in boss] == ["extrude"] * 2
    bar = solid(cylinder(0, 0, 0, 20, 80), box(-3, -30, 70, 6, 60, 20), kind=BRepAlgoAPI_Cut)
    assert [f.kind for f in whole(bar)] == ["extrude"] * 2


# -- the search ------------------------------------------------------------------------------
def test_which_of_two_histories_is_easier_to_change():
    """The features, does it begin with a turned blank, are all others cut, and the volume that is
    added and cut, or the sides."""
    w = module._Weight
    ribs, room_between = w(5, True, False, 0.03), w(5, True, True, 0.39)
    assert ribs.beats(room_between)  # and the thickness of a rib is a number
    assert not room_between.beats(ribs)
    joined, two_flats = w(3, False, False, 12.0), w(4, True, True, 0.05)
    assert two_flats.beats(joined)
    assert not joined.beats(two_flats)
    disc_on_a_shaft, crescents = w(3, False, False, 9.0), w(4, True, False, 0.1)
    assert disc_on_a_shaft.beats(crescents)
    assert not crescents.beats(disc_on_a_shaft)
    slot_and_flats, ten_sides = w(3, False, False, 8.0), w(3, False, False, 14.0)  # of a piece
    assert slot_and_flats.beats(ten_sides)


def _with_two_lugs():
    lugs = [box(x, 0, 10, 8, 40, 25) for x in (0, 52)]
    return solid(box(0, 0, 0, 60, 40, 10), *lugs, cylinder(30, 40, 5, 4, 15, (0, 1, 0)))


def test_a_base_whose_share_of_the_time_was_too_small_gets_the_rest(monkeypatch):
    """Of a manifold block nothing was found: each of its bases needed more than its share."""
    monkeypatch.setattr(module, "START_SHARE", 1e-9)
    assert named(features(_with_two_lugs())) == [("extrude", "new")] + [("extrude", "add")]


def test_each_base_has_a_name_of_its_own():
    """The name says which call ended the process, and is left out in the next one."""
    called = []
    with watched(lambda name: called.append(name) or True):
        features(_with_two_lugs())
    bases = [name for name in called if name.startswith("base ")]
    assert len(bases) > 3
    assert len(set(bases)) == len(bases)
