"""Cuts that end at the round outside of a part, and what stands on a round wall."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeChamfer
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Pnt, gp_Vec
from test_parametric_directions import TOL, box, cone, cylinder, solid

from reshape.ir.history import Segment
from reshape.kernel import ShapeHandle
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.leftover import leftover
from reshape.kernel.queries import volume
from reshape.recon.parametric_check import deviation, rebuilt
from reshape.recon.parametric_directions import in_directions
from reshape.recon.parametric_reach import holding_prisms
from reshape.recon.parametric_turned import to_the_axis


def features(body):
    F, E = describe_solid(body)
    found = in_directions(body, F, E, TOL, lambda: False)
    assert found
    again = rebuilt(found, None, TOL)
    assert deviation(again, body, 1e-4) == ""
    assert volume(again) == pytest.approx(volume(body), rel=1e-7)  # sections are read to 1e-6 mm
    return found


def _shaft():
    """Diameter 30, 80 long, both ends with a chamfer of 1 mm."""
    return solid(cone(0, 14, 15, 1), cylinder(0, 0, 1, 15, 78), cone(79, 15, 14, 1)).shape


def _slot(x, z0, z1, width):
    """A keyway with round ends, open towards +x; its floor at ``x``."""
    h = 0.5 * width
    middle = box(x, -h, z0 + h, 30, width, z1 - z0 - width)
    return solid(middle, *(cylinder(x, 0, z, h, 30, (1, 0, 0)) for z in (z0 + h, z1 - h))).shape


def test_a_keyway_with_round_ends_is_cut_from_outside():
    base, key = features(solid(_shaft(), _slot(11, 25, 55, 8), kind=BRepAlgoAPI_Cut))
    assert base.kind == "revolve"
    assert len(base.sketch.loops[0]) == 6  # the shaft as it was turned, chamfers and all
    p = key.params
    assert p["direction"] == pytest.approx([-1, 0, 0])
    assert key.sketch.plane.origin[0] == pytest.approx(15.0)  # it begins at the top of the shaft
    assert (p["operation"], p["through"]) == ("cut", False)
    assert p["distance"] == pytest.approx(4.0)  # the depth, as a drawing gives it
    assert p["margin"] > 0.0
    assert sorted(s.kind for s in key.sketch.loops[0]) == ["arc", "arc", "line", "line"]
    radii = [s.radius for s in key.sketch.loops[0] if s.kind == "arc"]
    assert radii == pytest.approx([4.0, 4.0], abs=1e-6)


def test_a_flat_across_the_chamfer_is_cut_along_the_shaft():
    base, flat = features(solid(_shaft(), box(12, -20, 50, 9, 40, 40), kind=BRepAlgoAPI_Cut))
    assert base.kind == "revolve"
    p = flat.params
    assert p["direction"] == pytest.approx([0, 0, -1])
    assert p["distance"] == pytest.approx(30.0)
    assert sorted(s.kind for s in flat.sketch.loops[0]) == ["arc", "line"]


def test_the_keyway_of_a_hub_whose_bore_has_chamfers():
    bore = solid(cone(0, 11, 10, 1), cylinder(0, 0, -1, 10, 22), cone(19, 10, 11, 1)).shape
    hub = solid(cylinder(0, 0, 0, 25, 20), bore, kind=BRepAlgoAPI_Cut).shape
    base, key = features(solid(hub, box(0, -3, -1, 12.8, 6, 22), kind=BRepAlgoAPI_Cut))
    assert base.kind == "revolve"
    assert np.abs(key.params["direction"]) == pytest.approx([0, 0, 1])
    assert key.params["through"]


def test_a_branch_begins_at_the_axis_of_the_pipe_it_stands_on():
    pipe = solid(cylinder(0, 0, -40, 15, 80), cylinder(0, 0, 0, 10, 40, (1, 0, 0)))
    base, branch = features(pipe)
    assert base.kind == "revolve"
    p = branch.params
    assert (branch.kind, p["operation"]) == ("extrude", "add")
    assert p["direction"] == pytest.approx([1, 0, 0])
    assert p["distance"] == pytest.approx(40.0)
    assert branch.sketch.plane.origin == pytest.approx((0, 0, 0), abs=1e-9)
    (circle,) = branch.sketch.loops[0]
    assert circle.radius == pytest.approx(10.0)


def test_a_boss_on_a_wall_whose_axis_is_far_begins_a_margin_inside_it():
    """The plate is curved, and there is nothing of it at its axis."""
    ring = solid(cylinder(0, 0, 0, 60, 20), cylinder(0, 0, -1, 55, 22), kind=BRepAlgoAPI_Cut).shape
    base, boss = features(solid(ring, cylinder(57, 0, 10, 5, 9, (1, 0, 0))))
    assert base.kind in ("revolve", "extrude")
    start = boss.sketch.plane.origin[0]
    assert 55.0 < start < math.sqrt(60.0**2 - 5.0**2)
    assert start + boss.params["distance"] == pytest.approx(66.0)


def test_a_rib_leans_on_the_hub():
    """Its inner end is hollow. It is as thick as it looks and begins at its sides, not in them."""
    flange = solid(cylinder(0, 0, 0, 50, 10), cylinder(0, 0, 10, 20, 40)).shape
    outline = BRepBuilderAPI_MakePolygon()
    for x, z in ((10, 10), (45, 10), (45, 14), (18, 48), (10, 48)):
        outline.Add(gp_Pnt(x, -3.0, z))
    outline.Close()
    side = BRepBuilderAPI_MakeFace(outline.Wire()).Face()
    base, rib = features(solid(flange, BRepPrimAPI_MakePrism(side, gp_Vec(0, 6, 0)).Shape()))
    assert base.kind == "revolve"
    assert np.abs(rib.params["direction"]) == pytest.approx([0, 1, 0])
    assert rib.params["distance"] == pytest.approx(6.0)
    assert {s.kind for s in rib.sketch.loops[0]} == {"line"}


def test_a_branch_with_a_flange_is_two_prisms():
    """The branch is a piece of a piece; it may go on into the pipe, which is no part of that."""
    pipe = solid(cylinder(0, 0, -40, 15, 80), cylinder(0, 0, 0, 10, 40, (1, 0, 0))).shape
    base, *more = features(solid(pipe, cylinder(35, 0, 0, 17, 5, (1, 0, 0))))
    assert base.kind == "revolve"
    assert [f.params["operation"] for f in more] == ["add", "add"]
    radii = sorted(f.sketch.loops[0][0].radius for f in more)
    assert radii == pytest.approx([10.0, 17.0])


def test_a_slot_through_the_middle_of_a_turned_part():
    """No section through the axis shows that the blank was solid there."""
    pin = solid(cylinder(0, 0, 0, 12, 50), cylinder(0, 0, 50, 20, 40)).shape
    base, slot = features(solid(pin, box(-6, -30, 62, 12, 60, 40), kind=BRepAlgoAPI_Cut))
    assert (base.kind, len(base.sketch.loops[0])) == ("revolve", 6)
    assert min(u for u, _ in (s.start for s in base.sketch.loops[0])) == pytest.approx(0.0)
    p = slot.params
    assert p["operation"] == "cut"
    assert p["direction"] == pytest.approx([0, 0, -1])  # from its open end
    assert p["distance"] == pytest.approx(28.0)


def test_flats_that_leave_little_of_the_round():
    """Between them the blank shows for five degrees only, where no regular section comes."""
    shaft = _shaft()
    sides = [(11, -20, 9, 40), (-20, -20, 9, 40), (-20, 11, 40, 9), (-20, -20, 40, 9)]
    flats = [box(x, y, 60, a, b, 30) for x, y, a, b in sides]
    base, *cuts = features(solid(shaft, *flats, kind=BRepAlgoAPI_Cut))
    assert (base.kind, len(base.sketch.loops[0])) == ("revolve", 6)
    assert len(cuts) == 4
    assert all(f.params["distance"] == pytest.approx(20.0) for f in cuts)


def test_what_lies_between_an_outline_and_the_axis():
    def outline(*corners):
        ends = [*corners[1:], corners[0]]
        return tuple(Segment("line", a, b) for a, b in zip(corners, ends, strict=True))

    fork = outline((0, 0), (12, 0), (12, 50), (20, 50), (20, 90), (6, 90), (6, 62), (0, 62))
    blank = {(0, 0), (12, 0), (12, 50), (20, 50), (20, 90), (0, 90)}
    assert {s.start for s in to_the_axis(fork)} == blank
    assert {s.start for s in to_the_axis(fork[3:] + fork[:3])} == blank  # wherever it begins
    back = tuple(Segment("line", s.end, s.start) for s in fork[::-1])
    assert {s.start for s in to_the_axis(back)} == blank  # and whichever way it runs
    ring = outline((5, 0), (9, 0), (9, 4), (5, 4))
    assert {s.start for s in to_the_axis(ring)} == {(0, 0), (9, 0), (9, 4), (0, 4)}
    tip = outline((3, 0), (9, 5), (3, 10))  # it has no flat ends: they are drawn to the axis
    filled = to_the_axis(tip)
    assert {s.start for s in filled} == {(0, 0), (3, 0), (9, 5), (3, 10), (0, 10)}
    for loop in (to_the_axis(fork), to_the_axis(back), filled):  # closed
        assert all(a.end == b.start for a, b in zip(loop, loop[1:] + loop[:1], strict=True))


def test_the_chamfers_of_a_plate_are_cut_along_its_edges():
    """The strip that a chamfer took has mitred ends: no face of it looks along it."""
    plate = box(0, 0, 0, 80, 50, 12)
    index = ShapeHandle.from_shape(plate, "plate").index
    edges = [index.edge(e) for e in index.edges]
    make = BRepFilletAPI_MakeChamfer(plate)
    _, E = describe_solid(ShapeHandle.from_shape(plate, "plate"))
    for e in E:
        if np.abs(e.points[:, 2] - 12.0).max() < 1e-9:
            make.Add(2.0, edges[e.index])
    base, *cuts = features(ShapeHandle.from_shape(make.Shape(), "chamfered"))
    assert [f.params["operation"] for f in cuts] == ["cut", "cut"]
    assert len({tuple(np.abs(f.params["direction"]).round(6)) for f in cuts}) == 1
    assert abs(np.dot(cuts[0].params["direction"], base.params["direction"])) < 1e-9


def test_what_no_prism_holds_is_refused():
    """A dimple has a round floor; a prism down to it would take the edge of the shaft along."""
    ball = BRepPrimAPI_MakeSphere(gp_Pnt(18, 0, 40), 6.0).Shape()
    dimpled = solid(_shaft(), ball, kind=BRepAlgoAPI_Cut)
    F, E = describe_solid(dimpled)
    assert in_directions(dimpled, F, E, TOL, lambda: False) == ()


def test_a_prism_that_would_take_more_than_the_piece_is_refused():
    """The slot goes on under a roof that a cut from outside would open."""
    block = box(0, 0, 0, 40, 40, 30)
    hidden = solid(box(5, 10, 5, 30, 20, 5), box(15, 10, 10, 10, 20, 30)).shape  # a tee
    slotted = solid(block, hidden, kind=BRepAlgoAPI_Cut)
    whole = ShapeHandle.from_shape(block, "block")
    (piece,) = leftover(whole, slotted, 1e-3)
    F, E = describe_solid(piece)
    ways = holding_prisms(piece, slotted, F, E, True, TOL, 1e-3, lambda: False)
    assert all(abs(f.params["direction"][1]) == pytest.approx(1.0) for (f,) in ways)
    assert ways  # along the slot it is a prism
