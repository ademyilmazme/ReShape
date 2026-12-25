"""A cut begins a margin before the part, but does not reach into what else the part has there."""

from __future__ import annotations

import math

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.ir.history import HistoryFeature
from reshape.kernel import ShapeHandle
from reshape.recon.parametric import build_history
from reshape.recon.parametric_cuts import with_clear_margins

TOL = 0.1


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def fused(shape, *tools):
    for t in tools:
        shape = BRepAlgoAPI_Fuse(shape, t).Shape()
    return shape


def without(shape, *tools):
    for t in tools:
        shape = BRepAlgoAPI_Cut(shape, t).Shape()
    return ShapeHandle.from_shape(shape, "part")


def exactly(part, off=1e-9):
    """The history of ``part``; its solid has not a face more or less, and is where it was."""
    found = build_history(part, tolerance_mm=TOL)
    assert found.history.verification["distance_mm"] < off
    assert len(found.solid.index.faces) == len(part.index.faces)
    return found.history


@pytest.mark.parametrize(("gap", "diameter"), [(0.25, 6.0), (1.0, 21.0), (1.2, 25.0)])
def test_a_hole_in_one_half_of_a_clamp_spares_the_other(gap, diameter):
    """The margin of 5 % was wider than the slit: it left a round mark 0.05 mm deep."""
    slit, hole = box(20, -1, 8, 100, 52, gap), cylinder(60, 25, -1, 0.5 * diameter, 9 + 0.5 * gap)
    h = exactly(without(box(0, 0, 0, 90, 50, 16 + gap), slit, hole))
    (f,) = [f for f in h.features if f.kind == "hole"]
    assert f.params["depth"] == pytest.approx(8.0)
    assert f.params["through"]
    assert f.params["margin"] == pytest.approx(0.5 * gap)


def test_a_pocket_spares_the_roof_above_it():
    gap = 1.95
    slit = box(20, -1, 30, 100, 62, gap)
    exactly(without(box(0, 0, 0, 90, 60, 40), slit, box(35, 15, 10, 30, 25, 20 + 0.5 * gap)))


def _pattern_below(bridge_at):
    """A plate with four holes on a circle, and a bridge 0.3 mm above one of them."""
    plate = box(-40, -40, 0, 80, 80, 6)
    holes = [cylinder(25 * math.cos(a), 25 * math.sin(a), -1, 5, 8)
             for a in (math.radians(90 * k) for k in range(4))]  # fmt: skip
    x, y = bridge_at
    bridge = box(x - 6, y - 6, 6.3, 12, 12, 2)
    return ShapeHandle.from_shape(
        BRepAlgoAPI_Fuse(without(plate, *holes).shape, bridge).Shape(), "plate and bridge")


@pytest.mark.parametrize("bridge_at", [(25.0, 0.0), (-25.0, 0.0)])
def test_the_margin_of_a_pattern_suits_every_copy(bridge_at):
    way = {"direction": [0.0, 0.0, -1.0], "through": True, "through_all": False}
    hole = HistoryFeature("F2", "hole", {"diameter": 10.0, "depth": 6.0, "margin": 0.5,
                                         "entry": [25.0, 0.0, 6.0], **way})  # fmt: skip
    turned = {"seed": "F2", "count": 4, "angle_step_deg": 90.0,
              "axis_point": [0.0, 0.0, 0.0], "axis_direction": [0.0, 0.0, 1.0]}  # fmt: skip
    pattern = HistoryFeature("F3", "pattern_circular", turned, depends_on=("F2",))
    S = _pattern_below(bridge_at)
    (f, _) = with_clear_margins((hole, pattern), S, 0.05)
    assert f.params["margin"] == pytest.approx(0.15)
    (f,) = with_clear_margins((hole,), S, 0.05)  # without its copies only what is above it counts
    into_the_open = 0.25 * 8.3  # of the height: the hole stays open when the plate gets thicker
    assert f.params["margin"] == pytest.approx(0.15 if bridge_at[0] > 0.0 else into_the_open)


@pytest.mark.parametrize(("bore", "most"), [(15.0, 0.2), (12.0, 1.21)])
def test_a_bore_as_wide_as_the_one_it_meets_ends_at_its_axis(bore, most):
    """A margin beyond the axis sticks out beside the bore of the pipe if that is no wider: by
    0.075 mm for a diameter of 30 and the usual margin of 5 %."""
    pipe = BRepAlgoAPI_Fuse(cylinder(0, 0, -50, 20, 100), cylinder(0, 0, 0, 20, 45, (1, 0, 0)))
    bores = cylinder(0, 0, -51, 15, 102), cylinder(0, 0, 0, bore, 46, (1, 0, 0))
    tee = without(pipe.Shape(), *bores)
    size = {"diameter": 2.0 * bore, "depth": 45.0, "margin": 0.1 * bore}
    way = {"entry": [45.0, 0.0, 0.0], "direction": [-1.0, 0.0, 0.0]}
    hole = HistoryFeature("F2", "hole", {**size, **way, "through": True, "through_all": False})
    (f,) = with_clear_margins((hole,), tee, 0.05)
    assert 0.0 < f.params["beyond"] <= most
    assert (f.params["beyond"] == pytest.approx(0.1 * bore)) == (bore < 15.0)
    assert f.params["margin"] > 10.0  # outside of the branch is nothing


# -- holes of whole parts ----------------------------------------------------------------------
def holes(part):
    """The edges in which two cylinders cross are known to 1e-7 mm."""
    return [f.params for f in exactly(part, 2e-7).features if f.kind == "hole"]


def test_the_bore_of_a_branch_goes_on_to_the_axis_of_the_main_one():
    """It ended where the main bore begins: a cap stayed there when that became smaller."""
    pipe = fused(cylinder(0, 0, -50, 20, 100), cylinder(0, 0, 0, 14, 45, (1, 0, 0)))
    bores = cylinder(0, 0, -51, 15, 102), cylinder(0, 0, 0, 10, 46, (1, 0, 0))
    main, branch = holes(without(pipe, *bores))
    assert main["diameter"] == pytest.approx(30.0)
    assert branch["through"]
    assert not branch["through_all"]
    assert branch["depth"] + branch["beyond"] == pytest.approx(45.0, abs=1e-3)


def test_a_bore_below_a_counterbore_begins_outside():
    """It began on the floor of the counterbore, and a skin stayed there when that became less
    deep."""
    block = box(0, 0, 0, 60, 40, 30)
    wide, bore = holes(without(block, cylinder(20, 20, 24, 10, 7), cylinder(20, 20, -1, 5, 32)))
    assert wide["depth"] == pytest.approx(6.0)
    assert bore["depth"] == pytest.approx(24.0)
    assert bore["margin"] > 6.0


def test_a_pin_hole_through_both_walls_of_a_sleeve_is_one():
    sleeve = without(cylinder(0, 0, 0, 15, 50), cylinder(0, 0, -1, 10, 52)).shape
    _, pin = holes(without(sleeve, cylinder(-30, 0, 25, 3, 60, (1, 0, 0))))
    assert pin["through_all"]
    assert pin["depth"] == pytest.approx(30.0, abs=0.7)


def test_equal_holes_in_one_line_with_something_between_them_are_two():
    """Blind holes in both ends of a bar, and bores of the outer two of three lugs."""
    ends = [cylinder(x, 15, 10, 4, 21, (d, 0, 0)) for x, d in ((-1, 1), (61, -1))]
    blind = holes(without(box(0, 0, 0, 60, 30, 20), *ends))
    assert [(h["through"], round(h["depth"], 6)) for h in blind] == [(False, 20.0)] * 2
    lugs = without(box(0, 0, 0, 60, 30, 40), *(box(x, -1, 8, 18, 32, 33) for x in (10, 32))).shape
    bores = [cylinder(x, 15, 25, 4, 12, (1, 0, 0)) for x in (-1, 49)]
    through = holes(without(lugs, *bores))
    assert [(h["through"], round(h["depth"], 6)) for h in through] == [(True, 10.0)] * 2
