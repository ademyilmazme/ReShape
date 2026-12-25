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


def cylinder(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def without(shape, *tools):
    for t in tools:
        shape = BRepAlgoAPI_Cut(shape, t).Shape()
    return ShapeHandle.from_shape(shape, "part")


def exactly(part):
    """The history of ``part``; its solid has not a face more or less, and is where it was."""
    found = build_history(part, tolerance_mm=TOL)
    assert found.history.verification["distance_mm"] < 1e-9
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
    assert f.params["margin"] == pytest.approx(0.15 if bridge_at[0] > 0.0 else 0.5)
