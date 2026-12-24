"""Revolutions with spheres and tori: a ball as half a disc, a ring as a disc, domed ends."""

from __future__ import annotations

import math

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import ShapeHandle
from reshape.recon.parametric import build_history


def ball(x, y, z, r):
    return BRepPrimAPI_MakeSphere(gp_Pnt(x, y, z), r).Shape()


def cylinder(z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), r, h).Shape()


def revolve_of(shape, kinds):
    """The single feature, a verified revolve of one loop with these segments; its volume is
    compared by the replay."""
    h = build_history(ShapeHandle.from_shape(shape, "test"), tolerance_mm=0.05).history
    assert h.verified
    assert [f.kind for f in h.features] == ["revolve"], h.verification["attempts"]
    assert h.verification["distance_mm"] < 1e-6
    assert h.verification["volume_rel_diff"] < 1e-7
    (loop,) = h.features[0].sketch.loops
    assert sorted(s.kind for s in loop) == sorted(kinds)
    return h.features[0]


def test_a_ball_is_half_a_disc_turned_about_a_diameter():
    f = revolve_of(ball(5, -3, 40, 12), ["arc", "line"])
    assert f.params["axis_direction"] == [0.0, 0.0, 1.0]
    assert f.params["axis_point"] == pytest.approx([5.0, -3.0, 0.0])
    arc = next(s for s in f.sketch.loops[0] if s.kind == "arc")
    assert arc.radius == pytest.approx(12.0)
    assert arc.center == pytest.approx((0.0, 40.0))
    assert arc.mid == pytest.approx((12.0, 40.0))


def test_a_ball_with_a_flat_turns_about_the_normal_of_the_flat():
    half = BRepPrimAPI_MakeBox(gp_Pnt(-20, -20, -20), 24.0, 40.0, 40.0).Shape()
    f = revolve_of(BRepAlgoAPI_Common(ball(0, 0, 0, 12), half).Shape(), ["arc", "line", "line"])
    assert f.params["axis_direction"] == [1.0, 0.0, 0.0]


def test_a_ring_is_a_disc_turned_about_an_axis_outside():
    f = revolve_of(BRepPrimAPI_MakeTorus(30.0, 4.0).Shape(), ["circle"])
    (circle,) = f.sketch.loops[0]
    assert circle.center == pytest.approx((30.0, 0.0))
    assert circle.radius == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("height", "radius", "length", "lines"),
    [(-29.5, 30.0, 20.0, 4), (5.0, 9.0, 25.0, 3), (0.0, 8.0, 20.0, 3)],
    ids=["shallow dome", "more than half a ball", "half a ball"],
)
def test_a_pin_with_a_domed_end(height, radius, length, lines):
    """The dome ends on the axis on its own side, however much of its sphere it is."""
    dome = ball(0, 0, height, radius)
    if height < 0.0:  # the cap above the end of the pin, narrower than the pin
        dome = BRepAlgoAPI_Cut(dome, cylinder(-60, 50, 60)).Shape()
    revolve_of(BRepAlgoAPI_Fuse(cylinder(-20, 8, length), dome).Shape(), ["arc"] + ["line"] * lines)


def test_a_bead_has_two_faces_that_meet_twice():
    f = revolve_of(BRepAlgoAPI_Cut(ball(0, 0, 0, 10), cylinder(-20, 6, 40)).Shape(),
                   ["arc", "line"])  # fmt: skip
    ends = sorted(p[1] for s in f.sketch.loops[0] for p in (s.start, s.end))
    assert ends == pytest.approx([-8.0, -8.0, 8.0, 8.0])
    assert math.hypot(6.0, 8.0) == pytest.approx(10.0)
