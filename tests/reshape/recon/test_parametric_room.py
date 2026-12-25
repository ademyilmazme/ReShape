"""Features that still fit when a number of the part is changed: the history with one radius of its
base changed gives the part drawn anew with that radius."""

from __future__ import annotations

from dataclasses import replace

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut as Cut
from test_parametric_directions import box, cone, cylinder, solid

from reshape.ir.history import FeatureHistory, HistoryFeature, Segment, Sketch, SketchPlane
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.history_build import replay
from reshape.kernel.queries import volume
from reshape.recon.parametric import build_history
from reshape.recon.parametric_outline import box as extent
from reshape.recon.parametric_room import with_room

TOL = 0.1
CHAMFER = 1.0
LEVEL = ((0, 0, 1), (1, 0, 0))  # normal and x of a sketch from above, from the front, the side
FRONT = ((0, -1, 0), (1, 0, 0))
SIDE = ((1, 0, 0), (0, 1, 0))


def pin(z, r, h):
    """A turned end: a cylinder with a chamfer."""
    top = z + h - CHAMFER
    return solid(cylinder(0, 0, z, r, h - CHAMFER), cone(top, r, r - CHAMFER, CHAMFER)).shape


def flats(r):
    """Two flats at the end of a stepped shaft."""
    shaft = solid(pin(0, r, 50), cylinder(0, 0, -20, 10, 20)).shape
    return solid(shaft, box(12, -30, 35, 20, 60, 20), box(-32, -30, 35, 20, 60, 20), kind=Cut)


def keyway(r):
    shaft = solid(pin(0, r, 50), cylinder(0, 0, -20, 10, 20)).shape
    return solid(shaft, box(11, -4, 10, 20, 8, 25), kind=Cut)


def ribs(r):
    """A hub on a disc, held by a rib on either side."""
    hub = solid(cylinder(0, 0, 0, 30, 8), pin(8, r, 32)).shape
    return solid(hub, box(-28, -3, 8, 56, 6, 20))


def lug(r):
    """On a ring: its bore goes through what the lug has inside the wall."""
    ring = solid(cylinder(0, 0, 0, r, 20), box(0, -6, 5, 45, 12, 10)).shape
    return solid(ring, cylinder(0, 0, -1, 20, 22), kind=Cut)


def branch(r):
    return solid(cylinder(0, 0, -50, r, 100), cylinder(0, 0, 0, 10, 45, (1, 0, 0)))


def test_a_branch_as_wide_as_the_pipe_but_for_a_hair_begins_at_the_axis():
    """Begun beyond the axis it came out of the other side of the pipe, by 0.09 mm: within the
    tolerance, but the part had been exact."""
    pipe, side = cylinder(0, 0, -30, 20, 60), cylinder(0, 0, 0, 19.9, 60, (1, 0, 0))
    history = build_history(solid(pipe, side), tolerance_mm=TOL).history
    assert [f.kind for f in history.features] == ["revolve", "extrude"]
    assert history.features[1].params["distance"] == pytest.approx(60.0, abs=1e-6)
    assert history.verification["distance_mm"] < 1e-6


def resized(history, old, new):
    """The history with the radius ``old`` of its base, and that of a chamfer there, changed."""
    base, *rest = history.features

    def moved(p):
        there = p is not None and old - 1.1 * CHAMFER < p[0] < old + 1e-6
        return (p[0] + new - old, p[1]) if there else p

    def segment(s):
        if s.kind == "circle":
            return replace(s, radius=new) if abs(s.radius - old) < 1e-6 else s
        return replace(s, start=moved(s.start), end=moved(s.end))

    loops = tuple(tuple(map(segment, loop)) for loop in base.sketch.loops)
    assert loops != base.sketch.loops
    base = replace(base, sketch=replace(base.sketch, loops=loops))
    return FeatureHistory((base, *rest), history.base, {})


# -- single features ------------------------------------------------------------------------
def lines(*corners):
    ends = [*corners[1:], corners[0]]
    return tuple(Segment("line", a, b) for a, b in zip(corners, ends, strict=True))


def block(x0, y0, x1, y1):
    return lines((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def arc(start, mid, end):
    return Segment("arc", start, end, mid=mid)


def ring(r):
    return (Segment("circle", center=(0.0, 0.0), radius=float(r)),)


def prism(number, origin, view, length, *loops, cut=None):
    """A prism against the direction from which its sketch is seen, or with it (``length`` < 0)."""
    way = [-c if length > 0 else c for c in view[0]]
    how = "new" if number == 1 else "add"
    params = {"direction": way, "distance": abs(length), "operation": how}
    if cut:
        params |= {"operation": "cut", "margin": 0.2, "through": cut == "through",
                   "through_all": False}  # fmt: skip
    sketch = Sketch(SketchPlane(origin, *view), loops)
    return HistoryFeature(f"F{number}", "extrude", params, sketch)


def with_all_room(*features):
    """The features led on; they still make the same solid."""
    S = replay(FeatureHistory(features, "extrude", {}), None)
    out = with_room(features, S, describe_solid(S)[0], TOL, lambda: False)
    again = replay(FeatureHistory(out, "extrude", {}), None)
    assert volume(again) == pytest.approx(volume(S), rel=1e-7)
    assert len(again.index.faces) == len(S.index.faces)
    return out


def test_a_lug_goes_no_more_than_half_way_into_its_plate():
    """It ended 0.2 mm before the other side of it, and came out there with a thinner plate."""
    plate = prism(1, (0, 0, 10), LEVEL, 10, block(-50, -15, 50, 15))
    _, lug = with_all_room(plate, prism(2, (6, 0, 0), SIDE, 6, block(-10, -20, 10, 0)))
    low, high = extent(lug.sketch.loops[0])
    assert low[1] == -20.0
    assert 1.0 < high[1] <= 5.0


def test_a_rib_ends_in_the_hub_not_in_the_rib_on_its_other_side():
    """One of them could not be changed without the other."""
    disc = prism(1, (0, 0, 8), LEVEL, 8, ring(30))
    hub = prism(2, (0, 0, 8), LEVEL, -30, ring(6))
    left = prism(3, (0, -3, 0), FRONT, 6, block(-28, 8, -5, 28))
    right = prism(4, (0, -3, 0), FRONT, 6, block(5, 8, 28, 28))
    *_, left, right = with_all_room(disc, hub, left, right)
    for rib, side in ((left, 1.0), (right, -1.0)):
        low, high = extent(rib.sketch.loops[0])
        inner = side * (high[0] if side > 0 else low[0])
        assert -3.0 < inner < 1.0  # it was at -5, the hub ends at 6
        assert 2.0 < low[1] < 8.0  # and half way down in the disc


def test_the_circles_of_a_turned_end_and_of_a_flange_leave_room():
    """A thicker shaft kept a tube around its end, and a thinner hub fell out of its flange."""
    shaft = prism(1, (0, 0, 60), LEVEL, 60, ring(20))
    _, end = with_all_room(shaft, prism(2, (0, 0, 60), LEVEL, 20, ring(20), ring(14), cut="blind"))
    outside, inside = end.sketch.loops
    assert outside[0].radius > 25.0
    assert inside == ring(14)
    square = block(-5, -5, 5, 5)
    hub = prism(1, (0, 0, 33), LEVEL, 33, ring(18), square)
    _, flange = with_all_room(hub, prism(2, (0, 0, 8), LEVEL, 8, ring(35), ring(18)))
    outside, inside = flange.sketch.loops
    assert outside == ring(35)
    assert 7.1 + 0.4 * 10.9 < inside[0].radius < 17.0  # the corners of the square are at 7.07


def test_a_slot_through_a_round_end_becomes_a_box():
    """The straight sides are free only once the round one has been led on: a notch stayed at the
    corner between them, and with it a sliver when the end got larger."""
    eye = (*lines((15, 0), (15, -60), (-15, -60), (-15, 0))[:3], arc((-15, 0), (0, 15), (15, 0)))
    slot = (*lines((15, 0), (15, -30), (-15, -30), (-15, 0))[:3], eye[3])
    _, cut = with_all_room(prism(1, (0, -20, 0), FRONT, -40, eye),
                           prism(2, (0, -8, 0), FRONT, -16, slot, cut="through"))  # fmt: skip
    (outline,) = cut.sketch.loops
    assert [s.kind for s in outline] == ["line"] * 4
    low, high = extent(outline)
    assert low[1] == -30.0
    assert min(-low[0], high[0], high[1]) > 18.0


def test_a_cut_through_a_bore_does_not_end_at_its_wall():
    """Half of a ring is cut away: with a smaller bore a half shell stayed."""
    half = (Segment("line", (-20, 0), (-16, 0)), arc((-16, 0), (0, -16), (16, 0)),
            Segment("line", (16, 0), (20, 0)), arc((20, 0), (0, -20), (-20, 0)))  # fmt: skip
    whole = prism(1, (0, 0, 20), LEVEL, 20, ring(20), ring(16))
    _, cut = with_all_room(whole, prism(2, (0, 0, 20), LEVEL, 20, half, cut="through"))
    (outline,) = cut.sketch.loops
    assert {s.kind for s in outline} == {"line"}
    low, high = extent(outline)
    assert high[1] == pytest.approx(0.0, abs=1e-9)
    assert low[1] < -22.0


def test_a_cut_does_not_go_far_along_a_wall():
    """A slot through the floor of a channel, flush with its wall: a wall that gets thicker must not
    lose more than a nick."""
    channel = lines((0, 0), (70, 0), (70, 40), (60, 40), (60, 12), (10, 12), (10, 40), (0, 40))
    floor = prism(2, (0, 30, 0), FRONT, 20, block(10, 0, 18, 12), cut="blind")
    _, slot = with_all_room(prism(1, (0, 0, 0), FRONT, 100, channel), floor)
    low, high = extent(slot.sketch.loops[0])
    assert 12.1 < high[1] < 12.5
    assert low[1] < -4.0  # below the floor is nothing


def test_a_branch_begins_in_the_middle_of_a_thin_wall():
    pipe = prism(1, (0, 0, 50), LEVEL, 100, ring(25), ring(20))
    _, branch = with_all_room(pipe, prism(2, (23.5, 0, 0), SIDE, -21.5, ring(8)))
    assert 21.6 < branch.sketch.plane.origin[0] < 23.0
    assert branch.sketch.plane.origin[0] + branch.params["distance"] == pytest.approx(45.0)


@pytest.mark.parametrize(
    ("part", "r", "count"), [(flats, 15, 3), (keyway, 15, 2), (ribs, 12, 3), (lug, 28, 3),
                             (branch, 20, 2)], ids=lambda v: getattr(v, "__name__", None),
)  # fmt: skip
def test_what_stands_on_a_round_wall_or_is_cut_into_it_follows_it(part, r, count):
    h = build_history(part(float(r)), tolerance_mm=TOL).history
    assert h.verification["distance_mm"] < 1e-6
    assert len(h.features) <= count, [(f.kind, f.params) for f in h.features]
    for share in (0.95, 1.05):
        again = replay(resized(h, r, share * r), None)
        assert len(again.index.solids) == 1
        assert volume(again) == pytest.approx(volume(part(share * r)), rel=1e-6)
