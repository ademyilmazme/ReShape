"""Outlines whose sides are led outward, and what lies beside them."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.ir.history import HistoryFeature, Segment, Sketch, SketchPlane
from reshape.recon.parametric_outline import (
    at,
    beside,
    box,
    flanks,
    in_space,
    led_out,
    outward,
    side_of,
    twice_inside,
)


def lines(*corners):
    ends = [*corners[1:], corners[0]]
    return tuple(Segment("line", a, b) for a, b in zip(corners, ends, strict=True))


def arc(start, mid, end):
    return Segment("arc", start, end, mid=mid)


def back(loop):
    """The same outline run the other way round."""
    return tuple(
        Segment(s.kind, s.end, s.start, mid=s.mid) if s.kind == "arc" else
        Segment("line", s.end, s.start) for s in loop[::-1]
    )  # fmt: skip


def corners(loop):
    return {tuple(np.round(s.start, 6) + 0.0) for s in loop}


def closed(loop):
    return all(math.dist(a.end, b.start) < 1e-9 for a, b in zip(loop, loop[1:] + loop[:1],
                                                                strict=True))  # fmt: skip


RECTANGLE = lines((0, 0), (4, 0), (4, 2), (0, 2))


@pytest.mark.parametrize(("loop", "side"), [(RECTANGLE, 1), (back(RECTANGLE), 2)])
def test_a_side_goes_out_between_its_neighbours(loop, side):
    out = led_out(loop, side, 3.0)
    assert closed(out)
    assert corners(out) == {(0, 0), (7, 0), (7, 2), (0, 2)}
    assert np.abs(outward(loop, side)) == pytest.approx([1, 0])


def test_a_flat_becomes_a_box_around_the_round_that_it_took():
    """The section of what a flat takes from a shaft: a chord and an arc."""
    flat = (Segment("line", (3, -4), (3, 4)), arc((3, 4), (5, 0), (3, -4)))
    out = led_out(flat, 1, 1.0)
    assert closed(out)
    assert {s.kind for s in out} == {"line"}
    low, high = box(out)
    assert low[0] == pytest.approx(3.0)  # the flat itself stays
    assert high[0] == pytest.approx(6.0)  # beyond the round
    assert (low[1], high[1]) == pytest.approx((-5.0, 5.0))  # and beside it


def test_sides_that_meet_before_and_a_neighbour_that_is_too_short():
    wedge = lines((0, 0), (4, 1), (4, 3), (0, 4))
    assert led_out(wedge, 1, 2.0) is not None
    assert led_out(wedge, 1, 60.0) is None
    hollow = lines((0, 0), (6, 0), (6, 6), (4, 6), (4, 4), (0, 4))
    assert led_out(hollow, 4, 1.0) is not None  # the inner side goes up along (4, 4)-(4, 6)
    assert led_out(hollow, 4, 2.5) is None


def test_flats_that_meet_outside_the_chord_of_the_round_go_on():
    """What is left of a round between two flats: its corner lies beyond the chord, and is no inner
    one, so the flats go on past the round instead of getting shorter."""
    left, right, corner = (-4, 3), (4, 3), (0, 4)
    rest = (arc(left, (0, 5), right), *lines(right, corner, left)[:2])
    for loop, side in ((rest, 0), (back(rest), 2)):
        out = led_out(loop, side, 1.0)
        assert closed(out)
        assert {s.kind for s in out} == {"line"}
        low, high = box(out)
        assert high[1] == pytest.approx(6.0)
        beyond = math.sqrt(17.0) + 1.0  # from the corner along a flat
        assert high[0] == pytest.approx(4.0 * beyond / math.sqrt(17.0))
        assert low[0] == pytest.approx(-high[0])
        assert (0.0, 4.0) in corners(out)


def test_a_side_is_found_again_when_its_neighbours_have_got_longer():
    out = led_out(RECTANGLE, 1, 3.0)
    assert [side_of(out, s) for s in RECTANGLE] == [0, None, 2, 3]
    assert side_of(back(RECTANGLE), RECTANGLE[0]) is None  # it runs the other way
    flat = (Segment("line", (3, -4), (3, 4)), arc((3, 4), (5, 0), (3, -4)))
    assert [side_of(flat, s) for s in flat] == [0, 1]


@pytest.mark.parametrize(("loop", "side"), [(RECTANGLE, 1), (back(RECTANGLE), 2)])
def test_points_beside_what_a_side_that_is_led_out_adds(loop, side):
    points = flanks(loop, side, 3.0, 0.1)
    assert points[:, 0].min() > 4.0
    assert points[:, 0].max() < 7.0
    assert set(np.round(points[:, 1], 6)) == {-0.1, 2.1}


def test_the_box_of_arcs_and_splines():
    round_end = (Segment("line", (0, -1), (4, -1)), arc((4, -1), (5, 0), (4, 1)),
                 Segment("line", (4, 1), (0, 1)), arc((0, 1), (-1, 0), (0, -1)))  # fmt: skip
    low, high = box(round_end)
    assert (*low, *high) == pytest.approx((-1, -1, 5, 1))
    assert twice_inside(round_end) == pytest.approx(2.0 * (8.0 + math.pi), rel=0.05)
    assert twice_inside(back(round_end)) == pytest.approx(-twice_inside(round_end))
    circle = (Segment("circle", center=(1, 2), radius=3.0),)
    assert np.concatenate(box(circle)) == pytest.approx((-2, -1, 4, 5))
    bow = Segment("spline", (0, 0), (4, 0), degree=2, knots=(0.0, 1.0), multiplicities=(3, 3),
                  poles=((0, 0), (2, 4), (4, 0)))  # fmt: skip
    point, way = at(bow, 0.5)
    assert (*point, *way) == pytest.approx((2, 2, 1, 0))
    low, high = box((bow, Segment("line", (4, 0), (0, 0))))
    assert (*low, *high) == pytest.approx((0, 0, 4, 2), abs=1e-3)


def test_points_beside_an_outline():
    outside = beside(RECTANGLE, 0.5)
    inside = beside(RECTANGLE, -0.5)
    for p in outside:
        assert not (0 <= p[0] <= 4 and 0 <= p[1] <= 2)
    assert inside[:, 1].min() > 0
    assert inside[:, 1].max() < 2
    assert beside(back(RECTANGLE), 0.5)[:, 0].max() == pytest.approx(4.5)
    assert beside(RECTANGLE, 0.5, 1)[:, 0] == pytest.approx([4.5] * 5)


def test_points_of_a_sketch_in_space():
    plane = SketchPlane((0, 0, 10), (0, 0, 1), (1, 0, 0))
    prism = HistoryFeature("B1", "extrude", {"direction": [0, 0, 1], "distance": 5.0},
                           Sketch(plane, (RECTANGLE,)))  # fmt: skip
    assert in_space(prism, np.array([[1.0, 2.0]]), (0.0, 0.5)) == pytest.approx(
        np.array([[1, 2, 10], [1, 2, 12.5]]))  # fmt: skip
    turned = HistoryFeature("B1", "revolve", {
        "axis_point": [0, 0, 0], "axis_direction": [0, 0, 1], "angle_deg": 360.0},
        Sketch(plane, (RECTANGLE,)))  # fmt: skip
    assert in_space(turned, np.array([[1.0, 0.0]]), (0.0, 0.25)) == pytest.approx(
        np.array([[1, 0, 10], [0, 1, 10]]), abs=1e-12)  # fmt: skip
