"""Lines that are off the axes of their sketch by the noise of the part are put on them, what was
meant to be oblique stays so, and a history that no longer gives the part is not used."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import reshape.recon.parametric as P
from reshape.ir.history import HistoryFeature, Segment, Sketch, SketchPlane
from reshape.kernel.history_build import _one_solid, _swept
from reshape.kernel.shapes import ShapeHandle
from reshape.recon.parametric_straight import straightened

TOL = 0.1
SQUARE = [(0.0, 0.0), (40.0, 0.0), (40.0, 25.0), (0.0, 25.0)]
FLOOR = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))


def polygon(points):
    ends = [*points[1:], points[0]]
    return tuple(Segment("line", tuple(a), tuple(b)) for a, b in zip(points, ends, strict=True))


def extrude(*loops, name="F1", plane=FLOOR, distance=10.0, **params):
    params = {"direction": list(plane.normal), "distance": distance, **params}
    return HistoryFeature(name, "extrude", params, Sketch(plane, loops))


def noisy(points, size=0.003, seed=1):
    return np.array(points) + np.random.default_rng(seed).uniform(-size, size, (len(points), 2))


def turned(points, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array(points) @ np.array([[c, s], [-s, c]])


def oblique(loop):
    """How many lines are neither horizontal nor vertical to the last digit."""
    return sum(min(abs(s.start[k] - s.end[k]) for k in (0, 1)) > 0.0
               for s in loop if s.kind == "line")  # fmt: skip


def farthest(loop, points):
    return max(math.dist(s.start, p) for s, p in zip(loop, points, strict=True))


def test_a_noisy_rectangle_is_straight_and_no_corner_moves_far():
    points = noisy(SQUARE)
    (f,), done = straightened((extrude(polygon(points)),), TOL)
    (loop,) = f.sketch.loops
    assert oblique(loop) == 0
    assert f.sketch.plane.x_dir == (1.0, 0.0, 0.0)  # the global axis fits
    assert 0.0 < done["farthest_mm"] <= farthest(loop, points) <= 0.006
    assert done["lines"] == 4
    for a, b in zip(loop, loop[1:] + loop[:1], strict=True):
        assert a.end == b.start


def test_a_side_that_was_meant_to_lean_stays():
    """By 0.014 mm at its end, less than what noise may be off, but the others are exact."""
    points = [(0.0, 0.0), (40.0, 0.0), (40.0, 8.0), (0.0, 8.014)]
    assert straightened((extrude(polygon(points)),), TOL) is None
    many = noisy([(k * 3.0, 0.02 * k * k) for k in range(12)] + [(33.0, 30.0), (0.0, 30.0)], 0.0)
    assert straightened((extrude(polygon(many)),), TOL) is None


@pytest.mark.parametrize(("angle", "noise"), [(30.0, 0.0), (0.3, 0.0), (-17.0, 0.003)])
def test_a_profile_of_its_own_direction_gets_its_own_axes(angle, noise):
    points = noisy(turned(SQUARE, angle), noise)
    (f,), _ = straightened((extrude(polygon(points)),), TOL)
    assert oblique(f.sketch.loops[0]) == 0
    x = f.sketch.plane.x_dir
    seen = math.degrees(math.atan2(x[1], x[0]))
    assert (seen - angle + 45.0) % 90.0 - 45.0 == pytest.approx(0.0, abs=0.02)
    for s, p in zip(f.sketch.loops[0], points, strict=True):
        assert math.dist(f.sketch.plane.point(s.start), (*p, 0.0)) <= 0.3 * TOL


def test_an_arc_goes_on_touching_its_lines_and_equal_radii_become_one():
    """A rectangle with two corners rounded by 4.998 and 5.003."""

    def corner(cx, cy, r, a):
        at = [(cx + r * math.cos(t), cy + r * math.sin(t))
              for t in (a, a + 0.25 * math.pi, a + 0.5 * math.pi)]  # fmt: skip
        return Segment("arc", at[0], at[2], at[1], (cx, cy), r)

    one, two = corner(35.003, 5.0, 4.998, -0.5 * math.pi), corner(35.0, 20.002, 5.003, 0.0)
    path = [Segment("line", (0.002, -0.001), one.start), one, Segment("line", one.end, two.start),
            two, Segment("line", two.end, (0.0, 25.003)),
            Segment("line", (0.0, 25.003), (0.002, -0.001))]  # fmt: skip
    hole = (Segment("circle", center=(10.0, 10.0), radius=5.001),)
    (f,), _ = straightened((extrude(tuple(path), hole),), TOL)
    loop, (circle,) = f.sketch.loops
    assert oblique(loop) == 0
    (a, b) = (s for s in loop if s.kind == "arc")
    assert a.radius == pytest.approx(b.radius, abs=1e-12)
    assert circle.radius == pytest.approx(a.radius, abs=1e-12)
    assert a.center[1] - a.radius == pytest.approx(a.start[1], abs=1e-9)  # tangent below
    assert a.center[0] + a.radius == pytest.approx(a.end[0], abs=1e-9)  # ... and beside
    assert math.dist(a.mid, a.center) == pytest.approx(a.radius, abs=1e-9)


def _almost_round(noise=0.0):
    """A plate whose corner arc ends 0.009 mm before it would touch the side: at 4.3 degrees."""
    c, r = np.array([6.4227, 17.0353]), 3.2385
    x = 9.652
    top = (x, c[1] + math.sqrt(r * r - (x - c[0]) ** 2))
    end = (c[0], c[1] + r)
    at = 0.5 * (math.atan2(top[1] - c[1], top[0] - c[0]) + 0.5 * math.pi)
    arc = Segment("arc", top, end, (c[0] + r * math.cos(at), c[1] + r * math.sin(at)), tuple(c), r)
    left, right = noisy([(-5.0, 0.0), (x, 0.0)], noise)
    lines = [(end, (-5.0, end[1])), ((-5.0, end[1]), tuple(left)), (tuple(left), tuple(right)),
             (tuple(right), top)]  # fmt: skip
    return (arc, *(Segment("line", a, b) for a, b in lines))


def test_an_arc_of_an_exact_part_that_almost_touches_its_line_stays():
    """Made to touch it, its radius became 3.2431 and its end moved by 0.009 mm."""
    loop = _almost_round()
    assert straightened((extrude(loop),), TOL) is None
    beside = polygon(turned([(20.0, 0.0), (40.0, 0.0), (40.0, 20.0), (20.0, 20.0)], 0.0) + 1e-9)
    leaning = (replace(beside[0], end=(40.0, 2e-6)), replace(beside[1], start=(40.0, 2e-6)),
               *beside[2:])  # fmt: skip
    (f, g), done = straightened((extrude(loop), extrude(leaning, name="F2")), TOL)
    assert oblique(g.sketch.loops[0]) == 0
    assert f.sketch.loops[0] == loop
    assert done["lines"] > 0


def test_in_a_noisy_part_it_stays_too():
    """To touch the line, it would have to end 0.24 mm lower."""
    loop = _almost_round(0.003)
    (f,), _ = straightened((extrude(loop),), TOL)
    new, old = f.sketch.loops[0][0], loop[0]
    assert (new.start[1], new.radius) == pytest.approx((old.start[1], old.radius), abs=0.002)
    assert [math.dist(p, new.center) for p in (new.start, new.end)] == pytest.approx(
        [new.radius] * 2, abs=1e-9)  # fmt: skip


def test_a_half_circle_on_a_spline_keeps_its_centre_beside_a_hole_of_nearly_its_radius():
    """Its ends stay on the spline: with one radius for both, 5.0015, its centre would be 0.12 mm
    away."""
    arc = Segment("arc", (5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, 0.0), 5.0)
    below = ((-5.0, 0.0), (-2.0, -3.0), (2.0, -3.0), (5.0, 0.0))
    spline = Segment("spline", below[0], below[-1], degree=3, poles=below, knots=(0.0, 1.0),
                     multiplicities=(4, 4), deviation_mm=0.0)  # fmt: skip
    square = polygon(noisy([(20.0, 0.0), (40.0, 0.0), (40.0, 20.0), (20.0, 20.0)]))
    hole = (Segment("circle", center=(30.0, 10.0), radius=5.003),)
    parts = extrude((spline, arc)), extrude(square, hole, name="F2")
    (f, _), _ = straightened(parts, TOL)
    same, new = f.sketch.loops[0]
    assert same.poles == spline.poles
    assert math.dist(new.center, arc.center) < 0.002
    assert math.dist(new.mid, arc.mid) < 0.005
    assert math.dist(new.start, new.center) == pytest.approx(new.radius, abs=1e-9)


def test_a_wall_of_two_prisms_gets_one_position():
    """The second is seen from below, so that its sketch runs the other way round."""
    top = polygon(noisy([(0.0, 5.0), (20.0, 5.0), (20.0, 25.0), (0.0, 25.0)], seed=2))
    below = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    mirrored = tuple(Segment("line", (s.start[0], -s.start[1]), (s.end[0], -s.end[1])) for s in top)
    first, second = extrude(polygon(noisy(SQUARE))), extrude(
        mirrored, name="F2", plane=below, distance=4.0, operation="add")  # fmt: skip
    out, _ = straightened((first, second), TOL)

    def back_walls(f):
        spots = {round(f.sketch.plane.point(p)[1], 12) for s in f.sketch.loops[0]
                 for p in (s.start,) if f.sketch.plane.point(p)[1] > 24.0}  # fmt: skip
        return spots

    assert back_walls(out[0]) == back_walls(out[1])
    assert len(back_walls(out[0])) == 1


def test_the_axis_of_a_turned_part_stays():
    points = [(0.0, 0.0), (10.0, 0.002), (10.003, 20.0), (0.0, 19.999)]
    axis = {"axis_point": [0.0] * 3, "axis_direction": [0.0, 0.0, 1.0], "angle_deg": 360.0}
    plane = SketchPlane((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
    f = HistoryFeature("F1", "revolve", axis, Sketch(plane, (polygon(points),)))
    leaning = turned([(0.0, 30.0), (40.0, 30.0), (40.0, 70.0), (0.0, 70.0)], 5.0)
    (beside, g), _ = straightened((extrude(polygon(leaning), plane=plane), f), TOL)
    assert beside.sketch.plane.x_dir != plane.x_dir  # it has its own axes, in the same plane
    assert oblique(g.sketch.loops[0]) == 0
    assert (g.sketch.loops[0][3].start[0], g.sketch.loops[0][3].end[0]) == (0.0, 0.0)
    assert g.sketch.plane == plane


def test_an_oblique_rib_does_not_make_one_of_two_holes():
    """A press fit of 6 mm and a slip fit of 6.05 in an exact part, whose rib is 0.01 mm askew."""
    rib = extrude(polygon([(0.0, 0.0), (30.0, 0.01), (30.0, 4.01), (0.0, 4.0)]))
    way = {"depth": 5.0, "entry": [9.0, 9.0, 0.0], "direction": [0.0, 0.0, 1.0], "margin": 0.3,
           "through": True, "through_all": False}  # fmt: skip
    holes = [HistoryFeature(f"F{k + 2}", "hole", {"diameter": d, **way})
             for k, d in enumerate((6.0, 6.05))]  # fmt: skip
    (_, *kept), done = straightened((rib, *holes), TOL, 0.005)
    assert [f.params["diameter"] for f in kept] == [6.0, 6.05]
    assert done["radii"] == 0
    (_, *kept), done = straightened((rib, *holes), TOL)  # nothing known of the part's radii
    assert [f.params["diameter"] for f in kept] == [6.025, 6.025]
    assert done["radii"] == 2


def test_the_straight_history_is_used_only_while_it_gives_the_part(monkeypatch):
    f = extrude(polygon(noisy(SQUARE)))
    part = ShapeHandle.from_shape(_one_solid(_swept(f), "F1"), "part")
    h = P.build_history(part, tolerance_mm=TOL).history
    assert oblique(h.features[0].sketch.loops[0]) == 0
    assert h.verified
    assert 0.0 < h.verification["distance_mm"] < 0.01
    assert h.verification["straightened"]["lines"] == 4

    def wrong(*_):
        far = polygon([(x * 1.01, y) for x, y in SQUARE])
        return (extrude(far),), {"lines": 4}

    monkeypatch.setattr(P, "straightened", wrong)
    h = P.build_history(part, tolerance_mm=TOL).history
    assert (h.verified, h.base) == (True, "extrude")
    assert "straightened" not in h.verification
    assert [a["ok"] for a in h.verification["attempts"]] == [False, True]
    assert h.verification["distance_mm"] < 1e-9
