"""Small repairs of the feature history: corners of arcs that nearly coincide, numerical dust,
pockets with holes in them, caps that face one way, the reason that is reported, and the order of
the holes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from reshape.ir.history import FeatureHistory, HistoryFeature, Segment, Sketch, SketchPlane
from reshape.kernel import ShapeHandle
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.history_build import replay, sketch_face
from reshape.recon import parametric_profile as PP
from reshape.recon.parametric import build_history
from reshape.recon.parametric_features import Hole, Pattern, Unit, in_runs, same_surface
from reshape.recon.parametric_frame import Frame, clean_direction, clean_point


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def cut(shape, *tools):
    for t in tools:
        shape = BRepAlgoAPI_Cut(shape, t).Shape()
    return ShapeHandle.from_shape(shape, "test")


def kinds(history):
    return [f.kind for f in history.features]


def arc(center, radius, a, b):
    at = [(center[0] + radius * math.cos(t), center[1] + radius * math.sin(t))
          for t in (a, 0.5 * (a + b), b)]  # fmt: skip
    return Segment("arc", at[0], at[2], at[1], center, radius)


@pytest.mark.parametrize(("tol", "arcs"), [(0.1, 2), (0.001, 3)])
def test_arcs_of_nearly_one_circle_keep_their_common_vertex(tol, arcs):
    """A quarter ring whose outer wall was fitted as two cylinders of radius 100 and 100.01 that
    touch at 45 degrees: the circles meet where they please, the vertex is what they share.
    Within 0.1 mm they are one."""
    a = math.pi / 4
    joint = (100.0 * math.cos(a), 100.0 * math.sin(a))
    centre = (0.0004, -0.0196)  # not on the line through the joint: the circles cross
    radius = math.hypot(joint[0] - centre[0], joint[1] - centre[1])
    top = (centre[0], centre[1] + radius)
    loop = (
        arc((0.0, 0.0), 100.0, 0.0, a),
        Segment("arc", joint, top, arc(centre, radius, a, math.pi / 2).mid, centre, radius),
        Segment("line", top, (0.0, 90.0)),
        arc((0.0, 0.0), 90.0, math.pi / 2, 0.0),
        Segment("line", (90.0, 0.0), (100.0, 0.0)),
    )
    at = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    solid = BRepPrimAPI_MakePrism(sketch_face(Sketch(at, (loop,))), gp_Vec(0, 0, 5)).Shape()
    h = build_history(ShapeHandle.from_shape(solid, "ring"), tolerance_mm=tol).history
    assert h.verified
    assert kinds(h) == ["extrude"]
    (found,) = h.features[0].sketch.loops
    assert sorted(s.kind for s in found) == ["arc"] * arcs + ["line"] * 2
    ends = np.array([s.start for s in found])
    assert (np.linalg.norm(ends - joint, axis=1).min() < 1e-6) == (arcs == 3)
    assert h.verification["distance_mm"] < 0.2 * tol


def test_directions_and_points_lose_their_dust_but_not_their_tilt():
    d = clean_direction((-6.5e-21, 2.7e-21, 1.0))
    assert d.tolist() == [0.0, 0.0, 1.0]
    tilt = clean_direction((1.9e-4, 3e-12, 1.0))
    assert tilt[0] == pytest.approx(1.9e-4, rel=1e-6)
    assert tilt[1] == 0.0
    assert np.linalg.norm(tilt) == pytest.approx(1.0, abs=1e-15)
    assert clean_point((1e-9, -3e-18, 4.0)).tolist() == [0.0, 0.0, 4.0]
    frame = Frame.at((0.3, 1e-12, -0.8), 7.0)
    m = np.array([frame.x, frame.y, frame.normal])
    assert np.abs(m @ m.T - np.eye(3)).max() < 1e-12
    assert frame.normal[1] == 0.0
    assert frame.uv(frame.origin + 2.0 * frame.x - 3.0 * frame.y) == pytest.approx([2.0, -3.0])


def test_a_history_holds_no_dust():
    dusty = SketchPlane((0.0, 0.0, 0.0), (3e-13, -2e-14, 1.0), (1.0, 0.0, -3e-13))
    p = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]
    sketch = Sketch(dusty, (tuple(Segment("line", p[i], p[(i + 1) % 4]) for i in range(4)),))
    params = {"direction": [3e-13, -2e-14, 1.0], "distance": 8.0}
    base = HistoryFeature("F1", "extrude", params, sketch)
    plate = replay(FeatureHistory((base,), "extrude", {}))
    S = cut(plate.shape, cylinder(12, 15, -1, 3, 10, (4e-13, 0, 1)))
    ext, hole = build_history(S, tolerance_mm=0.1).history.features
    assert ext.params["direction"] == [0.0, 0.0, 1.0]
    assert ext.sketch.plane.normal == (0.0, 0.0, 1.0)
    assert ext.sketch.plane.x_dir == (1.0, 0.0, 0.0)
    assert ext.sketch.plane.origin == (0.0, 0.0, 0.0)
    assert hole.params["direction"] == [0.0, 0.0, -1.0]


def test_a_pocket_may_have_holes_in_its_floor_and_its_wall():
    S = cut(box(0, 0, 0, 60, 40, 12), box(10, 10, 7, 40, 20, 6), cylinder(20, 20, -1, 2, 14),
            cylinder(30, -1, 9.5, 1.5, 12, (0, 1, 0)))  # fmt: skip
    h = build_history(S, tolerance_mm=0.05).history
    assert h.verified
    assert kinds(h) == ["extrude", "pocket", "hole", "hole"]
    assert [len(f.sketch.loops) for f in h.features[:2]] == [1, 1]
    assert h.features[1].params["depth"] == pytest.approx(5.0)
    assert h.verification["distance_mm"] < 1e-6


def test_two_planes_that_face_one_way_are_no_caps():
    """The two planes across x of the halves of a step both look along +x here: no caps."""
    F, E = describe_solid(cut(box(0, 0, 0, 10, 10, 10)))
    x = [f for f in F if abs(f.normal[0]) > 0.9]
    low = next(f for f in x if f.normal[0] < 0)
    turned = [f if f is not low else type(f)(**{n: getattr(f, n) for n in f.__slots__}
                                             | {"normal": -f.normal}) for f in F]  # fmt: skip
    only_x = [f for f in turned if abs(f.normal[0]) > 0.9]
    got = PP._extruded_along(np.array([1.0, 0.0, 0.0]), only_x, turned, E, 0.05, same_surface)
    assert got == (1, "both planar faces across the direction face the same way")


def test_a_part_smaller_than_the_tolerance_is_recognised_as_it_is():
    """Half a ring 0.26 mm across and 0.005 mm thick, as from a file in metres."""
    s = BRepAlgoAPI_Cut(cylinder(0, 0, 0, 0.13, 0.005), cylinder(0, 0, -1, 0.12, 2)).Shape()
    h = build_history(cut(s, box(-1, -1, -1, 2, 1, 2)), tolerance_mm=0.1).history
    assert h.verified
    assert kinds(h) == ["extrude"]
    assert h.features[0].params["distance"] == pytest.approx(0.005)
    (loop,) = h.features[0].sketch.loops
    assert sorted(s.kind for s in loop) == ["arc", "arc", "line", "line"]
    assert sorted(s.radius for s in loop if s.kind == "arc") == pytest.approx([0.12, 0.13])


def test_the_reason_is_that_of_the_direction_that_comes_closest():
    """A cross of three levels along z; along x and y most side faces are in the way."""
    S = cut(box(0, 0, 0, 40, 30, 12), box(-1, -1, 8, 12, 12, 9), box(20, 8, 4, 30, 30, 9),
            cylinder(8, 22, -1, 3, 20))  # fmt: skip
    F, E = describe_solid(S)
    base, why = PP.extrusion(F, E, 0.05, same_surface)
    assert base is None
    assert why == "4 planar faces across the direction (2 caps needed)"


# -- the order of the holes ------------------------------------------------------------------
def _hole(x, diameter, depth=10.0, z=10.0, through=True):
    return Hole((), (), diameter, np.array([x, 0.0, z]), np.array([0.0, 0.0, -1.0]), depth, through)


def _order(holes, units=None):
    units = units or [Unit("hole", holes=(i,)) for i in range(len(holes))]
    return [i for u in in_runs(units, holes, 0.05) for i in u.holes]


def test_equal_holes_stand_next_to_each_other():
    six, four = 6.0, 4.0
    holes = [_hole(0, six), _hole(10, four), _hole(20, six), _hole(30, four), _hole(40, six)]
    assert _order(holes) == [0, 2, 4, 1, 3]
    assert _order(holes[:1] + holes[2:3] + holes[1:2]) == [0, 1, 2]  # nothing has to move
    # another depth, another entry plane and a blind one are other features
    others = [_hole(0, six), _hole(1, six, depth=5.0), _hole(2, six, z=12.0),
              _hole(3, six, through=False), _hole(4, six)]  # fmt: skip
    assert _order(others) == [0, 4, 1, 2, 3]


def test_the_seed_of_a_pattern_is_in_no_run():
    holes = [_hole(10.0 * k, 6.0) for k in range(5)]
    pattern = Pattern((1, 2, 3), np.zeros(3), np.array([0.0, 0.0, -1.0]), 120.0)
    units = [Unit("pattern", holes=(1, 2, 3), pattern=pattern),
             Unit("hole", holes=(0,)), Unit("hole", holes=(4,))]  # fmt: skip
    assert _order(holes, units) == [1, 2, 3, 0, 4]


def test_a_hole_on_the_bottom_of_another_one_comes_after_it():
    small = [_hole(x, 4.0, depth=7.0, z=7.0) for x in (0, 30)]
    wide = [_hole(x, 9.0, depth=3.0, through=False) for x in (0, 30)]
    assert _order([small[0], wide[0], small[1], wide[1]]) == [1, 3, 0, 2]
    assert _order([wide[0], small[0], wide[1], small[1]]) == [0, 2, 1, 3]


def test_interleaved_holes_of_two_sizes_and_the_volumes_of_the_replay():
    S = cut(box(0, 0, 0, 100, 20, 10), *(cylinder(10 + 16 * k, 10, -1, r, 12)
                                         for k, r in enumerate((3, 2, 3, 2, 3))))  # fmt: skip
    h = build_history(S, tolerance_mm=0.05).history
    assert h.verified
    d = [f.params["diameter"] for f in h.features if f.kind == "hole"]
    assert d == sorted(d) or d == sorted(d, reverse=True)
    assert len(d) == 5
    volumes, ids = h.verification["volumes_mm3"], [f.id for f in h.features]
    assert ids == ["F1", "F2", "F3", "F4", "F5", "F6"]
    assert list(volumes) == ids
    steps = np.diff([volumes[i] for i in ids])
    assert steps == pytest.approx([-math.pi * (x / 2) ** 2 * 10 for x in d], rel=1e-6)
