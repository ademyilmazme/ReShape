"""The freedom that the relations and dimensions of a sketch leave."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import BSpline
from sketches import ALL, E, S, dimension, line, plate, relation

from reshape.native.records import Curve, Relation
from reshape.native.sketchspace import SketchSpace


def _shapes(space, amounts):
    x = space.solved(np.asarray(amounts, float))
    assert x is not None
    return {c["key"]: c["shape"] for c in space.shapes(x, every=True)}


def test_the_free_motions_are_all_there_are_and_keep_every_relation():
    space = SketchSpace(plate())
    slopes = space._slopes(space.x0)
    assert space.size == len(space.x0) - np.linalg.matrix_rank(slopes, 1e-9) == 8
    assert np.abs(slopes @ space.motions).max() <= 1e-12
    assert {key for key, _ in space.leads} >= {"s"}  # the poles inside the spline lead


def test_what_the_curves_show_is_given_up_only_by_motions_of_its_own():
    """The rounded plate without the relations that make it upright and smooth."""
    chain = [r for r in plate().relations if r.kind == "Coincident"]
    space = SketchSpace(plate(relations=chain, dimensions=()))
    slopes = space._slopes(space.x0)
    assert space.size == len(space.x0) - np.linalg.matrix_rank(slopes, 1e-9)
    assert np.linalg.matrix_rank(space.motions, 1e-9) == space.size  # nothing is lost by the split
    assert np.abs(slopes @ space.motions).max() <= 1e-12
    shown = np.abs(space._slopes(space.x0, space.shown) @ space.motions).max(axis=0) > 1e-9
    n = int((~shown).sum())
    assert shown.tolist() == [False] * n + [True] * (space.size - n)
    # a, b, d are level or upright, and the arc is tangent to b and d
    assert space.size - n == 5
    # the motions that come first widen the plate and leave it a rounded rectangle
    amounts = np.zeros(space.size)
    amounts[:n] = 0.3
    got = _shapes(space, amounts)
    assert got["b"]["start"][0] == pytest.approx(got["b"]["end"][0], abs=1e-9)
    assert got["d"]["start"][1] == pytest.approx(got["d"]["end"][1], abs=1e-9)


def test_equal_radii_and_common_centres_are_seen():
    def arc(key, center, radius, first, last):
        return Curve(key, "arc", {"center": center, "radius": radius, "first": first, "last": last,
                                  "x_axis": [1.0, 0.0], "y_axis": [0.0, 1.0]})  # fmt: skip

    curves = (arc("a", [0.0, 0.0], 3.0, 0.0, 1.0), arc("b", [9.0, 0.0], 3.0, 0.0, 1.0),
              arc("c", [9.0, 0.0], 4.0, 0.0, 1.0))  # fmt: skip
    space = SketchSpace(plate(curves=curves, relations=(), dimensions=()))
    assert len(space.shown) == 3  # one radius, two numbers of a centre
    assert space.size == 15


def test_a_large_motion_is_put_back_onto_the_relations():
    space = SketchSpace(plate())
    got = _shapes(space, np.full(space.size, 0.7))
    a, b, c, d, s = (got[k] for k in "abcds")
    assert (a["start"], a["end"][1], a["end"][0]) == ([0.0, 0.0], 0.0, pytest.approx(40.0))
    assert a["end"] == pytest.approx(b["start"])
    assert (b["end"][0], c["radius"]) == (pytest.approx(40.0), pytest.approx(5.0))
    assert c["center"] == pytest.approx([35.0, b["end"][1]])
    assert d["end"] == pytest.approx(s["poles"][0])
    assert (d["start"][1], s["poles"][-1]) == (pytest.approx(d["end"][1]), pytest.approx([0, 0]))
    assert d["end"][1] != pytest.approx(20.0)  # the height is free


def test_a_dimension_that_only_follows_holds_nothing():
    held = plate(dimensions=(*plate().dimensions, dimension("ParallelDim", "H", ("b", ALL))))
    loose = replace(held, dimensions=(*plate().dimensions,
                                      dimension("ParallelDim", "H", ("b", ALL),
                                                state="Reference")))  # fmt: skip
    assert SketchSpace(held).size == 7
    assert SketchSpace(loose).size == 8


def test_curves_in_a_relation_that_is_not_known_do_not_move():
    space = SketchSpace(plate(relations=(*plate().relations, relation("Mirror", ("s", ALL)))))
    got = _shapes(space, np.full(space.size, 0.5))
    assert got["s"]["poles"][2] == [-3.0, 9.0]
    assert got["d"]["end"] == pytest.approx([0.0, 20.0])
    assert "Mirror" in space.why["s"]


def test_kinds_of_curves_that_cannot_be_moved_say_so():
    astray = Curve("t", "spline", {"poles": [[0.0, 0.0], [1.0, 1.0]], "degree": 1,
                                   "knots": [0.0, 0.0, 1.0, 1.0], "points": [[0.0, 0.5]]})
    space = SketchSpace(plate(curves=(*plate().curves, astray, Curve("e", "ellipse", None))))
    assert set(space.why) == {"t", "e"}


def _through(points):
    """What NX 2506 makes of points: degree 3, chord length for parameters, its own knots."""
    at = np.array(points, float)
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))])
    knots = np.array([0.0] * 4 + [0.5] * (len(at) > 4) + [1.0] * 4)
    basis = BSpline.design_matrix(t / t[-1], knots, 3).toarray()
    return {"points": at.tolist(), "poles": np.linalg.solve(basis, at).tolist(), "degree": 3,
            "knots": knots.tolist()}  # fmt: skip


def test_a_spline_through_points_is_moved_by_its_points():
    s = _through([[0, 0], [10, 4], [25, 6], [40, 4], [55, 1]])
    assert np.round(s["poles"][2], 4).tolist() == [27.4851, 8.511]  # as NX has it
    curves = (Curve("s", "spline", s), line("d", (55, 1), (0, -3)))
    joint = Relation("Coincident", (("s", "SplineDefiningPoint", 5), ("d", S, 0)))
    space = SketchSpace(plate(curves=curves, relations=(joint,), dimensions=()))
    assert space.size == 12
    move = [0.5 if key == "s" else 0.0 for key, _ in space.leads]
    got = _shapes(space, move)
    curve = BSpline(np.array(s["knots"]), np.array(got["s"]["poles"]), 3)
    for q in got["s"]["points"]:
        t = np.linspace(0, 1, 20001)
        assert np.linalg.norm(curve(t) - q, axis=1).min() <= 2e-3
    assert got["d"]["start"] == pytest.approx(got["s"]["points"][-1])


def test_a_spline_through_points_keeps_its_direction_at_a_tangent_line():
    s = _through([[0, 0], [10, 0.5], [25, 3], [40, 4], [55, 1]])
    d = np.subtract(s["poles"][0], s["poles"][1])
    curves = (Curve("s", "spline", s), line("d", (20 * d / np.linalg.norm(d)).tolist(), (0, 0)))
    relations = (Relation("Coincident", (("s", "SplineDefiningPoint", 1), ("d", E, 0))),
                 relation("Tangent", ("s", ALL), ("d", ALL)))  # fmt: skip
    space = SketchSpace(plate(curves=curves, relations=relations, dimensions=()))
    assert not space.why
    got = _shapes(space, np.linspace(-0.4, 0.5, space.size))
    one = np.subtract(got["s"]["poles"][1], got["s"]["poles"][0])
    two = np.subtract(got["d"]["end"], got["d"]["start"])
    assert abs(np.cross(np.append(one, 0), np.append(two, 0))[2]) <= 1e-7 * np.linalg.norm(two)


def test_a_point_moves_freely_in_both_directions():
    sketch = plate(curves=(Curve("p", "point", {"start": [3.0, 4.0]}),), relations=(),
                   dimensions=())  # fmt: skip
    space = SketchSpace(sketch)
    assert _shapes(space, [0.1, -0.2])["p"]["start"] == pytest.approx([3.1, 3.8])


def test_equal_lines_stay_equal():
    sketch = plate(curves=(line("a", (0, 0), (10, 0)), line("b", (0, 5), (6, 13))),
                   relations=(relation("EqualLength", ("a", ALL), ("b", ALL)),
                              relation("Fixed", ("b", S))), dimensions=())  # fmt: skip
    assert SketchSpace(sketch).size == 3  # b is held, a may turn and move but not grow
    got = _shapes(SketchSpace(sketch), [0.5, 0.4, 0.3])["a"]
    assert np.hypot(*np.subtract(got["end"], got["start"])) == pytest.approx(10.0)


def test_bending_is_what_neighbouring_poles_do_differently():
    sketch = plate(curves=(plate().curves[-1],), relations=(), dimensions=())
    space = SketchSpace(sketch)
    bends = space.bends()
    assert bends.shape == (6, space.size)
    slide = np.array([1.0 if k % 2 == 0 else 0.0 for _, k in space.leads])
    assert np.abs(bends @ slide).max() <= 1e-12  # all poles together: no bending
