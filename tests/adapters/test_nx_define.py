"""How a sketch is defined inside Siemens NX, with an NX that is not there (report 40)."""

from __future__ import annotations

import math
import types
from unittest.mock import MagicMock

import pytest

FRAME = {"origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "x_dir": [1.0, 0.0, 0.0]}


def _line(a, b):
    return {"kind": "line", "start": list(a), "end": list(b)}


def _arc(a, b, centre):
    return {"kind": "arc", "start": list(a), "end": list(b), "center": list(centre),
            "radius": math.dist(a, centre)}  # fmt: skip


def _circle(centre, radius):
    return {"kind": "circle", "center": list(centre), "radius": radius}


def _polygon(*p):
    return [_line(a, b) for a, b in zip(p, p[1:] + p[:1], strict=True)]


def _rounded(x, y, w, h, r):
    p = [(x + r, y), (x + w - r, y), (x + w, y + r), (x + w, y + h - r),
         (x + w - r, y + h), (x + r, y + h), (x, y + h - r), (x, y + r)]  # fmt: skip
    c = [(x + w - r, y + r), (x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r)]
    pairs = [(_line(p[2 * i], p[2 * i + 1]), _arc(p[2 * i + 1], p[(2 * i + 2) % 8], c[i]))
             for i in range(4)]  # fmt: skip
    return [s for pair in pairs for s in pair]


def _pillow(x, y):
    """Four arcs that almost touch where they meet: a window of 10 x 5 with bulging sides."""
    a, b, c, d = (x, y), (x + 10.0, y), (x + 10.0, y + 5.0), (x, y + 5.0)
    return [_arc(a, b, (x + 5.0, y - 1.5)), _arc(b, c, (x + 12.5, y + 2.5)),
            _arc(c, d, (x + 5.0, y + 7.5)), _arc(d, a, (x - 2.4, y + 2.5))]  # fmt: skip


def _slanted_slot():
    d = (math.cos(0.5), math.sin(0.5))
    a, b, c, e = ([3 + s * d[0] - r * d[1], 1 + s * d[1] + r * d[0]]
                  for s, r in ((0, -1), (8, -1), (8, 1), (0, 1)))  # fmt: skip
    ends = [3 + 8 * d[0], 1 + 8 * d[1]], [3.0, 1.0]
    return [_line(a, b), _arc(b, c, ends[0]), _line(c, e), _arc(e, a, ends[1])]


def _sketch(journal, loops):
    """A sketch that takes every relation and dimension: (it, its curves, what is still free)."""
    sketch, number = MagicMock(), iter(range(1000))
    sketch.shapes = [[dict(s, middle=s["start"]) if s["kind"] == "arc" else s for s in loop]
                     for loop in loops]  # fmt: skip

    def dimension(*args):
        e = types.SimpleNamespace(Name=f"p{next(number)}", Value=1.0)
        return types.SimpleNamespace(AssociatedExpression=e, AssociatedDimension=e)

    for name in ("CreateDimension", "CreateDiameterDimension", "CreateRadialDimension"):
        getattr(sketch, name).side_effect = dimension
    journal["shapes_of"] = lambda sketch, frame, loops: sketch.shapes
    curves = [[object() for _ in loop] for loop in loops]
    return sketch, curves, journal["Freedom"](loops)


def _part():
    part = MagicMock()
    part.Expressions.Rename.side_effect = lambda e, name: setattr(e, "Name", name)
    return part


@pytest.mark.parametrize(
    ("loops", "free", "left"),
    [([_polygon((1, 1), (5, 1), (5, 3), (1, 3))], 8, 4),
     ([_polygon((0, 0), (4, 0), (5, 1), (5, 3), (0, 3))], 10, 6),
     ([_rounded(2.0, 3.0, 10.0, 6.0, 1.0)], 20, 5),
     ([_rounded(2.0, 3.0, 10.0, 6.0, 1.0), [_circle((5, 5), 1.0)]], 23, 8),
     ([_slanted_slot()], 10, 5)],
    ids=["rectangle", "chamfered", "rounded", "rounded with a hole", "slanted slot"],
)  # fmt: skip
def test_only_relations_that_say_something_new_are_made(journal, loops, free, left):
    sketch, curves, freedom = _sketch(journal, loops)
    assert freedom.left == free
    relations = journal["Relations"](sketch, FRAME, loops, curves, freedom)
    assert (freedom.left, relations.refused) == (left, [])
    asked = [n for n, *_ in sketch.method_calls if n.startswith("Create")]
    assert len(asked) == relations.made == free - left


def test_a_rounded_rectangle_gets_the_dimensions_that_people_expect(journal):
    loops = [_rounded(2.0, 3.0, 10.0, 6.0, 1.0), [_circle((5.0, 5.0), 0.5)]]
    sketch, curves, freedom = _sketch(journal, loops)
    relations = journal["Relations"](sketch, FRAME, loops, curves, freedom)
    sizes = journal["Dimensions"](_part(), sketch, FRAME, loops, curves, freedom, "Base", False, {})
    sizes.radii(relations.rounds)
    sizes.lines()
    sizes.centres(relations.centres)
    sizes.corners()
    assert list(sizes.made) == [f"Base_{n}" for n in (
        "R1", "D1", "X0", "Width", "Y0", "Length", "C1_X", "C1_Y")]  # fmt: skip
    assert freedom.left == 0


def test_what_lies_on_the_axis_is_tied_to_it(journal):
    loops = [_polygon((0, 0), (4, 0), (4, 3), (0, 3))]
    sketch, curves, freedom = _sketch(journal, loops)
    journal["Relations"](sketch, FRAME, loops, curves, freedom)
    sizes = journal["Dimensions"](_part(), sketch, FRAME, loops, curves, freedom, "Base", False, {})
    sizes.lines()
    assert list(sizes.made) == ["Base_Width", "Base_Length"]
    assert sketch.CreatePointOnCurveConstraint.call_count == 2
    assert freedom.left == 0


def test_a_profile_with_a_spline_has_no_relations(journal):
    curve = {"kind": "spline", "start": [0, 0], "end": [1, 0]}
    loops = [[curve, _line((1, 0), (0, 0))]]
    sketch, curves, freedom = _sketch(journal, loops)
    relations = journal["Relations"](sketch, FRAME, loops, curves, freedom)
    assert (relations.made, freedom.left) == (0, 0)


# -- does it follow? ---------------------------------------------------------------------------
def _rubber(journal, rule):
    """A plate 40 x 20 whose curves ``rule`` makes of its two dimensions."""
    start = {"B_Width": 40.0, "B_Length": 20.0}
    values = {n: types.SimpleNamespace(RightHandSide=str(v)) for n, v in start.items()}
    session = MagicMock()
    session.UpdateManager.DoUpdate.return_value = 0

    def undo(*args):
        for n, v in start.items():
            values[n].RightHandSide = str(v)

    def shapes(*args):
        w, h = rule(*(float(values[n].RightHandSide) for n in start))
        return [_polygon((0, 0), (w, 0), (w, h), (0, h))]

    session.UndoToMark.side_effect = undo
    part = MagicMock()
    part.Expressions.FindObject.side_effect = values.__getitem__
    journal |= {"the_session": lambda: session, "shapes_of": shapes}
    made = {"B_Width": (40.0, lambda now: now[0][0]["end"][0]),
            "B_Length": (20.0, lambda now: now[0][1]["end"][1])}  # fmt: skip
    return part, made, session


@pytest.mark.parametrize(
    ("rule", "wrong"),
    [(lambda w, h: (w, h), {}),
     (lambda w, h: (40.0, h), {"B_Width": "off by 0.4"}),  # it is ignored
     (lambda w, h: (w, h if h == 20.0 else -900.0), {"B_Length": "off by"}),  # it tears apart
     (lambda w, h: (40.0, 20.0), {"B_Width": "off by 0.4", "B_Length": "off by 0.2"})],
    ids=["follows", "ignored", "torn", "stiff"],
)  # fmt: skip
def test_the_dimensions_at_fault_are_found(journal, rule, wrong):
    part, made, session = _rubber(journal, rule)
    bad = journal["follows"](part, None, FRAME, [], made, 10.0)
    assert set(bad) == set(wrong)
    assert all(text in bad[name] for name, text in wrong.items())
    assert session.UndoToMark.call_count == session.SetUndoMark.call_count


def test_a_curve_that_jumps_is_no_good_even_if_the_numbers_are_right(journal):
    part, made, _ = _rubber(journal, lambda w, h: (w, h))
    plate = journal["shapes_of"]
    journal["shapes_of"] = lambda *a: [
        [*plate()[0], _circle((0, 0), 1.0), _line((0, 0), (0, 1 + 1e4 * (plate()[0][0]["end"][0]
                                                                         - 40.0)))]]  # fmt: skip
    bad = journal["follows"](part, None, FRAME, [], made, 10.0)
    assert list(bad) == ["B_Width"]
    assert "moves the sketch by" in bad["B_Width"]


def test_an_update_that_nx_refuses_is_the_fault_of_the_dimension(journal):
    part, made, session = _rubber(journal, lambda w, h: (w, h))
    session.UpdateManager.DoUpdate.return_value = 2
    assert journal["follows"](part, None, FRAME, [], made, 10.0) == dict.fromkeys(
        made, "NX refuses the change")  # fmt: skip


def test_without_time_nothing_counts_as_tested(journal):
    part, made, _ = _rubber(journal, lambda w, h: (40.0, h))
    bad = journal["follows"](part, None, FRAME, [], made, -1.0)
    assert set(bad) == set(made)
    assert "no time" in bad["B_Width"]


def test_loops_are_told_apart_before_their_dimensions(journal):
    """Four dimensions in three loops; those of the last do not follow."""
    asked, loop_of = [], {"R1": 0, "X0": 1, "Y0": 1, "R2": 2}
    journal |= {
        "shapes_of": lambda *a: [[_line((0, 0), (1, 0))]],
        "probe": lambda *a: asked.append(a[5]) or ("it tears" if "R2" in a[5] else ""),
    }
    made = dict.fromkeys(["R1", "R2", "X0", "Y0"], (1.0, None))
    assert journal["follows"](None, None, FRAME, [], made, 10.0, loop_of) == {"R2": "it tears"}
    assert asked[0] == ["R1", "X0", "Y0", "R2"]
    assert ["X0"] not in asked and ["Y0"] not in asked  # noqa: PT018
    asked.clear()
    loop_of["X0"] = 2
    bad = journal["follows"](None, None, FRAME, [], made, 10.0, loop_of, {2})
    assert set(bad) == {"R2", "X0"}  # they are at fault together: there is another way
    assert len(asked) == 3


def _defining(journal, *answers, states=(3,), loops=()):
    """``define`` of a rectangle when ``follows`` answers ``answers`` one after the other."""
    loops = [_polygon((1, 1), (5, 1), (5, 3), (1, 3)), *loops]
    sketch, curves, _ = _sketch(journal, loops)
    sketch.Name = "BASE_SKETCH"
    part, states, answers = _part(), iter(states), iter(answers)
    part.Sketches = [sketch]
    journal |= {
        "frame_of": lambda sketch: FRAME, "curves_of": lambda sketch, loops: curves,
        "sketch_state": lambda sketch: (next(states, 3), 0),
        "follows": lambda *a: next(answers), "the_session": MagicMock(),
    }  # fmt: skip
    return journal["define"](part, sketch, loops, "B")[1]


def test_a_dimension_at_fault_is_left_out_and_the_others_stay(journal):
    out = _defining(journal, {"B_X0": "B_X0 is then off by 3"}, {})
    assert list(out["dimensions"]) == ["B_Width", "B_Y0", "B_Length", "B_P1_X"]
    assert out["left_out"] == {"B_X0": "B_X0 is then off by 3"}
    assert (out["passes"], out["free"]) == (2, 0)


def test_a_loop_of_arcs_that_does_not_follow_is_given_by_its_corners(journal):
    plate = ["B_X0", "B_Width", "B_Y0", "B_Length"]
    centres = [f"B_C{n}_{a}" for n in range(1, 5) for a in "XY"]
    first = _defining(journal, {}, loops=[_pillow(20.0, 10.0)])
    names = [n for n in first["dimensions"] if n not in plate]
    assert names == ["B_R1", "B_R2", "B_R3", "B_R4", *centres]
    out = _defining(journal, {"B_R2": "it tears", "B_C1_X": "it tears"}, {},
                    loops=[_pillow(20.0, 10.0)])  # fmt: skip
    names = [n for n in out["dimensions"] if n not in plate]
    assert sorted(names[:8]) == [f"B_P{n}_{a}" for n in range(5, 9) for a in "XY"]
    assert names[8:] == ["B_C1_Y", "B_C2_X", "B_C3_Y", "B_C4_X"]  # the way that the ends leave
    assert set(plate) <= set(out["dimensions"])
    assert (out["left_out"], out["passes"], out["free"]) == ({}, 2, 0)


def test_what_does_not_follow_even_so_is_left_out(journal):
    again = {"B_P5_X": "it tears"}
    out = _defining(journal, {"B_R2": "it tears"}, again, {}, loops=[_pillow(20.0, 10.0)])
    assert out["left_out"] == again
    assert "B_P5_X" not in out["dimensions"]
    assert (out["passes"], out["free"]) == (3, 0)


def test_a_sketch_that_nx_calls_defined_twice_stays_without(journal):
    out = _defining(journal, states=[4] * 40)
    assert (out["dimensions"], out["relations"]) == ({}, 0)
    assert out["refused"] == ["the sketch is defined twice"]


# -- the geometry ------------------------------------------------------------------------------
def test_the_length_of_a_spline(journal):
    parabola = journal["spline_length"](2, [0, 0, 0, 1, 1, 1], [[0, 0], [0.5, 0], [1, 1]])
    assert parabola == pytest.approx((2 * math.sqrt(5) + math.asinh(2)) / 4, rel=1e-3)
    knots, poles = [0, 0, 0, 0.5, 1, 1, 1], [[0, 0], [1, 0], [3, 0], [4, 0]]
    assert journal["spline_length"](2, knots, poles) == pytest.approx(4.0, rel=1e-12)


def test_a_profile_seen_from_another_frame(journal):
    turned = {"origin": [5.0, 0.0, 0.0], "normal": [0.0, 0.0, -1.0], "x_dir": [0.0, 1.0, 0.0]}
    arc = {"kind": "arc", "start": [1, 0], "end": [0, 1], "mid": [math.sqrt(0.5)] * 2}
    now = journal["seen_from"]([[arc]], FRAME, turned)[0][0]
    assert now["start"] == pytest.approx([0.0, -4.0])
    assert now["end"] == pytest.approx([1.0, -5.0])
    assert now["center"] == pytest.approx([0.0, -5.0])
    assert now["radius"] == pytest.approx(1.0)
    p = journal["in_space"](turned, now["mid"])
    assert p == pytest.approx([math.sqrt(0.5), math.sqrt(0.5), 0.0])


def test_a_revolved_feature_is_given_a_tolerance(journal):
    """In batch NX has zero there, and never opens such a feature for editing again."""
    part, seen = MagicMock(), []
    for name in ("profile", "section_of", "axis", "combine"):
        journal[name] = MagicMock()
    journal["finish"] = lambda b, _name: seen.append(b.Tolerance)
    step = {"axis_point": [0, 0, 0], "axis_direction": [0, 0, 1], "angle_deg": 360.0,
            "operation": "new", "name": "Base"}  # fmt: skip
    journal["revolve"](part, step, None)
    assert seen == [0.01]
