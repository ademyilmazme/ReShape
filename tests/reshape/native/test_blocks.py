"""Definitions that can be edited in place: which there are, and what an edit of them says."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sketches import ALL, FRAME, dimension, plate
from toycad import KEYS, Flange

from reshape.native.blocks import (
    Axis,
    Direction,
    Model,
    SketchCurves,
    SketchPlane,
    Taper,
    blocks_for,
    choose,
)
from reshape.native.controls import Policy, free_numbers
from reshape.native.fit import linear
from reshape.native.records import NativeHistory
from reshape.native.sketchspace import SketchSpace


def _plate(follows="", **definition):
    """The flange's history with the plate sketch as the profile of its first feature."""
    kept = NativeHistory.from_dict(Flange().history())
    features = tuple(replace(f, definition=definition, parents=("F0",)) if f.key == "F1" else f
                     for f in kept.features)  # fmt: skip
    return replace(kept, features=features, sketches=(plate(feature="F0", follows=follows),))


def _kinds(blocks):
    return [type(b) for b in blocks]


def test_the_definitions_of_an_extrusion():
    history = _plate(direction=[0.0, 0.0, 1.0], free=True, tapered=False)
    blocks, held = blocks_for(history, range(4), Policy(), 100.0)
    assert _kinds(blocks) == [SketchCurves, SketchPlane, Direction, Taper]
    assert not held
    assert len(blocks[1].controls) == 3  # its curves can move within the plane by themselves


def test_what_follows_is_not_free():
    history = _plate(follows="EXTRUDE(7)", direction=[0.0, 0.0, 1.0], free=False, tapered=True)
    blocks, held = blocks_for(history, range(4), Policy(), 100.0)
    assert _kinds(blocks) == [SketchCurves]
    assert held["PLATE, plane"] == "it follows EXTRUDE(7)"
    assert any("direction" in name for name in held)


def test_a_protected_feature_is_left_out():
    history = _plate(direction=[0.0, 0.0, 1.0], free=True, tapered=False)
    name = next(f.title for f in history.features if f.key == "F1")
    blocks, held = blocks_for(history, range(4), Policy(protected=(name,)), 100.0)
    assert Direction not in _kinds(blocks)
    assert held[name] == "protected"


def test_a_feature_that_reaches_none_of_the_places_is_left_out():
    history = _plate(direction=[0.0, 0.0, 1.0], free=True, tapered=False)
    assert blocks_for(history, [], Policy(), 100.0)[0] == []


def test_an_axis_takes_its_profile_along():
    history = _plate(axis=[1.0, 0.0, 0.0], point=[0.0, 0.0, 0.0], free=True)
    blocks, _ = blocks_for(history, range(4), Policy(), 100.0)
    axis = next(b for b in blocks if isinstance(b, Axis))
    model = Model(history, [], [axis])
    plane, turned = model.edits(np.array([0.1, 0.0, 0.0, 0.2]))
    assert (plane["kind"], turned["kind"]) == ("plane", "axis")
    old = np.array([FRAME["origin"], FRAME["normal"]], float)
    new = np.array([plane["origin"], plane["normal"]], float)
    d0, d1 = np.array([1.0, 0.0, 0.0]), np.array(turned["axis"], float)
    # the plane lies to the axis as it did
    assert np.dot(new[1], d1) == pytest.approx(np.dot(old[1], d0), abs=1e-12)
    far = [np.linalg.norm(np.cross(o - p, d)) for o, p, d in
           ((old[0], np.zeros(3), d0), (new[0], np.array(turned["point"]), d1))]  # fmt: skip
    assert far[1] == pytest.approx(far[0], abs=1e-12)


def test_the_curves_are_drawn_on_the_plane_where_it_then_is():
    history = _plate(direction=[0.0, 0.0, 1.0], free=True, tapered=False)
    blocks, _ = blocks_for(history, range(4), Policy(), 100.0)
    model = Model(history, [], blocks[:2])
    x = np.zeros(len(model.controls))
    x[0], x[len(blocks[0].controls)] = 0.1, 0.25
    plane, sketch = model.edits(x)
    assert plane["origin"] == pytest.approx([0.0, 0.0, 5.25])
    assert sketch["frame"] == {k: plane[k] for k in ("origin", "normal", "x_dir")}
    assert model.edits(np.zeros(len(x))) == []


def test_numbers_of_a_sketch_rest_while_its_curves_are_moved():
    history = NativeHistory.from_dict(Flange().history())
    numbers, _ = free_numbers(history, Policy(), 130.0)
    sketch = plate(feature="F0", dimensions=(dimension("ParallelDim", KEYS["Rb"], ("a", ALL)),))
    free = {c.label for c in Model(history, numbers).controls}
    space = SketchCurves.of(sketch, SketchSpace(sketch), frozenset({1}))
    still = {c.label for c in Model(history, numbers, [space]).controls if c.level == 1}
    assert free - still == {"Ro", "e"}  # Rb stands on them


def _masks(n, *columns):
    return [np.isin(np.arange(n), c) for c in columns]


def test_the_block_that_lowers_the_largest_miss_is_chosen():
    a = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    m = linear(a, np.array([-0.1, -0.1, -0.3]), 0.1, [-1.0] * 3, [1.0] * 3)
    base, again, new = _masks(3, [0], [2], [1])
    start, added = choose(m, base, [again, new], 0.8)
    assert start[0] == pytest.approx(3.0, abs=1e-3)
    assert [x.block for x in added] == [1]  # the other one only repeats what is there
    assert added[0].level == pytest.approx(0.0, abs=1e-3)
    assert start[1] - added[0].square == pytest.approx(0.09, abs=1e-3)


def test_blocks_that_only_help_together_are_all_found():
    """Four sections of a blade: moving one leaves the largest miss at another."""
    a = np.kron(np.eye(4), np.ones((3, 1)))
    m = linear(a, np.full(12, -0.3), 0.1, [-1.0] * 4, [1.0] * 4)
    start, added = choose(m, np.zeros(4, bool), _masks(4, [0], [1], [2], [3]), 0.8)
    assert start[0] == pytest.approx(3.0)
    assert sorted(x.block for x in added) == [0, 1, 2, 3]
    assert added[-1].level < 0.05


def test_nothing_is_added_where_the_numbers_are_enough():
    m = linear(np.ones((3, 2)), np.full(3, -0.1), 0.1, [-1.0] * 2, [1.0] * 2)
    assert choose(m, *_masks(2, [0]), _masks(2, [1]), 0.8)[1] == []
