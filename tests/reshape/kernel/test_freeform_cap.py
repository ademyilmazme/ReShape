"""A freeform face that closes a prism: cut off flat, and put back (report 40)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeWedge,
)
from OCC.Core.GeomAbs import GeomAbs_C2
from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt

from reshape.ir.history import FeatureHistory, HistoryFeature, Segment, Sketch, SketchPlane
from reshape.kernel.freeform_cap import freeform_faces, levelled
from reshape.kernel.history_build import ReplayError, compare_solids, flat_face_at, replay
from reshape.kernel.queries import bounding_box, volume
from reshape.kernel.shapes import ShapeHandle

A, B = 60.0, 40.0


def wave(x, y):
    return 22.0 + 1.5 * math.sin(x / 11.0) + 1.0 * math.cos(y / 9.0)


def sheet(reach):
    """A wavy surface over the plate, ``reach`` wider than it on every side."""
    n = 14
    grid = TColgp_Array2OfPnt(1, n, 1, n)
    for i, x in enumerate(np.linspace(-reach, A + reach, n), 1):
        for j, y in enumerate(np.linspace(-reach, B + reach, n), 1):
            grid.SetValue(i, j, gp_Pnt(float(x), float(y), wave(x, y)))
    surface = GeomAPI_PointsToBSplineSurface(grid, 3, 5, GeomAbs_C2, 1e-5).Surface()
    return BRepBuilderAPI_MakeFace(surface, 1e-7).Face()


def plate(block=None, hole=None):
    """A box (or ``block``) closed by the wavy surface; ``hole``: the radius of one through it."""
    block = block or BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), A, B, 60.0).Shape()
    above = BRepPrimAPI_MakePrism(sheet(5.0), gp_Vec(0, 0, 60.0)).Shape()
    out = BRepAlgoAPI_Cut(block, above).Shape()
    if hole:
        axis = gp_Ax2(gp_Pnt(20.0, 15.0, -1.0), gp_Dir(0, 0, 1))
        out = BRepAlgoAPI_Cut(out, BRepPrimAPI_MakeCylinder(axis, hole, 80.0).Shape()).Shape()
    return ShapeHandle.from_shape(out, "plate")


def base(height):
    p = [(0.0, 0.0), (A, 0.0), (A, B), (0.0, B)]
    loop = tuple(Segment("line", p[i], p[(i + 1) % 4]) for i in range(4))
    plane = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    return HistoryFeature("F1", "extrude", {"direction": [0.0, 0.0, 1.0], "distance": height},
                          Sketch(plane, (loop,)))  # fmt: skip


def closed(cap, *before):
    """The history of ``before`` and the surface of ``cap``, replayed; the volumes of its steps."""
    last = HistoryFeature("F9", "replace_face", {
        "file": "F9.step", "point": cap.point.tolist(), "normal": cap.normal.tolist()})  # fmt: skip
    volumes = {}
    history = FeatureHistory((*before, last), "extrude", {})
    return replay(history, {"F9": cap.surface}, volumes=volumes), volumes


def test_a_wavy_top_is_cut_flat_and_put_back():
    solid = plate()
    (cap,) = freeform_faces(solid)
    level = levelled(solid, cap, 0.1)
    assert level.normal.tolist() == [0.0, 0.0, 1.0]
    height = float(level.point[2])
    assert height == 10.0  # a round number well below the lowest point, 19.6
    assert volume(level.solid) == pytest.approx(A * B * height, rel=1e-9)
    again, volumes = closed(level, base(height))
    assert compare_solids(again, solid)["distance_mm"] < 1e-5
    assert volumes["F9"] == pytest.approx(volume(solid), rel=1e-6)
    assert len(again.index.faces) == 6


def test_a_hole_through_the_face_is_led_on():
    solid = plate(hole=4.0)
    level = levelled(solid, freeform_faces(solid)[0], 0.1)
    d = math.hypot(level.point[0] - 20.0, level.point[1] - 15.0)
    assert d > 4.0  # the point lies on the flat face, not in the hole
    hole = HistoryFeature("F2", "hole", {
        "entry": [20.0, 15.0, float(level.point[2])], "direction": [0.0, 0.0, -1.0], "margin": 1.0,
        "diameter": 8.0, "depth": float(level.point[2]), "through": True})  # fmt: skip
    again, _ = closed(level, base(float(level.point[2])), hole)
    assert compare_solids(again, solid)["distance_mm"] < 1e-5


def test_the_surface_reaches_beyond_the_face_so_that_walls_can_move():
    solid = plate()
    level = levelled(solid, freeform_faces(solid)[0], 0.1)
    box = bounding_box(level.surface)
    assert min(-box.lo[0], box.hi[0] - A) > 4.0
    wider = base(float(level.point[2]))
    wider.params["distance"] = 14.0  # the height of the prism does not matter
    level.point[2] = 14.0
    again, _ = closed(level, wider)
    assert compare_solids(again, solid)["distance_mm"] < 1e-5


def test_a_leaning_wall_is_no_prism():
    axes = gp_Ax2(gp_Pnt(0, B, 0), gp_Dir(0, -1, 0), gp_Dir(1, 0, 0))
    block = BRepPrimAPI_MakeWedge(axes, A, 60.0, B, 0.0, 0.0, A - 10.0, B).Shape()
    solid = plate(block)
    assert levelled(solid, freeform_faces(solid)[0], 0.1) is None


def test_a_post_beside_the_face_that_is_higher_than_the_level_is_not_cut_off():
    arm = BRepPrimAPI_MakeBox(gp_Pnt(-30, 0, 0), 30.0, B, 5.0).Shape()
    post = BRepPrimAPI_MakeBox(gp_Pnt(-30, 0, 0), 5.0, B, 40.0).Shape()
    shape = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(plate().shape, arm).Shape(), post).Shape()
    solid = ShapeHandle.from_shape(shape, "with a post")
    assert levelled(solid, freeform_faces(solid)[0], 0.1) is None


def test_a_history_without_its_surface_or_without_the_face_says_so():
    solid = plate()
    level = levelled(solid, freeform_faces(solid)[0], 0.1)
    assert flat_face_at(level.solid, level.point, level.normal, 1e-3) is not None
    assert flat_face_at(level.solid, level.point + [0, 0, 1.0], level.normal, 1e-3) is None
    with pytest.raises(ReplayError, match="F9: no flat face at"):
        closed(level, base(3.0))
    last = HistoryFeature("F9", "replace_face", {"point": [1, 1, 10], "normal": [0, 0, 1]})
    with pytest.raises(ReplayError, match="F9: surface not supplied"):
        replay(FeatureHistory((base(10.0), last), "extrude", {}))
