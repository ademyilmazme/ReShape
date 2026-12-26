"""A face's surface as a wider face of its own: it holds the face and goes on beyond its rim."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)

from reshape.kernel import BRepDistance, ShapeHandle
from reshape.kernel.facegeom import edge_points
from reshape.kernel.facepoints import solid_points
from reshape.kernel.wider import wider_face

SHAPES = {
    "box": lambda: BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape(),
    "cylinder": lambda: BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape(),
    "part of a cylinder": lambda: BRepPrimAPI_MakeCylinder(10.0, 30.0, 2.0).Shape(),
    "cone": lambda: BRepPrimAPI_MakeCone(10.0, 2.0, 30.0).Shape(),
    "sphere": lambda: BRepPrimAPI_MakeSphere(10.0, -0.8, 1.1, 2.0).Shape(),
    "torus": lambda: BRepPrimAPI_MakeTorus(20.0, 5.0, 1.5).Shape(),
}


def _rim(handle, k):
    own = [e for e, f in enumerate(handle.index.edge_faces) if k in f and len(set(f)) == 2]
    return np.concatenate([edge_points(handle, e, 9)[1] for e in own])


@pytest.mark.parametrize("spline", [False, True])
@pytest.mark.parametrize("name", SHAPES)
def test_the_wider_face_holds_the_face_and_goes_on_around_it(name, spline):
    shape = SHAPES[name]()
    if spline:
        shape = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    solid = ShapeHandle.from_shape(shape, name)
    on = solid_points(solid, 300, least=8)
    for k in range(len(solid.index.faces)):
        wide = wider_face(solid, k)
        assert wide is not None
        own = on.points[on.faces == k]
        engine = BRepDistance(wide)
        assert engine.distance(own).distance.max() <= 1e-6
        rim = _rim(solid, k)
        got = engine.distance(rim)
        assert got.distance.max() <= 1e-6
        assert np.all(got.face == 0)  # the rim of the face lies inside, not on the new rim


def test_a_closed_face_stays_closed():
    tube = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape(), "tube")
    wall = tube.index.surface_types.index("cylinder")
    wide = wider_face(tube, wall, 0.2)
    a = np.linspace(0.0, 2.0 * math.pi, 40)
    ring = np.column_stack([10.0 * np.cos(a), 10.0 * np.sin(a), np.full(40, 35.5)])
    assert BRepDistance(wide).distance(ring).distance.max() <= 1e-9
    ring[:, 2] = 36.5  # 30 and a fifth more ends at 36
    assert BRepDistance(wide).distance(ring).distance.min() == pytest.approx(0.5)


def test_a_cone_does_not_go_on_beyond_its_tip():
    cone = ShapeHandle.from_shape(BRepPrimAPI_MakeCone(10.0, 0.5, 30.0).Shape(), "cone")
    wall = cone.index.surface_types.index("cone")
    wide = solid_points(wider_face(cone, wall, 0.5), 500)
    assert wide.points[:, 2].max() < 30.0 * 10.0 / 9.5
