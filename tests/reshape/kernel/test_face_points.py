"""Points drawn on the faces of a solid without a mesh (report 40): on the faces, evenly by area,
with outward normals, on every face however small, and enough to notice a wrong face."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_OUT
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle
from reshape.kernel.facepoints import solid_points
from reshape.kernel.history_build import compare_solids
from reshape.kernel.queries import BRepDistance


def _handle(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(topods.Solid(shape) if shape.ShapeType() == 2 else shape, "test")


def _plate(radius: float = 6.0):
    """A plate of 40 x 30 x 5 with a hole through it."""
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, -1), gp_Dir(0, 0, 1)), radius, 7.0)
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(40.0, 30.0, 5.0).Shape(), hole.Shape()).Shape()


@pytest.mark.parametrize("make", [
    _plate, lambda: BRepPrimAPI_MakeTorus(20.0, 6.0).Shape(),
    lambda: BRepPrimAPI_MakeSphere(9.0).Shape(),
    lambda: BRepAlgoAPI_Fuse(BRepPrimAPI_MakeBox(20.0, 20.0, 10.0).Shape(),
                             BRepPrimAPI_MakeSphere(gp_Pnt(10, 10, 10), 6.0).Shape()).Shape(),
], ids=["plate", "torus", "sphere", "dome"])  # fmt: skip
def test_the_points_are_on_the_faces_and_the_normals_point_outwards(make):
    solid = _handle(make())
    s = solid_points(solid, 600)
    assert BRepDistance(solid).distance(s.all).distance.max() < 1e-7
    assert np.abs(np.linalg.norm(s.normals, axis=1) - 1.0).max() < 1e-12
    inside = BRepClass3d_SolidClassifier(solid.shape)
    for p, n in zip(s.points[::7], s.normals[::7], strict=True):
        for way, state in ((0.01, TopAbs_OUT), (-0.01, TopAbs_IN)):
            inside.Perform(gp_Pnt(*(p + way * n)), 1e-7)
            assert inside.State() == state
    assert s.bare == ()


def test_the_points_are_spread_by_area():
    s = solid_points(_handle(_plate()), 4000)
    top = np.flatnonzero((s.normals[:, 2] > 0.999) & (s.points[:, 2] > 4.999))
    share = (40 * 30 - np.pi * 36) / (2 * (40 * 30 - np.pi * 36) + 2 * 5 * 70 + 2 * np.pi * 6 * 5)
    assert abs(len(top) / len(s.points) - share) < 0.02
    quarter = (s.points[top, 0] < 20) & (s.points[top, 1] < 15)
    assert abs(quarter.mean() - 0.25) < 0.05
    assert np.linalg.norm(s.points[top, :2] - [20, 15], axis=1).min() > 6.0 - 1e-9
    sphere = solid_points(_handle(BRepPrimAPI_MakeSphere(9.0).Shape()), 4000)
    cap = (sphere.points[:, 2] > 4.5).mean()  # by area a quarter; by (u, v) a third
    assert abs(cap - 0.25) < 0.03


def test_every_face_gets_points_however_small():
    """A pin of 0.02 mm on a plate of 200 mm: its faces are a millionth of the area."""
    pin = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(50, 50, 9.9), gp_Dir(0, 0, 1)), 0.02, 0.13)
    plate = BRepPrimAPI_MakeBox(200.0, 200.0, 10.0)
    s = solid_points(_handle(BRepAlgoAPI_Fuse(plate.Shape(), pin.Shape()).Shape()), 500)
    assert np.bincount(s.faces, minlength=8).min() >= 4
    assert len(np.unique(s.faces)) == 8


def test_a_deviation_of_one_small_face_is_noticed():
    """The same plate with a hole 0.05 mm wider: 3 % of its area is off."""
    a, b = _handle(_plate(6.0)), _handle(_plate(6.05))
    same = compare_solids(a, _handle(_plate(6.0)))
    assert same["distance_mm"] < 1e-9
    assert same["volume_rel_diff"] < 1e-12
    other = compare_solids(a, b)
    assert other["distance_mm"] == pytest.approx(0.05, abs=1e-6)
