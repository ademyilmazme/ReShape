"""When a face of the edited part may be of another kind than it was in the hot part."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder

from reshape.kernel import ShapeHandle
from reshape.native.verify import _strict, kinds


@pytest.fixture(scope="module")
def rim():
    return ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(10.0, 5.0).Shape(), "test:rim")


@pytest.fixture(scope="module")
def coned():
    return ShapeHandle.from_shape(BRepPrimAPI_MakeCone(10.0, 10.05, 5.0).Shape(), "test:coned")


def _s5(back, hot, cold):
    got = _strict(back, SimpleNamespace(reference=hot, shape=cold), set())
    return next(c["status"] for c in got["criteria"] if c["id"] == "S5"), got["other_kinds"]


def test_a_rim_that_the_cold_shape_has_as_a_cylinder_must_not_become_a_cone(rim, coned):
    assert _s5(coned, rim, rim) == ("fail", [])


def test_a_rim_that_is_coned_in_the_cold_shape_may_be_a_cone(rim, coned):
    assert _s5(coned, rim, coned) == ("pass", ["cylinder -> cone"])
    types, said = kinds(coned, SimpleNamespace(reference=rim, shape=coned))
    assert sorted(types) == sorted(rim.index.surface_types)
    assert len(said) == 1


def test_faces_of_the_same_kinds_are_left_alone(rim, coned):
    assert _s5(rim, rim, coned) == ("pass", [])
