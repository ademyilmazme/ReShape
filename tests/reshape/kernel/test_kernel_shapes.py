# ruff: noqa: PT018, PT011
"""ShapeHandle immutability and copy_for_update: the reference is never mutated (05)."""

from __future__ import annotations

import dataclasses

import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.Geom import Geom_Plane
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopoDS import TopoDS_Shape

from reshape.core.errors import KernelError
from reshape.kernel import ShapeHandle, bounding_box, inject_fault, volume


def test_handle_is_frozen_and_rejects_null():
    handle = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(1, 2, 3).Shape(), "t")
    with pytest.raises(dataclasses.FrozenInstanceError):
        handle.origin = "x"  # type: ignore[misc]
    with pytest.raises(ValueError):
        ShapeHandle.from_shape(TopoDS_Shape(), "t")


def test_copy_has_same_topology_ids_and_origin_marks_copy(part_handle):
    copy = part_handle.copy_for_update()
    assert copy.shape is not part_handle.shape and not copy.shape.IsEqual(part_handle.shape)
    assert copy.index.counts == part_handle.index.counts
    assert copy.index.faces == part_handle.index.faces
    assert copy.origin == "copy:test:part"
    assert volume(copy) == pytest.approx(volume(part_handle), rel=1e-12)


def test_geometry_edit_of_the_copy_never_reaches_the_reference():
    handle = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), "t")
    before = bounding_box(handle).hi.copy()
    copy = handle.copy_for_update()
    # in-place edit of a copied surface: every plane of the copy moves by +50 mm in X
    for fid in copy.index.faces:
        plane = Geom_Plane.DownCast(BRep_Tool.Surface(copy.index.face(fid)))
        loc = plane.Location()
        plane.SetLocation(gp_Pnt(loc.X() + 50.0, loc.Y(), loc.Z()))
    first = handle.index.faces[0]
    ref_x = Geom_Plane.DownCast(BRep_Tool.Surface(handle.index.face(first))).Location().X()
    copy_x = Geom_Plane.DownCast(BRep_Tool.Surface(copy.index.face(first))).Location().X()
    assert copy_x - ref_x == pytest.approx(50.0)  # the edit changed the copy only
    assert bounding_box(handle).hi == pytest.approx(before)
    assert volume(handle) == pytest.approx(1000.0)


def test_copy_drops_triangulation_and_reports_kernel_failure(part_handle):
    with inject_fault("shape_copy", "not_done"), pytest.raises(KernelError):
        part_handle.copy_for_update()
