# ruff: noqa: PT018, PT011
"""STEP, BREP and BinTools I/O; failures are INPUT issues, never an empty shape."""

from __future__ import annotations

import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.TopLoc import TopLoc_Location

from reshape import kernel
from reshape.core.errors import InputError
from reshape.core.files import sha256_file
from reshape.kernel import (
    ShapeHandle,
    bounding_box,
    flatten_locations,
    inject_fault,
    read_brep,
    read_step,
    shape_from_bytes,
    shape_to_bytes,
    volume,
    write_brep,
    write_step,
)


def test_step_roundtrip_counts_volume_unit_and_schema(part_handle, tmp_path):
    info = write_step(part_handle, tmp_path / "out" / "p.step")  # creates the directory
    assert info.schema == "AP242DIS" and info.size_bytes > 0
    assert info.sha256 == sha256_file(tmp_path / "out" / "p.step")
    text = (tmp_path / "out" / "p.step").read_text()
    assert "AP242" in text[: text.index("DATA;")]
    imp = read_step(tmp_path / "out" / "p.step")
    assert imp.source_unit == "millimetre" and imp.source_unit_to_mm == 1.0 and not imp.issues
    assert imp.handle.index.counts == part_handle.index.counts
    assert imp.handle.index.surface_types == part_handle.index.surface_types
    assert volume(imp.handle) == pytest.approx(volume(part_handle), rel=1e-9)
    assert imp.handle.origin == f"step:{imp.source.sha256}"
    assert imp.source.name == "p.step"
    assert bounding_box(imp.handle).diagonal == pytest.approx(bounding_box(part_handle).diagonal)


def test_step_in_inches_is_converted_to_mm_and_recorded(tmp_path):
    box = BRepPrimAPI_MakeBox(25.4, 50.8, 12.7).Shape()  # 1 x 2 x 0.5 inch
    writer = STEPControl_Writer()
    Interface_Static.SetCVal("write.step.unit", "INCH")
    writer.Transfer(box, STEPControl_AsIs)
    writer.Write(str(tmp_path / "inch.step"))
    Interface_Static.SetCVal("write.step.unit", "MM")
    imp = read_step(tmp_path / "inch.step")
    assert imp.source_unit == "inch" and imp.source_unit_to_mm == 25.4
    assert [i.code for i in imp.issues] == ["INPUT.STEP_UNIT_CONVERTED"]
    bb = bounding_box(imp.handle)
    assert bb.hi - bb.lo == pytest.approx([25.4, 50.8, 12.7], rel=1e-9)


def test_step_import_failures(tmp_path):
    with pytest.raises(InputError) as missing:
        read_step(tmp_path / "missing.step")
    assert missing.value.code == "INPUT.FILE_NOT_FOUND"

    empty = tmp_path / "empty.step"
    empty.write_bytes(b"")
    with pytest.raises(InputError) as e:
        read_step(empty)
    assert e.value.code == "INPUT.EMPTY_FILE"

    garbage = tmp_path / "garbage.step"
    garbage.write_text("this is not a STEP file\n" * 20)
    with pytest.raises(InputError) as g:
        read_step(garbage)
    assert g.value.code == "INPUT.STEP_READ_FAILED" and "garbage.step" in g.value.issue.message


def test_step_without_faces_is_no_shape(tmp_path):
    writer = STEPControl_Writer()
    writer.Transfer(BRepBuilderAPI_MakeVertex(gp_Pnt(0, 0, 0)).Vertex(), STEPControl_AsIs)
    writer.Write(str(tmp_path / "vertex.step"))
    with pytest.raises(InputError) as info:
        read_step(tmp_path / "vertex.step")
    assert info.value.code == "INPUT.NO_SHAPE"


def test_step_reader_fault_becomes_input_error(part_step):
    boom = RuntimeError("OpenCASCADE Error [Standard_Failure]: injected")
    with inject_fault("step_read", boom), pytest.raises(InputError) as info:
        read_step(part_step)
    assert info.value.code == "INPUT.STEP_READ_FAILED" and "injected" in info.value.issue.message


def test_step_writer_checks_output(part_handle, tmp_path):
    boom = RuntimeError("OpenCASCADE Error [Standard_Failure]: disk")
    with inject_fault("step_write", boom), pytest.raises(kernel.guard.KernelError):
        write_step(part_handle, tmp_path / "x.step")


def test_brep_text_roundtrip(part_handle, tmp_path):
    rec = write_brep(part_handle, tmp_path / "p.brep")
    assert rec.size_bytes > 0
    back = read_brep(tmp_path / "p.brep")
    assert back.index.counts == part_handle.index.counts
    assert volume(back) == pytest.approx(volume(part_handle), rel=1e-9)


def test_brep_failures(tmp_path):
    with pytest.raises(InputError) as missing:
        read_brep(tmp_path / "none.brep")
    assert missing.value.code == "INPUT.FILE_NOT_FOUND"
    bad = tmp_path / "bad.brep"
    bad.write_text("garbage garbage")
    with pytest.raises(InputError) as info:
        read_brep(bad)
    assert info.value.code == "INPUT.BREP_READ_FAILED"


def test_bintools_roundtrip_without_triangulation(part_handle):
    data = shape_to_bytes(part_handle)
    back = shape_from_bytes(data, "worker")
    assert back.origin == "worker"
    assert back.index.counts == part_handle.index.counts
    assert volume(back) == pytest.approx(volume(part_handle), rel=1e-9)


def test_bintools_drops_triangulation_and_is_smaller():
    box = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
    BRepMesh_IncrementalMesh(box, 0.1)
    handle = ShapeHandle.from_shape(box, "t")
    assert BRep_Tool.Triangulation(handle.index.face(handle.index.faces[0]), TopLoc_Location())
    data = shape_to_bytes(handle)
    back = shape_from_bytes(data)
    face = back.index.face(back.index.faces[0])
    assert BRep_Tool.Triangulation(face, TopLoc_Location()) is None
    from OCC.Core.BinTools import bintools

    assert len(data) < len(bintools.Write(box))  # the default writer keeps the triangulation


def test_bintools_garbage_is_an_input_error():
    with pytest.raises(InputError) as info:
        shape_from_bytes(b"definitely not a shape")
    assert info.value.code == "INPUT.BREP_READ_FAILED"
    with pytest.raises(InputError):
        shape_from_bytes(b"")


def test_flatten_locations_bakes_a_moved_shape():
    box = BRepPrimAPI_MakeBox(1, 2, 3).Shape()
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(100, 0, 0))
    moved = box.Moved(TopLoc_Location(trsf))
    flat, changed = flatten_locations(moved)
    assert changed
    handle = ShapeHandle.from_shape(flat, "t")
    assert all(handle.index.face(f).Location().IsIdentity() for f in handle.index.faces)
    bb = bounding_box(handle)
    assert bb.lo == pytest.approx([100, 0, 0]) and bb.hi == pytest.approx([101, 2, 3])
    assert volume(handle) == pytest.approx(6.0)
    same, changed_again = flatten_locations(flat)
    assert not changed_again and same is flat
