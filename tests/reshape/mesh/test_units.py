"""The length unit of an STL: stated in its header, or only declared by the caller."""

from __future__ import annotations

from pathlib import Path

import pytest
import trimesh

from reshape.mesh.stl import UNIT_FACTORS, read_stl, stated_unit, unit_issues


def _stl(path: Path, header: bytes, size=(40.0, 30.0, 20.0)) -> Path:
    data = trimesh.creation.box(extents=size).export(file_type="stl")
    path.write_bytes(header[:80].ljust(80, b"\0") + data[80:])
    return path


@pytest.mark.parametrize(
    ("header", "unit"),
    [
        (b'"Design1<stl unit=MM>"', "mm"),
        (b"part units = inches", "in"),
        (b"UNIT: M", "m"),
        (b"unit='cm'", "cm"),
        (b"Units: mm exported by a scanner", "mm"),
        (b"model (unit: in), revision 3", "in"),
        (b"unit=inches scale 1", "in"),
        (b"Heat Exchange Unit: M12 Flange", None),
        (b"Unit: M flange", None),
        (b"Unit: IN-22", None),
        (b"Unit: IN718 blade", None),
        (b"Unit: In Line Pump", None),
        (b"unit: m-frame", None),
        (b"Unit: FT-100", None),
        (b"Unit: CM5", None),
        (b"unit=M3 bolt", None),
        (b"STL file is exported from Ansys Mechanical", None),
        (b"STL Exported by OpenCASCADE [www.opencascade.com]", None),
        (b"x" * 68 + b"<stl unit=MM>", None),  # 80 bytes hold only "unit=M" of it
        (b"x" * 66 + b"<stl unit=MM>", "mm"),
        (b"unit=PARSEC", None),
        (b"united m=3", None),
        (b"", None),
    ],
)
def test_header_unit(tmp_path, header, unit):
    mesh = read_stl(_stl(tmp_path / "a.stl", header))
    assert mesh.binary
    assert mesh.stated_unit == unit
    assert mesh.summary()["stated_unit"] == unit


def test_ascii_unit_only_from_the_first_line():
    assert stated_unit(b"solid part unit=M\n facet normal 0 0 1", False) == "m"
    assert stated_unit(b"solid part\n unit=M", False) is None
    assert stated_unit(b"solid part unit=M\r\n facet normal 0 0 1", False) == "m"
    assert stated_unit(b"solid Unit: M12 Flange\n facet normal 0 0 1", False) is None
    assert stated_unit(b"solid unit=m", False) == "m"
    assert stated_unit(b"solid " + b"x" * 187 + b" unit=mm\n facet", False) is None


def test_unit_issues(tmp_path):
    def codes(path, factor):
        return [i.code for i in unit_issues(read_stl(path, factor), factor)]

    stated = _stl(tmp_path / "stated.stl", b"<stl unit=MM>")
    assert codes(stated, 1.0) == []
    assert codes(stated, 1000.0) == ["UNITS.DECLARED_MISMATCH"]
    silent = _stl(tmp_path / "silent.stl", b"part", (900.0, 90.0, 20.0))
    assert codes(silent, 1.0) == []
    assert codes(silent, 1000.0) == ["UNITS.MESH_EXTENT_LARGE"]
    assert codes(silent, 1e-3) == ["UNITS.MESH_EXTENT_SMALL"]
    metres = _stl(tmp_path / "m.stl", b"unit=m", (0.2, 0.1, 0.1))
    assert codes(metres, UNIT_FACTORS["m"]) == []
    assert codes(metres, 1.0) == ["UNITS.DECLARED_MISMATCH"]
