"""pythonocc-core / OpenCascade smoke tests on a generated box-with-hole solid."""

import ctypes
import json
import math
import re
import sys
from pathlib import Path

import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCC.Core.StlAPI import StlAPI_Writer
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

# GProp integrates planes and cylinders essentially exactly; allow round-off only.
EXACT_RTOL = 1e-9


# ---------------------------------------------------------------- helpers ---
def volume(shape) -> float:
    props = GProp_GProps()
    brepgprop.VolumeProperties(shape, props)
    return props.Mass()


def area(shape) -> float:
    props = GProp_GProps()
    brepgprop.SurfaceProperties(shape, props)
    return props.Mass()


def write_step(shape, path: Path) -> None:
    writer = STEPControl_Writer()
    assert writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write(str(path)) == IFSelect_RetDone


def sub_shapes(shape, kind) -> list:
    found = []
    explorer = TopExp_Explorer(shape, kind)
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def is_valid(shape) -> bool:
    return BRepCheck_Analyzer(shape).IsValid()


def triangulate(shape, linear_deflection: float, angular_deflection: float) -> int:
    """Mesh every face with absolute deflections; return the total triangle count."""
    mesher = BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)
    assert mesher.IsDone()
    total = 0
    for face in sub_shapes(shape, TopAbs_FACE):
        tri = BRep_Tool.Triangulation(topods.Face(face), TopLoc_Location())
        assert tri is not None, "face left without triangulation"
        total += tri.NbTriangles()
    return total


# ------------------------------------------------------------------ tests ---
def _occt_version_from_conda() -> str:
    records = sorted(Path(sys.prefix, "conda-meta").glob("occt-*.json"))
    assert len(records) == 1, f"expected one occt package record, found {records}"
    return json.loads(records[0].read_text(encoding="utf-8"))["version"]


def _windows_file_version(dll: Path) -> str:
    """FileVersion from a DLL's VERSIONINFO resource, e.g. '8.0.1.0'."""
    api = ctypes.windll.version
    size = api.GetFileVersionInfoSizeW(str(dll), None)
    assert size, f"no version resource in {dll}"
    buf = ctypes.create_string_buffer(size)
    assert api.GetFileVersionInfoW(str(dll), 0, size, buf)
    ptr, length = ctypes.c_void_p(), ctypes.c_uint()
    assert api.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length))
    fixed = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32 * 4)).contents
    ms, ls = fixed[2], fixed[3]  # dwFileVersionMS / dwFileVersionLS
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"


def test_import_and_versions(tmp_path):
    import OCC

    occt_version = _occt_version_from_conda()
    print(f"\npythonocc-core {OCC.VERSION}; OpenCascade {occt_version} (conda record)")
    # pythonocc-core X.Y.Z[.n] wraps OpenCascade X.Y.Z.
    assert OCC.VERSION.startswith(occt_version)

    # pythonocc has no OCCT version API; ask the loaded library itself.
    # The STEP processor stamps "Open CASCADE <major>.<minor>" into file headers.
    path = tmp_path / "version_probe.step"
    write_step(BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape(), path)
    stamp = re.search(r"'Open CASCADE (\d+\.\d+)'", path.read_text(encoding="ascii"))
    assert stamp, "OCCT version stamp missing from STEP header"
    assert occt_version.startswith(stamp.group(1) + ".")

    if sys.platform == "win32":
        dll_version = _windows_file_version(Path(sys.prefix, "Library", "bin", "TKernel.dll"))
        print(f"TKernel.dll FileVersion {dll_version}")
        assert dll_version.startswith(occt_version)


def test_solid_creation(reference):
    lx, ly, lz = reference.lx, reference.ly, reference.lz
    box = BRepPrimAPI_MakeBox(lx, ly, lz).Shape()
    assert box.ShapeType() == TopAbs_SOLID
    assert is_valid(box)
    assert len(sub_shapes(box, TopAbs_FACE)) == 6
    assert volume(box) == pytest.approx(lx * ly * lz, rel=EXACT_RTOL)
    assert area(box) == pytest.approx(2 * (lx * ly + lx * lz + ly * lz), rel=EXACT_RTOL)


def test_boolean_subtraction_topology(make_part):
    part = make_part()
    assert len(sub_shapes(part, TopAbs_SOLID)) == 1
    assert len(sub_shapes(part, TopAbs_SHELL)) == 1

    surface_types = [
        BRepAdaptor_Surface(topods.Face(f)).GetType() for f in sub_shapes(part, TopAbs_FACE)
    ]
    assert surface_types.count(GeomAbs_Plane) == 6
    assert surface_types.count(GeomAbs_Cylinder) == 1
    assert len(surface_types) == 7


def test_brep_validity(make_part):
    part = make_part()
    assert is_valid(part)
    shell = topods.Shell(sub_shapes(part, TopAbs_SHELL)[0])
    assert BRep_Tool.IsClosed(shell)


def test_analytical_volume_and_area(make_part, reference):
    part = make_part()
    assert volume(part) == pytest.approx(reference.volume, rel=EXACT_RTOL)
    assert area(part) == pytest.approx(reference.area, rel=EXACT_RTOL)


def test_step_export_and_reimport(make_part, reference, tmp_path):
    part = make_part()
    path = tmp_path / "box_with_hole.step"

    write_step(part, path)
    assert path.stat().st_size > 0
    assert path.read_text(encoding="ascii", errors="replace").startswith("ISO-10303-21;")

    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    assert reader.TransferRoots() >= 1
    loaded = reader.OneShape()

    assert is_valid(loaded)
    assert len(sub_shapes(loaded, TopAbs_SOLID)) == 1
    assert len(sub_shapes(loaded, TopAbs_FACE)) == 7
    # STEP stores geometry in text with finite precision.
    assert volume(loaded) == pytest.approx(reference.volume, rel=1e-7)
    assert area(loaded) == pytest.approx(reference.area, rel=1e-7)


@pytest.mark.parametrize(
    ("linear_deflection", "angular_deflection"),
    [(0.5, 0.5), (0.01, 0.1)],
    ids=["coarse", "fine"],
)
def test_stl_export_controlled_tessellation(
    make_part, reference, tmp_path, linear_deflection, angular_deflection
):
    part = make_part()
    n_triangles = triangulate(part, linear_deflection, angular_deflection)

    # The hole is approximated by a polygon inscribed in the circle; the number
    # of segments follows from both deflection limits (chord sag and angle).
    r = reference.hole_radius
    max_step = min(2 * math.acos(1 - linear_deflection / r), angular_deflection)
    min_segments = math.ceil(2 * math.pi / max_step)
    # Two triangles per lateral segment, plus the two box caps that border them.
    assert n_triangles >= 2 * min_segments

    path = tmp_path / f"box_with_hole_{linear_deflection}.stl"
    writer = StlAPI_Writer()
    writer.SetASCIIMode(False)
    assert writer.Write(part, str(path))
    # Binary STL layout: 80-byte header + uint32 count + 50 bytes per triangle.
    assert path.stat().st_size == 84 + 50 * n_triangles


def test_tessellation_refinement_is_monotonic(make_part):
    coarse = triangulate(make_part(), 0.5, 0.5)
    fine = triangulate(make_part(), 0.01, 0.1)
    assert fine > coarse
