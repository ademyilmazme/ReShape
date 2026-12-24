"""Nodes that lie on the part are not refused, whatever the check mesh and the boxes say; nodes that
are offset still are. The chords of a bent sheet all lie on one side of its faces."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

import reshape.api as api
from reshape.core.tolerance import ToleranceSpec
from reshape.kernel import ShapeHandle, bounding_box, write_step
from reshape.kernel.sampling import area_samples
from reshape.morph import parse_nodal_text, validate, validate_nodal


def _sheet(radius, degrees, thickness, width) -> ShapeHandle:
    """A sheet bent about Y: two coaxial cylinders and four planes."""
    turn = math.radians(degrees)
    start = gp_Dir(-math.sin(turn / 2), 0, math.cos(turn / 2))
    ax = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0), start)
    outer = BRepPrimAPI_MakeCylinder(ax, radius + thickness, width, turn).Shape()
    inner = BRepPrimAPI_MakeCylinder(ax, radius, width, turn).Shape()
    return ShapeHandle.from_shape(BRepAlgoAPI_Cut(outer, inner).Shape(), "sheet")


def _field(X):
    rows = (f"{i + 1},{x!r},{y!r},{z!r},0.1,0,0" for i, (x, y, z) in enumerate(X.tolist()))
    return parse_nodal_text("# units: mm\nid,x,y,z,ux,uy,uz\n" + "\n".join(rows) + "\n", name="n")


def _on(handle, spacing):
    """Points of the faces, about ``spacing`` apart."""
    return area_samples(handle, spacing)[0]


SHEETS = [(200.0, 30.0, 3.0, 60.0), (80.0, 60.0, 2.0, 40.0), (500.0, 40.0, 2.0, 200.0)]


@pytest.mark.parametrize("size", SHEETS, ids=["R200", "R80", "R500"])
def test_exact_nodes_of_a_bent_sheet_pass(size):
    """They were refused: moved by half the height of its chords they lay nearer to the mesh."""
    sheet = _sheet(*size)
    report = validate_nodal(_field(_on(sheet, size[3] / 12.0)), sheet)
    assert report.passed
    assert report.issues == ()
    values = report.get("node_to_cad_distance").values
    assert values["median_mm"] > values["pass_tol_mm"]  # from the check mesh
    assert values["exact_max_mm"] < 1e-6


@pytest.mark.parametrize("by", [0.03, 0.3])
def test_nodes_offset_by_less_than_the_chords_are_still_refused(by):
    sheet = _sheet(*SHEETS[0])
    report = validate_nodal(_field(_on(sheet, 4.0) + [0.0, 0.0, by]), sheet)
    assert not report.passed
    assert "UNITS.COORDINATE_SYSTEM" in {i.code for i in report.issues}
    frame = report.get("coordinate_system").values
    assert np.allclose(frame["translation_estimate_mm"], [0.0, 0.0, by], atol=0.02 * by)
    exact = report.get("node_to_cad_distance").values["exact_median_mm"]
    assert exact == pytest.approx(by, rel=0.05)


def test_a_plate_shifted_in_its_plane_is_named():
    """Most of its nodes still lie on it: the median says nothing."""
    plate = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(100.0, 60.0, 2.0).Shape(), "plate")
    x, y = np.linspace(0, 100, 41), np.linspace(0, 60, 25)
    X = np.stack(np.meshgrid(x, y, [0.0, 2.0], indexing="ij"), axis=-1).reshape(-1, 3)
    assert validate_nodal(_field(X), plate).issues == ()
    report = validate_nodal(_field(X + [0.5, 0.0, 0.0]), plate)
    assert report.get("node_to_cad_distance").status == "pass"
    assert [i.code for i in report.issues] == ["UNITS.COORDINATE_SYSTEM"]


def test_a_coarse_mesh_that_stops_short_of_a_bent_end_is_no_offset():
    cylinder = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(20.0, 30.0).Shape(), "cylinder")
    turn = 2.0 * math.pi * np.arange(7) / 7
    ring = np.c_[20.0 * np.cos(turn), 20.0 * np.sin(turn)]
    X = np.vstack([np.c_[ring, np.full(7, z)] for z in (0.0, 15.0, 30.0)])
    report = validate_nodal(_field(X), cylinder)
    shift = report.get("coordinate_system").values["bbox_centre_shift_rel_diag"]
    assert shift > 1e-3
    assert report.issues == ()


def test_a_box_of_the_kernel_that_is_too_large_does_not_shift_the_part(part_handle, monkeypatch):
    """On SimJEB 220 it reaches 48 mm below the part, where nothing is but the poles of splines."""
    box = bounding_box(part_handle)
    loose = replace(box, lo=box.lo - [0.0, 0.0, 5.0])
    monkeypatch.setattr(validate, "bounding_box", lambda _part: loose)
    report = validate_nodal(_field(_on(part_handle, 3.0)), part_handle)
    assert report.issues == ()
    assert report.get("coordinate_system").values["bbox_centre_shift_rel_diag"] < 1e-3


def test_a_bent_sheet_is_morphed(tmp_path):
    sheet = _sheet(*SHEETS[1])
    write_step(sheet, tmp_path / "sheet.step")
    X = _on(sheet, 4.0)
    lift = np.c_[np.zeros(len(X)), np.zeros(len(X)), 0.4 * (X[:, 0] / 40.0) ** 2]
    field = replace(_field(X), U=lift)
    rows = "\n".join(",".join(map(repr, [int(i), *x, *u])) for i, x, u in zip(
        field.node_ids, field.X.tolist(), field.U.tolist(), strict=True))  # fmt: skip
    (tmp_path / "n.csv").write_text("# units: mm\nid,x,y,z,ux,uy,uz\n" + rows, encoding="utf-8")
    r = api.morph_cad(tmp_path / "sheet.step", tmp_path / "n.csv", tolerance=ToleranceSpec(0.1),
                      semantics="forward")  # fmt: skip
    assert r.status is api.Status.SUCCESS, [(i.code, i.message) for i in r.issues]
