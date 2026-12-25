"""The feature history of a solid that a freeform face closes (report 40)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.GeomAbs import GeomAbs_C2
from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt

from reshape.kernel import ShapeHandle, read_step
from reshape.kernel.history_build import compare_solids, replay, solids_of
from reshape.recon.parametric import build_history, write_outputs
from reshape.recon.parametric_freeform import closed_by_surface

A, B, TOL = 60.0, 40.0, 0.1


def _wave(height, reach=5.0):
    """A wavy surface at ``height``, ``reach`` wider than the plate on every side."""
    n = 14
    grid = TColgp_Array2OfPnt(1, n, 1, n)
    for i, x in enumerate(np.linspace(-reach, A + reach, n), 1):
        for j, y in enumerate(np.linspace(-reach, B + reach, n), 1):
            z = height + 1.5 * math.sin(x / 11.0) + math.cos(y / 9.0)
            grid.SetValue(i, j, gp_Pnt(float(x), float(y), z))
    surface = GeomAPI_PointsToBSplineSurface(grid, 3, 5, GeomAbs_C2, 1e-5).Surface()
    return BRepBuilderAPI_MakeFace(surface, 1e-7).Face()


def _plate(below=False):
    """A block with a hole that a wavy face closes, and from below another one."""
    out = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), A, B, 60.0).Shape()
    tools = [BRepPrimAPI_MakePrism(_wave(40.0), gp_Vec(0, 0, 60.0)),
             BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, -1), gp_Dir(0, 0, 1)), 4.0, 80.0)]
    if below:
        tools.append(BRepPrimAPI_MakePrism(_wave(8.0), gp_Vec(0, 0, -60.0)))
    for tool in tools:
        out = BRepAlgoAPI_Cut(out, tool.Shape()).Shape()
    return ShapeHandle.from_shape(out, "plate")


def _kinds(history):
    return [f.kind for f in history.features]


def test_no_face_is_tried_when_the_time_is_up():
    assert closed_by_surface(_plate(), TOL, lambda _: 1 / 0, lambda: True) is None


def test_the_prism_is_native_and_the_surface_its_last_feature(tmp_path):
    S = _plate()
    found = build_history(S, tolerance_mm=TOL)
    h = found.history
    assert (_kinds(h), h.base) == (["extrude", "hole", "replace_face"], "extrude")
    assert (h.verified, h.parametric) == (True, True)
    assert h.verification["distance_mm"] < 1e-4
    assert list(h.verification["volumes_mm3"]) == ["F1", "F2", "F3"]
    assert h.source["faces"] == len(S.index.faces) == 7
    last = h.features[-1]
    assert last.params["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)
    # what is written is enough to build it again
    paths = write_outputs(found, tmp_path)
    assert paths["F3"].name == h.files["F3"] == last.params["file"]
    assert json.loads(paths["history"].read_text())["features"][-1]["kind"] == "replace_face"
    sheet = read_step(paths["F3"]).handle
    again = replay(h, {"F3": sheet}, edge_tol_mm=0.2)
    assert compare_solids(again, S)["distance_mm"] < 1e-4
    solid, n = solids_of(read_step(paths["solid"]).handle)
    assert n == 1
    assert compare_solids(solid, S)["distance_mm"] < 1e-4


def test_a_solid_between_two_surfaces_has_both():
    S = _plate(below=True)
    h = build_history(S, tolerance_mm=TOL).history
    assert _kinds(h) == ["extrude", "hole", "replace_face", "replace_face"]
    assert h.verified
    assert h.verification["distance_mm"] < 1e-4
    assert [f.params["normal"][2] for f in h.features[-2:]] in ([1.0, -1.0], [-1.0, 1.0])
    assert len(set(h.files.values())) == 3  # the solid and the two surfaces


def test_a_surface_with_a_step_in_it_leaves_an_imported_body():
    """The wall of the slot ends at the wavy face and at its own floor: no prism up to it."""
    slot = BRepPrimAPI_MakeBox(gp_Pnt(25.0, -1.0, 37.0), 10.0, B + 2.0, 30.0).Shape()
    S = ShapeHandle.from_shape(BRepAlgoAPI_Cut(_plate().shape, slot).Shape(), "slotted")
    h = build_history(S, tolerance_mm=TOL).history
    assert h.verified
    assert "replace_face" not in _kinds(h)
