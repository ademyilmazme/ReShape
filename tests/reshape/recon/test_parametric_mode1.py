"""Mode 1 with design intent writes the verified parametric feature history next to
``feature_graph.json``."""

from __future__ import annotations

import json
import math

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from rsbench.deform import UniformExpansion, make_mode2_input

from reshape.api import Status, reconstruct_mesh


def _plate_with_pattern():
    shape = BRepPrimAPI_MakeBox(gp_Pnt(-30, -30, 0), 60.0, 60.0, 6.0).Shape()
    for k in range(4):
        a = math.radians(45 + 90 * k)
        c = gp_Pnt(20 * math.cos(a), 20 * math.sin(a), -1)
        hole = BRepPrimAPI_MakeCylinder(gp_Ax2(c, gp_Dir(0, 0, 1)), 3.0, 8.0).Shape()
        shape = BRepAlgoAPI_Cut(shape, hole).Shape()
    return shape


@pytest.mark.slow
def test_mode1_design_intent_writes_a_verified_feature_history(tmp_path):
    stl = tmp_path / "plate.stl"
    plate = BRepBuilderAPI_Copy(_plate_with_pattern(), True, False).Shape()
    make_mode2_input(plate, UniformExpansion(0.0, 10.0), stl, deflection_mm=0.01, angular_rad=0.1)
    r = reconstruct_mesh(stl, tolerance="standard", design_intent=True, output_dir=tmp_path / "o")
    assert r.status is Status.SUCCESS
    out = tmp_path / "o" / "outputs"
    assert r.outputs["feature_history"] == out / "feature_history.json"
    h = json.loads((out / "feature_history.json").read_text(encoding="utf-8"))
    assert h["verified"]
    assert h["base"] == "extrude"
    assert [f["kind"] for f in h["features"]] == ["extrude", "hole", "pattern_circular"]
    pat = h["features"][2]["params"]
    assert pat["count"] == 4
    assert pat["angle_step_deg"] == pytest.approx(90.0, abs=0.05)
    assert h["features"][1]["params"]["diameter"] == pytest.approx(6.0, abs=0.05)
    assert h["verification"]["distance_mm"] <= 0.05
    assert h["source"]["design_intent"]["level"] == "R3"
    assert (out / "feature_history_solid.step").is_file()
    assert r.report.sections["feature_history"]["verified"] is True
