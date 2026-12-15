"""Mode 1 Design Intent: relations, features and the replay check on a plate with a hole pattern."""

from __future__ import annotations

import json
import math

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


def test_plate_with_a_hole_pattern_gives_a_verified_feature_graph(tmp_path):
    stl = tmp_path / "plate.stl"
    plate = BRepBuilderAPI_Copy(_plate_with_pattern(), True, False).Shape()
    make_mode2_input(plate,
                     UniformExpansion(0.0, 10.0), stl, deflection_mm=0.01,
                     angular_rad=0.1)  # fmt: skip
    r = reconstruct_mesh(stl, tolerance="standard", design_intent=True, output_dir=tmp_path / "o")
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    di = r.report.sections["design_intent"]
    assert di["level"] == "R3"
    assert di["replay"]["verified"]
    g = json.loads((tmp_path / "o" / "outputs" / "feature_graph.json").read_text())
    kinds = [f["kind"] for f in g["features"]]
    assert kinds.count("hole") == 4
    pattern = next(f for f in g["features"] if f["kind"] == "pattern_circular")
    assert pattern["parameters"]["count"]["value"] == 4
    assert abs(pattern["parameters"]["pattern_radius"]["value"] - 20.0) < 0.05
    assert abs(pattern["parameters"]["hole_diameter"]["value"] - 6.0) < 0.05
    accepted = {rel["kind"] for rel in g["relations"] if rel["accepted"]}
    assert {"axis_aligned", "equal_radius"} <= accepted
    assert all(f["verified"] for f in g["features"])


def test_without_design_intent_no_feature_graph(tmp_path):
    stl = tmp_path / "box.stl"
    make_mode2_input(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), UniformExpansion(0.0, 10.0),
                     stl, deflection_mm=0.05, angular_rad=0.2)  # fmt: skip
    r = reconstruct_mesh(stl, tolerance="standard", output_dir=tmp_path / "o")
    assert r.status is Status.SUCCESS
    assert "design_intent" not in r.report.sections
    assert not (tmp_path / "o" / "outputs" / "feature_graph.json").exists()
