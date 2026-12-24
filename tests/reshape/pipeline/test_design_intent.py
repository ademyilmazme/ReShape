"""Mode 1 Design Intent: relations, features and the replay check on a plate with a hole pattern."""

from __future__ import annotations

import json
import math

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from rsbench.deform import UniformExpansion, make_mode2_input

from reshape.api import Status, reconstruct_mesh
from reshape.kernel import read_brep
from reshape.kernel.certify import boundary_spans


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
    last = r.report.sections["network_consistency"]["stages"][-1]  # the solid that is delivered
    assert last["stage"] == "design intent"
    assert last["measured"] == {"off_the_assembled_mm": di["replay"]["distance_mm"]}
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


def test_the_report_describes_the_constrained_solid(tmp_path):
    """The second solid is assembled like the first (its fillet meets its planes, every edge
    states how far it is from its faces), and the figures of the report are its own."""
    box = BRepPrimAPI_MakeBox(20.0, 15.0, 10.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)
    fillet.Add(4.0, topods.Edge(TopExp_Explorer(box, TopAbs_EDGE).Current()))
    stl = tmp_path / "rounded.stl"
    make_mode2_input(fillet.Shape(), UniformExpansion(0.0, 10.0), stl, deflection_mm=0.2,
                     angular_rad=0.25)  # fmt: skip
    r = reconstruct_mesh(stl, tolerance="standard", design_intent=True, output_dir=tmp_path / "o")
    assert r.report.sections["design_intent"]["level"] == "R3"
    said = r.report.sections["reconstruction"]
    assert said["as_is_build"] != said["analytic_build"]
    stages = {s["stage"]: s for s in r.report.sections["network_consistency"]["stages"]}
    assert stages["solid"]["measured"]["edge_gap_mm"] == said["analytic_build"]["edge_gap_mm"]
    solid = read_brep(tmp_path / "o" / "outputs" / "result.brep")
    uses, left = boundary_spans(getattr(solid, "handle", solid))
    assert not left
    assert all(u.bound.lower_mm <= 1.000001 * u.tolerance_mm for u in uses)
    gap = max(u.bound.lower_mm for u in uses)
    assert gap == pytest.approx(said["analytic_build"]["edge_gap_mm"], abs=1e-9)


def test_without_design_intent_no_feature_graph(tmp_path):
    stl = tmp_path / "box.stl"
    make_mode2_input(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), UniformExpansion(0.0, 10.0),
                     stl, deflection_mm=0.05, angular_rad=0.2)  # fmt: skip
    r = reconstruct_mesh(stl, tolerance="standard", output_dir=tmp_path / "o")
    assert r.status is Status.SUCCESS
    assert "design_intent" not in r.report.sections
    assert not (tmp_path / "o" / "outputs" / "feature_graph.json").exists()
