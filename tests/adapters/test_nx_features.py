"""NX native feature tree (report 40): the steps made of a history, what is published and said with
a simulated NX, the command line, and, where NX is installed, an extruded plate and a revolved
shaft built from end to end."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeRevol,
)
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

import reshape.api
from reshape.core.errors import KernelError
from reshape.kernel import ShapeHandle, write_step
from reshape_adapters import NxExport, build_nx_features, find_run_journal
from reshape_adapters.nx_features import plan

HAS_NX = find_run_journal() is not None
WINDOWS = pytest.mark.skipif(os.name != "nt", reason="NX runs on Windows")
OLD = b"AN EARLIER GOOD PART"


def _edges(shape, pred):
    out, exp = [], TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        e = topods.Edge(exp.Current())
        exp.Next()
        c = BRepAdaptor_Curve(e)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if pred(c, (p.X(), p.Y(), p.Z())) and not any(e.IsSame(o) for o in out):
            out.append(e)
    return out


def _fillet(shape, edges, r):
    mk = BRepFilletAPI_MakeFillet(shape)
    for e in edges:
        mk.Add(r, e)
    mk.Build()
    return mk.Shape()


def _cyl(x, y, z, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def _plate():
    """Extrude + 4 vertical blends + a circular pattern of 6 through holes + a blind hole."""
    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 100.0, 60.0, 10.0).Shape()
    vertical = _edges(
        s, lambda c, p: c.GetType() == GeomAbs_Line and abs(c.Line().Direction().Z()) > 0.99
    )
    s = _fillet(s, vertical, 5.0)
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.3
        s = BRepAlgoAPI_Cut(
            s, _cyl(40 + 20 * math.cos(a), 30 + 20 * math.sin(a), -1, 3, 12)
        ).Shape()
    return BRepAlgoAPI_Cut(s, _cyl(82, 45, 5, 6.0, 6)).Shape()


def _shaft():
    """Revolve of a stepped profile, blend at the inner shoulder, four holes in the collar."""
    poly = BRepBuilderAPI_MakePolygon()
    for r, z in [(0, 0), (20, 0), (20, 10), (12, 10), (12, 40), (8, 40), (8, 52), (0, 52)]:
        poly.Add(gp_Pnt(r, 0, z))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    s = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2 * math.pi).Shape()
    sh = _edges(
        s,
        lambda c, p: (
            c.GetType() == GeomAbs_Circle
            and abs(p[2] - 10) < 1e-6
            and abs(math.hypot(p[0], p[1]) - 12) < 1e-6
        ),
    )
    s = _fillet(s, sh, 2.0)
    for k in range(4):
        a = math.pi / 2 * k
        s = BRepAlgoAPI_Cut(s, _cyl(16 * math.cos(a), 16 * math.sin(a), -1, 1.5, 12)).Shape()
    return s


@pytest.fixture
def plate_step(tmp_path):
    p = tmp_path / "plate.step"
    write_step(ShapeHandle.from_shape(_plate(), "t"), p)
    return p


@pytest.fixture
def shaft_step(tmp_path):
    p = tmp_path / "shaft.step"
    write_step(ShapeHandle.from_shape(_shaft(), "t"), p)
    return p


# -- the steps ---------------------------------------------------------------------------------
UP = {"origin": [0.0, 0.0, 10.0], "normal": [0.0, 0.0, 1.0], "x_dir": [1.0, 0.0, 0.0]}
SQUARE = {"plane": UP, "loops": [[{"kind": "circle", "center": [5.0, 5.0], "radius": 2.0}]]}


def _hole(own, x, *, diameter=6.0, z=10.0):
    return {"id": own, "kind": "hole", "params": {
        "entry": [x, 0.0, z], "direction": [0.0, 0.0, -1.0], "diameter": diameter, "depth": 10.0,
        "through": True, "margin": 0.5}}  # fmt: skip


def _history(*features):
    volumes = {f["id"]: 1000.0 - k for k, f in enumerate(features)}
    return {"features": list(features), "verification": {"volumes_mm3": volumes}}


BASE = {"id": "F1", "kind": "extrude", "params": {"direction": [0, 0, 1], "distance": 10.0},
        "sketch": SQUARE}  # fmt: skip


def test_equal_holes_on_one_plane_are_one_step():
    steps = plan(_history(BASE, _hole("F2", 1.0), _hole("F3", 20.0), _hole("F4", 40.0, z=4.0),
                          _hole("F5", 60.0, z=4.0, diameter=6.01)))  # fmt: skip
    assert [s["name"] for s in steps] == ["Base", "Hole_1", "Hole_2", "Hole_3"]
    assert steps[1]["ids"] == ["F2", "F3"]
    assert steps[1]["entries"] == [[1.0, 0.0, 10.0], [20.0, 0.0, 10.0]]
    assert steps[1]["volume_mm3"] == 998.0  # after the last of them
    assert (steps[0]["operation"], steps[0]["through_all"]) == ("new", False)


def test_the_hole_that_is_repeated_stays_a_step_of_its_own():
    pattern = {"id": "F4", "kind": "pattern_circular", "params": {
        "seed": "F3", "count": 6, "angle_step_deg": 60.0, "axis_point": [0, 0, 0],
        "axis_direction": [0, 0, 1]}}  # fmt: skip
    steps = plan(_history(BASE, _hole("F2", 1.0), _hole("F3", 20.0), pattern, _hole("F5", 40.0),
                          _hole("F6", 50.0)))  # fmt: skip
    assert [s["ids"] for s in steps] == [["F1"], ["F2"], ["F3"], ["F4"], ["F5", "F6"]]
    assert steps[3]["seed"] == steps[2]["name"] == "Hole_2"


def test_a_pocket_is_cut_from_its_open_side():
    pocket = {"id": "F2", "kind": "pocket", "params": {"depth": 4.0, "margin": 0.5},
              "sketch": SQUARE}  # fmt: skip
    step = plan(_history(BASE, pocket))[1]
    assert (step["name"], step["kind"], step["operation"]) == ("Pocket_1", "extrude", "cut")
    assert step["plane"]["origin"] == [0.0, 0.0, 14.0]
    assert step["direction"] == [0.0, 0.0, -1.0]
    assert (step["distance"], step["margin"], step["through"]) == (4.0, 0.5, False)


def test_an_imported_body_brings_its_files():
    body = {"id": "F1", "kind": "imported_body", "params": {"file": "x.step"}}
    forms = [{"form": "solid", "file": "body/solid.step"}]
    assert plan(_history(body), forms) == [
        {"kind": "imported_body", "forms": forms, "name": "Body", "ids": ["F1"],
         "volume_mm3": 1000.0}]  # fmt: skip


def test_a_face_that_takes_the_shape_of_a_surface_brings_its_file():
    face = {"id": "F2", "kind": "replace_face", "params": {
        "file": "feature_history_F2.step", "point": [1.0, 2.0, 10.0],
        "normal": [0, 0, 1]}}  # fmt: skip
    step = plan(_history(BASE, face))[1]
    assert (step["name"], step["kind"]) == ("Freeform_1", "replace_face")
    assert step["file"] == "history/feature_history_F2.step"  # where the job finds it
    assert (step["point"], step["volume_mm3"]) == ([1.0, 2.0, 10.0], 999.0)


# -- with a simulated NX -----------------------------------------------------------------------
@WINDOWS
def test_the_tree_is_published_with_its_history_beside_it(simulated, plate_step):
    out, target, stages = simulated(build_nx_features, plate_step)
    assert (out.verified, out.native, out.prt) == (True, True, target)
    assert target.read_bytes() == b"NEW PART plate.step"
    asked = simulated.request()
    assert asked["job"] == "features"
    assert [s["name"] for s in asked["steps"]] == [f["name"] for f in out.record["features"]]
    assert asked["history"]["volume"] == pytest.approx(asked["steps"][-1]["volume_mm3"], rel=1e-6)
    assert out.message.startswith("5 features: Base, Blend_1, Hole_1, Pattern_1, Hole_2; 1 solid")
    beside = {p.name for p in target.with_name("rod_nx").iterdir()}
    assert beside == {"feature_history.json", "feature_history_solid.step", "nx_record.json"}
    assert "recognising the features" in stages


@WINDOWS
def test_the_history_is_beside_the_part_wherever_that_is(
        simulated, plate_step, tmp_path, monkeypatch):  # fmt: skip
    monkeypatch.setattr("reshape_adapters.nx_batch.time.sleep", lambda _s: None)
    with open(tmp_path / "Parça ğş" / "rod.prt", "rb"):  # another program reads the earlier one
        out, target, _ = simulated(build_nx_features, plate_step)
    assert (out.verified, out.native, out.code) == (True, True, "target_locked")
    assert out.prt == target.with_name("rod_new1.prt")
    assert target.read_bytes() == OLD
    assert sorted(p.name for p in target.parent.iterdir()) == [
        "rod.prt", "rod_new1.prt", "rod_new1_nx"]  # fmt: skip


@WINDOWS
def test_a_feature_that_nx_cannot_build_leaves_the_solid_and_says_so(simulated, plate_step):
    why = "NX could not build Blend_1 (Edge Blend: the radius is too large)"
    out, target, _ = simulated(build_nx_features, plate_step,
                               result={"native": False, "fallback": why})  # fmt: skip
    assert (out.verified, out.native, out.prt) == (True, False, target)
    assert out.checks["without_features"] == why
    assert out.message.startswith(f"the part holds the solid without features, because {why}")


@WINDOWS
def test_when_nx_itself_fails_on_the_features_a_second_job_exports_the_solid(simulated, plate_step):
    out, target, stages = simulated(build_nx_features, plate_step, crash=0xC0000005 - 2**32)
    assert (out.verified, out.native, out.prt, out.code) == (True, False, target, "")
    assert target.read_bytes() == b"NEW PART plate.step"
    assert simulated.request()["job"] == "solid"
    assert out.message.startswith(
        "the part holds the solid without features, because NX failed while it built them: NX "
        "ended with the Windows error 0xc0000005 (last step: building the features); 1 solid")
    assert stages.count("starting NX (half a minute to 1.5 minutes)") == 2
    beside = {p.name for p in target.with_name("rod_nx").iterdir()}
    assert "feature_history.json" in beside  # it is right, and other systems may build it
    assert (out.log_folder / "request.json").is_file()  # of the job that failed


@WINDOWS
def test_a_number_without_effect_is_named(simulated, plate_step):
    edits = {"numbers": 3, "tried": 3, "refused": {}, "idle": ["Base_Height"], "restored": True}
    out, _, _ = simulated(build_nx_features, plate_step, result={"edits": edits})
    assert "3 of them changed as a test; Base_Height: no effect now (a side of a " in out.message
    edits["idle"] = [f"Cut_{k}_Width" for k in range(1, 5)]
    out, _, _ = simulated(build_nx_features, plate_step, result={"edits": edits})
    assert "; 4 of them: no effect now (" in out.message


@WINDOWS
@pytest.mark.parametrize(
    "wrong", [ValueError("it holds 2 solids"), KernelError.create("KERNEL.CRASH", "a crash"),
              IndexError("a bug")])  # fmt: skip
def test_what_is_not_recognised_is_exported_as_a_solid(
        simulated, plate_step, monkeypatch, tmp_path, wrong):  # fmt: skip
    def recognise(*args, **kwargs):
        raise wrong

    monkeypatch.setattr(reshape.api, "parametric_history", recognise)
    beside = tmp_path / "Parça ğş" / "rod_nx"  # the history of an earlier part
    beside.mkdir()
    (beside / "feature_history.json").write_text("of the earlier part")
    out, _, _ = simulated(build_nx_features, plate_step)
    assert (out.verified, out.native) == (True, False)
    assert [p.name for p in beside.iterdir()] == ["nx_record.json"]
    assert out.checks["remarks"] == []
    assert simulated.request()["job"] == "solid"
    said = wrong.issue.message if isinstance(wrong, KernelError) else str(wrong)
    assert f"the features could not be recognised: {said}; " in out.message


@WINDOWS
def test_a_part_that_was_ready_survives_the_end_of_nx_while_it_was_tried_out(simulated, plate_step):
    ended = {"ok": False, "ready": True, "stage": "edit", "error": "memory access violation"}
    out, target, _ = simulated(build_nx_features, plate_step, result=ended)
    assert (out.verified, out.native, out.prt) == (True, True, target)
    assert "the test of editing them did not finish" in out.message
    assert "memory access violation" in out.checks["edits"]["error"]
    out, _, _ = simulated(build_nx_features, plate_step, result={**ended, "ready": False})
    assert (out.verified, out.prt) == (False, None)


@WINDOWS
def test_a_cancelled_export_never_starts_nx(simulated, plate_step):
    out, target, _ = simulated(build_nx_features, plate_step, cancel=True)
    assert (out.code, out.prt) == ("cancelled", None)
    assert target.read_bytes() == OLD
    assert not target.with_name("rod_nx").exists()


@pytest.mark.parametrize(
    ("verified", "native", "available", "code"),
    [(True, True, True, 0), (True, False, True, 3), (None, True, True, 3), (False, False, True, 1),
     (None, False, False, 3)],
)  # fmt: skip
def test_features_cli_exit_codes(monkeypatch, tmp_path, verified, native, available, code):
    import reshape_adapters.__main__ as cli

    seen = {}

    def fake(step, out, *, feature_graph, tolerance, on_stage, cancelled, isolated):
        assert isolated  # what ends the recognition must not end the export
        seen.update(step=step, graph=feature_graph, tier=tolerance, stop=cancelled())
        on_stage("building the features (2 of 5)")
        part = Path(out) if available and verified is not False else None
        return NxExport(available, part, verified=verified, native=native)

    monkeypatch.setattr(cli, "build_nx_features", fake)
    (tmp_path / "stop").touch()
    argv = ["nx", "--step", "r.step", "--out", str(tmp_path / "p.prt"), "--features",
            "--feature-graph", "fg.json", "--tier", "coarse",
            "--cancel-file", str(tmp_path / "stop")]  # fmt: skip
    assert cli.main(argv) == code
    assert seen == {"step": "r.step", "graph": "fg.json", "tier": "coarse", "stop": True}


def test_features_flag_is_nx_only(tmp_path):
    import reshape_adapters.__main__ as cli

    with pytest.raises(SystemExit):
        cli.main(["catia", "--step", "r.step", "--out", str(tmp_path / "p.CATPart"), "--features"])


# -- with NX -----------------------------------------------------------------------------------
def _built(r):
    return [(f["name"], f["way"]) for f in r.record["features"] if f["built"]]


@pytest.mark.slow
@pytest.mark.skipif(not HAS_NX, reason="Siemens NX not installed")
def test_nx_builds_the_plate_as_native_features(plate_step, tmp_path):
    r = build_nx_features(plate_step, tmp_path / "nx" / "plate.prt")
    assert (r.verified, r.native) == (True, True), r.message
    assert r.prt.is_file()
    assert _built(r) == [("Base", "Extrude"), ("Blend_1", "Edge Blend"), ("Hole_1", "Hole"),
                         ("Pattern_1", "Pattern Feature"), ("Hole_2", "Hole")]  # fmt: skip
    assert r.checks["n_solid_bodies"] == 1
    assert r.checks["faces_nx"] == r.checks["faces_step"]
    assert r.checks["distance_mm"] <= 1e-3
    assert r.checks["volume_rel_diff"] <= 1e-6
    edits = r.record["edits"]
    assert edits["tried"] == edits["numbers"] >= 12
    assert (edits["refused"], edits["restored"]) == ({}, True)


@pytest.mark.slow
@pytest.mark.skipif(not HAS_NX, reason="Siemens NX not installed")
def test_nx_builds_the_revolved_shaft_as_native_features(shaft_step, tmp_path):
    r = build_nx_features(shaft_step, tmp_path / "nx" / "shaft.prt")
    assert (r.verified, r.native) == (True, True), r.message
    assert r.history["base"] == "revolve"
    assert _built(r) == [("Base", "Revolve"), ("Blend_1", "Edge Blend"), ("Hole_1", "Hole"),
                         ("Pattern_1", "Pattern Feature")]  # fmt: skip
    assert r.checks["distance_mm"] <= 1e-3
    assert json.loads((r.prt.with_name("shaft_nx") / "nx_record.json").read_text())["native"]
