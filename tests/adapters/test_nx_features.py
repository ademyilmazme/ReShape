"""NX native feature tree: the generated journal, the verification rule, the CLI and, where NX
is installed, the end-to-end build of an extruded plate and a revolved shaft."""

from __future__ import annotations

import ast
import json
import math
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

from reshape.api import parametric_history
from reshape.kernel import ShapeHandle, write_step
from reshape_adapters import build_nx_features, find_run_journal
from reshape_adapters.nx_features import VOLUME_REL_LIMIT, journal_text, verify_features

HAS_NX = find_run_journal() is not None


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


def test_journal_embeds_the_history_and_is_valid_python(plate_step):
    h = parametric_history(plate_step).to_dict()
    text = journal_text(h, 0.1)
    ast.parse(text)  # NX runs it with its own Python 3
    assert "__HISTORY__" not in text
    assert "CreateExtrudeBuilder" in text
    assert "CreatePatternFeatureBuilder" in text
    assert "CreateEdgeBlendBuilder" in text
    assert "CreateRevolveBuilder" in text
    start = text.index("HISTORY = json.loads(") + len("HISTORY = json.loads(")
    embedded = json.loads(ast.literal_eval(text[start : text.index("\n", start)][:-1]))
    assert embedded["features"] == json.loads(json.dumps(h["features"]))
    assert embedded["edge_tolerance_mm"] == 0.1


def _compare(a_mm, b_mm, vol=0.0, n=1):
    def fn(step, ref):
        return {
            "distance_mm": a_mm if "hist" in str(ref) else b_mm,
            "volume_rel_diff": vol,
            "n_solids": n,
        }

    return fn


def test_verification_needs_every_feature_one_solid_distance_and_volume(tmp_path):
    nx_step = tmp_path / "nx.step"
    nx_step.write_text("x")
    hist = {"features": [{"id": "F1"}, {"id": "F2"}]}
    rec = {"features": [{"built": True}, {"built": True}], "n_solid_bodies": 1, "errors": []}
    args = (nx_step, tmp_path / "in.step", tmp_path / "hist.step", 0.05)
    assert verify_features(rec, hist, *args, _compare(1e-9, 0.01))[0] is True
    assert verify_features(rec, hist, *args, _compare(0.06, 0.01))[0] is False
    assert verify_features(rec, hist, *args, _compare(1e-9, 0.06))[0] is False
    assert verify_features(rec, hist, *args, _compare(0, 0, vol=2 * VOLUME_REL_LIMIT))[0] is False
    assert verify_features(rec, hist, *args, _compare(0, 0, n=2))[0] is False
    partial = {**rec, "features": [{"built": True}, {"built": False}], "errors": ["F2: x"]}
    assert verify_features(partial, hist, *args, _compare(0, 0))[0] is False
    assert verify_features({"features": []}, hist, *args, _compare(0, 0))[0] is None


@pytest.mark.parametrize(
    ("verified", "available", "code"),
    [(True, True, 0), (False, True, 1), (None, True, 1), (None, False, 3)],
)
def test_features_cli_exit_codes(monkeypatch, tmp_path, verified, available, code):
    import reshape_adapters.__main__ as cli
    from reshape_adapters import NxFeatureExport

    seen = {}

    def fake(step, out, *, feature_graph=None, tolerance="standard"):
        seen.update(step=step, graph=feature_graph, tier=tolerance)
        return NxFeatureExport(available, Path(out) if verified else None, verified=verified)

    monkeypatch.setattr(cli, "build_nx_features", fake)
    argv = [
        "nx",
        "--step",
        "r.step",
        "--out",
        str(tmp_path / "p.prt"),
        "--features",
        "--feature-graph",
        "fg.json",
        "--tier",
        "coarse",
    ]
    assert cli.main(argv) == code
    assert seen == {"step": "r.step", "graph": "fg.json", "tier": "coarse"}


def test_features_flag_is_nx_only(tmp_path):
    import reshape_adapters.__main__ as cli

    with pytest.raises(SystemExit):
        cli.main(["catia", "--step", "r.step", "--out", str(tmp_path / "p.CATPart"), "--features"])


def _nx_types(r):
    return [f["nx_type"] for f in r.record["features"] if f.get("built")]


def _nx_names(r):
    return [f["nx_name"].split("(")[0].strip() for f in r.record["features"] if f.get("built")]


@pytest.mark.slow
@pytest.mark.skipif(not HAS_NX, reason="Siemens NX not installed")
def test_nx_builds_the_plate_as_native_features(plate_step, tmp_path):
    r = build_nx_features(plate_step, tmp_path / "nx" / "plate.prt", timeout_s=300)
    assert r.available, r.record
    assert r.prt is not None, r.record
    assert r.prt.is_file()
    assert _nx_types(r) == ["EXTRUDE", "BLEND", "EXTRUDE", "Pattern Feature", "EXTRUDE"]
    assert _nx_names(r) == [
        "Extrude",
        "Edge Blend",
        "Extrude",
        "Pattern Feature [Circular]",
        "Extrude",
    ]
    assert r.verified, r.checks
    assert r.checks["vs_history"]["distance_mm"] <= 0.05
    assert r.checks["vs_input"]["distance_mm"] <= 0.05
    assert r.checks["vs_history"]["volume_rel_diff"] <= 1e-4
    assert r.journal.is_file()


@pytest.mark.slow
@pytest.mark.skipif(not HAS_NX, reason="Siemens NX not installed")
def test_nx_builds_the_revolved_shaft_as_native_features(shaft_step, tmp_path):
    r = build_nx_features(shaft_step, tmp_path / "nx" / "shaft.prt", timeout_s=300)
    assert r.available, r.record
    assert r.prt is not None, r.record
    assert r.history["base"] == "revolve"
    assert _nx_names(r) == ["Revolve", "Edge Blend", "Extrude", "Pattern Feature [Circular]"]
    assert r.verified, r.checks
    assert r.checks["vs_history"]["distance_mm"] <= 0.05
    assert r.checks["vs_history"]["volume_rel_diff"] <= 1e-4
