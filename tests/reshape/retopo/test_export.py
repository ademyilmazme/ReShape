"""The STEP file of a hand-made network is read again and compared with the solid that was built."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import trimesh
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.gp import gp_Trsf, gp_Vec

import reshape.validation.roundtrip as roundtrip
from reshape.kernel import ShapeHandle
from reshape.retopo import facade


@pytest.fixture
def built(tmp_path):
    """The solid of an untouched network, and where its STEP file goes."""
    trimesh.creation.box((20.0, 15.0, 10.0)).export(tmp_path / "block.stl")
    s = facade.start(tmp_path / "block.stl", tmp_path / "session")
    return facade.build(s["file"], tmp_path / "session" / "v001.brep"), tmp_path / "block.step"


def _report(step) -> dict:
    return json.loads(Path(step).with_suffix(".report.json").read_text(encoding="utf-8"))


def test_the_file_is_read_again(built):
    out, step = built
    said = _report(facade.export_step(out["brep"], step))
    assert said["roundtrip"]["passed"], said["roundtrip"]["reasons"]
    assert said["roundtrip"]["vertex_deviation_mm"] < 1e-9
    assert said["checks"] == json.loads(json.dumps(out["checks"]))


def test_a_file_that_holds_another_solid_is_told(built, monkeypatch):
    """The solid was written, and the file never looked at again."""
    out, step = built
    really = roundtrip.read_step

    def moved(path, **kw):
        got, by = really(path, **kw), gp_Trsf()
        by.SetTranslation(gp_Vec(0.01, 0.0, 0.0))
        shape = BRepBuilderAPI_Transform(got.handle.shape, by, True).Shape()
        return replace(got, handle=ShapeHandle.from_shape(shape, "moved"))

    monkeypatch.setattr(roundtrip, "read_step", moved)
    said = _report(facade.export_step(out["brep"], step))
    assert not said["roundtrip"]["passed"]
    assert any("vertex deviation" in why for why in said["roundtrip"]["reasons"])
    assert said["checks"]["valid"]  # (of the solid that was built)
