"""CAD adapters: the NX journal end to end where NX is installed; the CATIA macro text."""

from __future__ import annotations

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.api import step_properties
from reshape.kernel import ShapeHandle, write_step
from reshape_adapters import export_to_catia, export_to_nx, find_run_journal
from reshape_adapters.nx import verify


@pytest.fixture
def step(tmp_path):
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    p = tmp_path / "part.step"
    write_step(ShapeHandle.from_shape(BRepAlgoAPI_Cut(box, hole).Shape(), "t"), p)
    return p


def test_verify_compares_volume_area_and_faces(step):
    ref = step_properties(step)
    good = {
        "n_solid_bodies": 1,
        "n_faces": ref["faces"],
        "volume_mm3": ref["volume_mm3"] * 1.00001,
        "area_mm2": ref["area_mm2"],
    }
    assert verify(step, good)[0] is True
    assert verify(step, {**good, "volume_mm3": ref["volume_mm3"] * 1.01})[0] is False
    assert verify(step, {**good, "n_faces": ref["faces"] + 1})[0] is False
    assert verify(step, {"error": "x"})[0] is None


def test_catia_macro_is_written_and_honest_about_availability(step, tmp_path):
    r = export_to_catia(step, tmp_path / "out" / "part.CATPart")
    assert r.macro.is_file()
    text = r.macro.read_text(encoding="utf-8")
    assert str(step.resolve()) in text
    assert "SaveAs" in text
    if not r.available:
        assert r.catpart is None


@pytest.mark.slow
@pytest.mark.skipif(find_run_journal() is None, reason="Siemens NX not installed")
def test_nx_native_part_matches_the_step(step, tmp_path):
    r = export_to_nx(step, tmp_path / "nx" / "part.prt")
    assert r.available
    assert r.prt is not None, r.record
    assert r.prt.is_file()
    assert r.verified, r.checks


@pytest.mark.parametrize(("catpart", "code"), [(None, 1), ("part.CATPart", 3)])
def test_catia_cli_never_claims_success(monkeypatch, tmp_path, catpart, code):
    import reshape_adapters.__main__ as cli
    from reshape_adapters import CatiaExport

    out = tmp_path / "part.CATPart"
    res = CatiaExport(True, tmp_path / "m.CATScript", out if catpart else None)
    monkeypatch.setattr(cli, "export_to_catia", lambda step, dst: res)
    assert cli.main(["catia", "--step", "x.step", "--out", str(out)]) == code
