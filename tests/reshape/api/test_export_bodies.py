"""``reshape.api.export_bodies``: selected bodies of a result as STEP or BREP."""

from __future__ import annotations

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.api import export_bodies, step_properties
from reshape.core.errors import InputError
from reshape.kernel import read_brep, volume, write_step


@pytest.fixture
def two_boxes(tmp_path):
    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, BRepPrimAPI_MakeBox(10, 10, 10).Shape())
    builder.Add(comp, BRepPrimAPI_MakeBox(gp_Pnt(20, 0, 0), 5, 5, 5).Shape())
    path = tmp_path / "two.step"
    write_step(comp, path)
    return path


def test_one_body_as_step_and_brep(two_boxes, tmp_path):
    info = export_bodies(two_boxes, tmp_path / "second.step", [2])
    assert info["bodies"] == [2]
    assert info["of"] == 2
    props = step_properties(tmp_path / "second.step")
    assert props["solids"] == 1
    assert props["volume_mm3"] == pytest.approx(125.0)
    export_bodies(two_boxes, tmp_path / "second.brep", [2])
    assert volume(read_brep(tmp_path / "second.brep")) == pytest.approx(125.0)


def test_all_bodies_and_bad_numbers(two_boxes, tmp_path):
    export_bodies(two_boxes, tmp_path / "all.step")
    assert step_properties(tmp_path / "all.step")["solids"] == 2
    with pytest.raises(InputError):
        export_bodies(two_boxes, tmp_path / "x.step", [3])
    with pytest.raises(InputError):
        export_bodies(two_boxes, tmp_path / "x.iges")
