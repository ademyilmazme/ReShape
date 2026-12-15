"""GUI test fixtures: a tiny synthetic Mode 3 case (box with a hole, uniform expansion)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from rsbench.deform import UniformExpansion, make_mode3_input

from reshape.kernel import ShapeHandle, write_step


@pytest.fixture(scope="session")
def part_shape():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    return BRepAlgoAPI_Cut(box, hole).Shape()


@pytest.fixture(scope="session")
def case_files(tmp_path_factory, part_shape):
    root = tmp_path_factory.mktemp("guicase")
    step = root / "part.step"
    write_step(ShapeHandle.from_shape(part_shape, "gui:part"), step)
    private = BRepBuilderAPI_Copy(part_shape, True, False).Shape()
    nodes = make_mode3_input(
        private,
        UniformExpansion(0.1, 10.0, direction="cold_to_hot"),
        root / "nodes.csv",
        deflection_mm=0.7,
    )
    return {"step": step, "csv": nodes.csv_path}


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
