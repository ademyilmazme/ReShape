"""Release checks: version, console entry points, and one run of every mode through the CLI."""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from rsbench.deform import UniformExpansion, make_mode2_input, make_mode3_input

import reshape
from reshape import cli
from reshape.kernel import ShapeHandle, write_step

ROOT = Path(__file__).resolve().parents[2]


def test_version_and_entry_points_resolve():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["version"] == reshape.__version__ == "1.3.0"
    for target in meta["project"]["scripts"].values():
        module, func = target.split(":")
        assert callable(getattr(importlib.import_module(module), func))
    assert cli.main(["--version"]) == 0


@pytest.fixture(scope="module")
def part(tmp_path_factory):
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    shape = BRepAlgoAPI_Cut(box, hole).Shape()
    d = tmp_path_factory.mktemp("release")
    write_step(ShapeHandle.from_shape(shape, "t"), d / "ref.step")
    field = UniformExpansion(0.05, 10.0)
    nodes = make_mode3_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), field,
                             d / "nodes.csv", deflection_mm=0.7)  # fmt: skip
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), field, d / "def.stl",
                     deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     d / "part.stl", deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    return d, nodes.csv_path


@pytest.mark.slow
def test_every_mode_runs_from_the_cli(part):
    d, nodes = part
    runs = {
        "mode3": ["morph", "--reference", str(d / "ref.step"), "--nodes", str(nodes),
                  "--semantics", "forward"],
        "mode2": ["mode2", "--reference", str(d / "ref.step"), "--mesh", str(d / "def.stl")],
        "mode1": ["mode1", "--mesh", str(d / "part.stl"), "--design-intent"],
    }  # fmt: skip
    for name, args in runs.items():
        code = cli.main([*args, "--tier", "standard", "--out", str(d / name)])
        assert code == cli.EXIT_OK, name
        assert (d / name / "outputs" / "result.step").is_file(), name
    assert (d / "mode1" / "outputs" / "feature_graph.json").is_file()
