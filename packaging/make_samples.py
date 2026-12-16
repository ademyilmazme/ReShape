"""Sample inputs bundled with the Windows build (and used by its self-test):
``python packaging/make_samples.py build/samples``.

A 40 x 30 x 20 mm box with a 10 mm through-hole (``ref.step``), a uniform thermal expansion of
0.05 % about its centre given as nodes (``nodes.csv``, Mode 3) and as a deformed STL
(``def.stl``, Mode 2), and the undeformed part as an STL (``part.stl``, Mode 1).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut  # noqa: E402
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy  # noqa: E402
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder  # noqa: E402
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt  # noqa: E402
from rsbench.deform import UniformExpansion, make_mode2_input, make_mode3_input  # noqa: E402

from reshape.kernel import ShapeHandle, write_step  # noqa: E402


def main(folder: str) -> int:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    shape = BRepAlgoAPI_Cut(box, hole).Shape()
    write_step(ShapeHandle.from_shape(shape, "sample"), out / "ref.step")
    field = UniformExpansion(0.05, 10.0)
    nodes = make_mode3_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), field,
                             out / "nodes.csv", deflection_mm=0.7)  # fmt: skip
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), field, out / "def.stl",
                     deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     out / "part.stl", deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    if Path(nodes.csv_path) != out / "nodes.csv":
        Path(nodes.csv_path).replace(out / "nodes.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "build/samples"))
