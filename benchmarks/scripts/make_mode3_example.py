"""Write a small, reproducible Mode 3 example (a plate with a hole and two nodal files).

    python benchmarks/scripts/make_mode3_example.py [output_dir]

Default output: ``data/examples/mode3/`` (Git-ignored, like all of ``data/``):

* ``reference.step``       40 x 30 x 20 mm box with an R5 through-hole along Z (mm);
* ``nodes_expansion.csv``  uniform thermal-type expansion, 0.1 mm at r = 10 mm (an affine field:
                           the exact transform path, exit code 0);
* ``nodes_bending.csv``    parabolic bending, 0.3 mm at the ends (non-affine: the B-spline morph,
                           analytic faces kept where the target allows).

The nodal files hold the vertices of a 0.7 mm tessellation of the reference as ``Node ID, X, Y,
Z, UX, UY, UZ`` (mm), displacements ``cold_to_hot`` by label only. The fields are analytic
test fields of ``rsbench.deform``; they are an input example, not a simulation result.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "src"))

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy  # noqa: E402
from rsbench.deform import BendingParabolic, UniformExpansion, make_mode3_input  # noqa: E402
from rsbench.deform.examples import box_with_hole  # noqa: E402

from reshape.kernel import ShapeHandle, write_step  # noqa: E402


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    shape = box_with_hole()
    write_step(ShapeHandle.from_shape(shape, "example"), out / "reference.step")
    fields = {
        "expansion": UniformExpansion(0.1, 10.0, direction="cold_to_hot"),
        "bending": BendingParabolic(0.3, 20.0, axis=(0, 0, 1), centre=(0, 0, 5),
                                    direction="cold_to_hot"),
    }  # fmt: skip
    for name, fld in fields.items():
        private = BRepBuilderAPI_Copy(shape, True, False).Shape()  # tessellation attaches in place
        inp = make_mode3_input(private, fld, out / f"nodes_{name}.csv", deflection_mm=0.7)
        print(f"{out / f'nodes_{name}.csv'}: {len(inp.ids)} nodes")
    print(f"{out / 'reference.step'} written")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "examples" / "mode3")
