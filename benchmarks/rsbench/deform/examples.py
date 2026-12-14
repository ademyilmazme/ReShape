"""Generate worked deformation examples into data/benchmarks/deform_examples/.

Run from the repository root (inside the project environment):
    python -m rsbench.deform.examples    (with ``benchmarks`` on sys.path)
Each case gets: nominal STEP, Mode 2 STL, Mode 3 CSV, As-Is GT samples (npz), the exact deformed
STEP for affine fields, case.json. A README.json indexes all cases with the check results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from ..manifest import DATA_ROOT, environment_record
from ..occ_utils import volume_mm3
from .fields import (
    AxialElongation,
    BendingArc,
    BendingParabolic,
    DeformationField,
    LocalBump,
    Ovalisation,
    RadialNonUniform,
    RigidMotion,
    Torsion,
    UniformExpansion,
)
from .inputs import make_roundtrip_data, write_case
from .nodal_io import read_nodal_file
from .validate import _exact_distance, validate_nodal

OUT = DATA_ROOT / "deform_examples"


def box_with_hole():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40, 30, 20).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    return BRepAlgoAPI_Cut(box, hole).Shape()


def cylinder():
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -30), gp_Dir(0, 0, 1)), 10.0, 60.0).Shape()


def fields_for(half_length: float, radius: float, bump_centre) -> dict[str, DeformationField]:
    h, r = half_length, radius
    return {
        "rigid": RigidMotion(0.002, (1, 1, 0), (0, 0, 0), (0.05, -0.03, 0.02)),
        "uniform_expansion": UniformExpansion(0.05, r, direction="cold_to_hot"),
        "axial_elongation": AxialElongation(0.05, h, 0.3, direction="cold_to_hot"),
        "bending_parabolic": BendingParabolic(0.05, h, (0, 0, 1), (1, 0, 0)),
        "bending_arc": BendingArc(0.05, h, (0, 0, 1), (1, 0, 0)),
        "torsion": Torsion(0.05, r, h),
        "radial_nonuniform": RadialNonUniform(0.05, r, 0.5, h, direction="cold_to_hot"),
        "ovalisation": Ovalisation(0.05),
        "local_bump": LocalBump(0.05, 6.0, bump_centre, (1, 0, 0)),
        "combined": (
            UniformExpansion(0.03, r)
            + BendingParabolic(0.03, h, (0, 0, 1), (1, 0, 0))
            + LocalBump(0.03, 6.0, bump_centre, (0, 1, 0))
        ),
    }


def build_all(out: Path = OUT) -> dict:
    shapes = {
        "box_hole": (box_with_hole(), 10.0, 10.0, (5.0, 0.0, 10.0)),
        "cylinder": (cylinder(), 30.0, 10.0, (10.0, 0.0, 0.0)),
    }
    rng = np.random.default_rng(0)
    index = []
    for sname, (shape, h, r, bc) in shapes.items():
        for fname, fld in fields_for(h, r, bc).items():
            case_dir = out / f"{sname}__{fname}"
            info = write_case(
                shape,
                fld,
                case_dir,
                gt_spacing_mm=1.0,
                seed=0,
                nodal_source="surface_sample",
                n_samples=1500,
            )
            data = read_nodal_file(case_dir / "mode3_nodes.csv")
            rep = validate_nodal(data, shape)
            sel = rng.choice(data.n, min(30, data.n), replace=False)
            max_off = max(_exact_distance(shape, data.X[i]) for i in sel)
            index.append(
                {
                    "case": case_dir.name,
                    "shape": sname,
                    "field": fld.name,
                    "is_affine": fld.is_affine,
                    "direction": fld.direction,
                    "nominal_volume_mm3": volume_mm3(shape),
                    "n_nodes": data.n,
                    "n_gt_face_points": info["gt_samples"]["n_face_points"],
                    "validator_status": rep.status,
                    "node_offset_to_nominal_cad_max_mm_sample30": max_off,
                    "max_displacement_mm": float(np.linalg.norm(data.U, axis=1).max()),
                    "files": info["files"],
                }
            )
    # hot/cold round trip example (inverse is generated test data)
    rt_dir = out / "roundtrip__cylinder__bending_arc"
    fwd = BendingArc(0.05, 30.0, (0, 0, 1), (1, 0, 0), direction="cold_to_hot")
    rt = make_roundtrip_data(
        cylinder(), fwd, rt_dir / "forward_cold_to_hot.csv", rt_dir / "inverse_hot_to_cold.csv"
    )
    roundtrip = {
        "case": rt_dir.name,
        "inverse_method": rt["record"]["method"],
        "inverse_residual_max_mm": rt["record"]["residual_max_mm"],
        "note": "inverse file is generated test data, not a ReShape capability",
    }
    readme = {
        "description": "Worked deformation examples (analytic fields, mm). Ground truth: "
        "nominal.step is Design Intent; gt_as_is_samples.npz (+ gt_as_is_deformed.step for "
        "affine fields) is As-Is. Direction labels are metadata only.",
        "environment": environment_record(),
        "cases": index,
        "roundtrip": roundtrip,
    }
    (out / "README.json").write_text(json.dumps(readme, indent=1) + "\n", encoding="utf-8")
    return readme


if __name__ == "__main__":
    res = build_all()
    print(len(res["cases"]), "cases written to", OUT)
