"""Mode 3 benchmark, VS5: the one-time test-split evaluation and the Phase 2/3 held-out inputs.

Builders only (the runner is ``benchmarks/scripts/run_mode3_vs5.py``; cases run through the
same workers as VS1-VS4: ``rsbench.mode3_bench`` for the affine stages 1-2, ``rsbench.mode3_vs2``
for stages 3-8, ``rsbench.mode3_simjeb`` for SimJEB).

* ``build_heldout24_cases``: the 8 (part, field) inputs of the Phase 2/3 held-out evaluation
  (``p3_test.jsonl``: combined field, 0.1 mm), each run with the default plan and with
  ``preserve_parametrisation`` (16 runs). The three Phase 2 algorithm variants (J/convert,
  J/refit, none/convert) have no equivalent in production: there is one algorithm (joint
  coupling) and one switch.
* ``build_test_cases``: test-split synthetic parts for the progression stages 1-8, the first
  test part of each family (index from the deterministic split), about 35 cases.
* ``simjeb_diag_cases``: the SimJEB diagnostic (val models 280 and 290).

Test parts are rejected everywhere else (``build_vs*_cases`` raise on a test part); here they
are the point, and a guard makes sure a *dev/val* part never enters the test list.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

from .manifest import split_of
from .mode3_bench import CaseSpec
from .mode3_simjeb import SJCase
from .mode3_vs2 import VS2Case
from .synth import part_id_of

ROOT = Path(__file__).resolve().parents[2]
P3_TEST = (
    Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data")))
    / "benchmarks"
    / "experiments"
    / "brep_update"
    / "results"
    / "p3_test.jsonl"
)

STAGE_NAMES = {
    "s1_rigid": "1 rigid",
    "s2_scaling": "2 expansion / contraction",
    "s3_primitives": "3 primitives, non-affine fields",
    "s4_shafts_flanges": "4 shafts and flanges",
    "s5_disks_cover_plates": "5 disks and cover plates",
    "s6_bending_torsion_ovalisation": "6 bending / torsion / ovalisation on analytic parts",
    "s7_bspline_families": "7 B-spline families",
    "s8_brackets_blocks": "8 brackets and blocks with fillets / features",
}


def first_test_index(family: str, max_index: int = 80) -> int:
    for i in range(max_index):
        if split_of(part_id_of(family, i)) == "test":
            return i
    raise ValueError(f"no test part of {family!r} in the first {max_index} indices")


def heldout_inputs() -> list[str]:
    """The distinct part ids of the 24 Phase 2/3 rows, in first-appearance order."""
    seen: list[str] = []
    for line in P3_TEST.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["part"] not in seen:
            seen.append(r["part"])
    return seen


def build_heldout24_cases() -> list[VS2Case]:
    cases = []
    for pid in heldout_inputs():
        m = re.fullmatch(r"([a-z_]+?)_(\d+)_s(\d+)", pid)
        assert m, pid
        fam, idx = m.group(1), int(m.group(2))
        seed = next((b for b in range(200) if part_id_of(fam, idx, b) == pid), None)
        if seed is None:
            raise ValueError(f"{pid}: no base seed below 200 reproduces the part id")
        sp = split_of(pid)
        if sp != "test":
            raise ValueError(f"{pid}: expected a test part, got {sp}")
        for preserve in (False, True):
            suffix = "+preserve" if preserve else ""
            cases.append(VS2Case(f"{pid}__combined_0.1{suffix}", fam, idx, seed, pid, sp,
                                 "combined", 0.1, "heldout24", preserve))  # fmt: skip
    return cases


def _vs2(group: str, fam: str, field: str, amp: float = 0.1) -> VS2Case:
    i = first_test_index(fam)
    pid = part_id_of(fam, i)
    return VS2Case(f"{pid}__{field}_{amp}", fam, i, 0, pid, "test", field, amp, group)


def build_test_cases() -> tuple[list[CaseSpec], list[VS2Case]]:
    """(affine stage 1-2 cases, stage 3-8 cases) on test parts."""
    aff: list[CaseSpec] = []
    for fam in ("prim_box", "prim_cyl_cone", "prim_sph_torus"):
        i = first_test_index(fam)
        pid = part_id_of(fam, i)
        motions = ["rigid", "expansion"] + (["contraction"] if fam != "prim_sph_torus" else [])
        aff += [CaseSpec(f"{pid}__{m}", "synth", fam, i, pid, "test", m) for m in motions]
    nonaff = [
        _vs2("s3_primitives", "prim_cyl_cone", "bending"),
        _vs2("s3_primitives", "prim_cyl_cone", "torsion"),
        _vs2("s3_primitives", "prim_cyl_cone", "ovalisation"),
        _vs2("s3_primitives", "prim_box", "bending"),
        _vs2("s3_primitives", "prim_box", "local_bump"),
        _vs2("s3_primitives", "prim_sph_torus", "torsion"),
        _vs2("s3_primitives", "prim_sph_torus", "combined"),
        _vs2("s4_shafts_flanges", "shaft", "rigid"),
        _vs2("s4_shafts_flanges", "shaft", "torsion"),
        _vs2("s4_shafts_flanges", "flange", "axial_elongation"),
        _vs2("s4_shafts_flanges", "flange", "combined"),
        _vs2("s5_disks_cover_plates", "disk", "expansion"),
        _vs2("s5_disks_cover_plates", "disk", "bending"),
        _vs2("s5_disks_cover_plates", "cover_plate", "bending"),
        _vs2("s5_disks_cover_plates", "cover_plate", "combined"),
        _vs2("s6_bending_torsion_ovalisation", "shaft", "bending"),
        _vs2("s6_bending_torsion_ovalisation", "shaft", "ovalisation"),
        _vs2("s6_bending_torsion_ovalisation", "disk", "torsion"),
        _vs2("s7_bspline_families", "aerofoil", "bending"),
        _vs2("s7_bspline_families", "aerofoil", "combined"),
        _vs2("s7_bspline_families", "bspline_solid", "bending"),
        _vs2("s7_bspline_families", "bspline_solid", "combined"),
        _vs2("s8_brackets_blocks", "bracket", "bending"),
        _vs2("s8_brackets_blocks", "bracket", "torsion"),
        _vs2("s8_brackets_blocks", "bracket", "combined"),
        _vs2("s8_brackets_blocks", "block_fillets", "combined"),
        _vs2("s8_brackets_blocks", "block_features", "bending"),
    ]
    for c in (*aff, *nonaff):
        if c.split != "test" or split_of(c.part_id) != "test":
            raise ValueError(f"{c.case_id}: not a test part")
    return aff, nonaff


def simjeb_diag_cases() -> list[SJCase]:
    """Val models 280 (hor) and 290 (ver): default plan and ``preserve_parametrisation``."""
    out = []
    for model, lc in (("280", "hor"), ("290", "ver")):
        base = SJCase(f"simjeb_{model}__{lc}", model, lc, "val")
        out += [base, replace(base, case_id=base.case_id + "+preserve", preserve=True)]
    return out


def stage_of(case: CaseSpec | VS2Case) -> str:
    if isinstance(case, CaseSpec):
        return "s1_rigid" if case.motion == "rigid" else "s2_scaling"
    return case.group
