"""Mode 1 As-Is assembly fixes: STEP round trip without lost edges, spindle torus, seams."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from rsbench.deform import UniformExpansion, make_mode2_input

from reshape.api import Status, reconstruct_mesh
from reshape.kernel import read_brep
from reshape.kernel.build import _segments, _start_key
from reshape.kernel.seam import seam_direction


def _stl(shape, path):
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     path, deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    return path


def _degenerated(shape) -> int:
    n, ex = 0, TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        n += BRep_Tool.Degenerated(topods.Edge(ex.Current()))
        ex.Next()
    return n


def test_a_closed_boundary_edge_starts_at_the_same_scrambled_vertex_from_both_sides():
    loop = [(v, w, 7) for v, w in zip(range(10, 20), [*range(11, 20), 10], strict=True)]
    ((chain, nb),) = _segments(loop)
    start = min(range(10, 20), key=_start_key)
    assert nb == 7
    assert chain[0] == chain[-1] == start
    back = [(w, v, 3) for v, w, _ in reversed(loop)]  # the neighbour's loop: other direction
    ((chain2, _),) = _segments(back)
    assert chain2[0] == start
    assert min(tuple(chain), tuple(reversed(chain))) == min(tuple(chain2), tuple(reversed(chain2)))
    # the starts of two circles numbered alike (seam vertices first) are not on one line
    assert min(range(0, 50), key=_start_key) != 0 or min(range(50, 100), key=_start_key) != 50


def test_the_seam_goes_into_the_largest_gap_between_the_corners():
    ang = np.radians([10.0, 40.0, 100.0])
    pts = np.stack([np.cos(ang), np.sin(ang), np.zeros(3)], 1) * 5.0
    x = seam_direction(np.zeros(3), np.array([0.0, 0, 1]), pts)
    assert np.degrees(np.arctan2(x[1], x[0])) % 360 == pytest.approx(235.0)


@pytest.mark.slow
def test_a_spindle_torus_keeps_its_outer_part_and_its_surface_type(tmp_path):
    from rsbench.synth.families import lemon_solid

    shape, _vol = lemon_solid(6.0, 9.6)
    r = reconstruct_mesh(_stl(shape, tmp_path / "lemon.stl"), tolerance="standard",
                         output_dir=tmp_path / "o")  # fmt: skip
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    assert r.report.sections["deviation"]["combined_max_error"]["upper_mm"] < 0.02
    rt = r.report.sections["roundtrip"]
    assert rt["passed"]
    assert rt["counts"] == rt["counts_reimported"]
    assert read_brep(tmp_path / "o" / "outputs" / "result.brep").index.surface_type_counts() == {
        "revolution": 1
    }


@pytest.mark.slow
@pytest.mark.parametrize(("family", "index"), [("prim_cyl_cone", 2), ("flange", 11)])
def test_benchmark_solids_keep_every_edge_in_the_step_round_trip(tmp_path, family, index):
    from rsbench.synth.generate import generate_part

    shape = generate_part(family, index).shape
    r = reconstruct_mesh(_stl(shape, tmp_path / "p.stl"), tolerance="standard",
                         output_dir=tmp_path / "o")  # fmt: skip
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    rt = r.report.sections["roundtrip"]
    assert rt["passed"]
    assert rt["counts"] == rt["counts_reimported"]
    assert _degenerated(read_brep(tmp_path / "o" / "outputs" / "result.brep").shape) == 0
