"""Mode 1 As-Is: closed STL -> valid B-Rep solid (analytic faces where they fit, else faceted)."""

from __future__ import annotations

import struct

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt
from rsbench.deform import UniformExpansion, make_mode2_input

from reshape import cli
from reshape.api import Status, reconstruct_mesh
from reshape.mesh.stl import read_stl
from reshape.recon.reconstruct import reconstruct, solid_checks


def _stl(shape, path, deflection=0.01):
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     path, deflection_mm=deflection, angular_rad=0.1)  # fmt: skip
    return path


def _box_with_hole():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    return BRepAlgoAPI_Cut(box, hole).Shape()


def test_box_with_hole_becomes_an_analytic_solid(tmp_path):
    stl = _stl(_box_with_hole(), tmp_path / "part.stl")
    r = reconstruct_mesh(stl, tolerance="standard", output_dir=tmp_path / "out")
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    rec = r.report.sections["reconstruction"]
    assert rec["level"] == "analytic"
    assert rec["region_types"] == {"cylinder": 1, "plane": 6}
    assert r.report.sections["deviation"]["combined_max_error"]["upper_mm"] < 0.01
    assert all(r.report.verdicts[c] == "pass" for c in ("S1", "S2", "S3", "S4"))
    assert (tmp_path / "out" / "outputs" / "result.step").is_file()


def test_an_open_mesh_is_rejected(tmp_path):
    stl = _stl(BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape(), tmp_path / "box.stl", 0.5)
    data = stl.read_bytes()
    n = int.from_bytes(data[80:84], "little")  # drop the last triangle: a hole in the mesh
    stl.write_bytes(data[:80] + struct.pack("<I", n - 1) + data[84 : 84 + 50 * (n - 1)])
    r = reconstruct_mesh(stl, tolerance="standard")
    assert r.status is Status.FAILED
    assert r.issues_with("MESH.NOT_CLOSED")


def test_a_mesh_with_several_bodies_is_rejected(tmp_path):
    """One solid cannot hold them; a loose ball in a cavity used to be delivered as a success."""
    import trimesh

    from reshape.retopo import facade

    wall = trimesh.creation.icosphere(subdivisions=2, radius=9.0)
    wall.invert()
    ball = trimesh.creation.icosphere(subdivisions=2, radius=4.0)
    stl = tmp_path / "rattle.stl"
    trimesh.util.concatenate([trimesh.creation.box((24.0,) * 3), wall, ball]).export(stl)
    r = reconstruct_mesh(stl, output_dir=tmp_path / "out")
    assert r.status is Status.FAILED
    (issue,) = r.issues_with("MESH.SEVERAL_BODIES")
    assert "2 separate bodies" in issue.message
    assert set(r.outputs) == {"report", "report_md"}
    with pytest.raises(ValueError, match="2 separate bodies"):
        facade.start(stl, tmp_path / "session")


def _wave_solid():
    pts = TColgp_Array1OfPnt(1, 5)
    for i, (x, y) in enumerate([(0, 0), (10, 4), (20, -3), (30, 5), (40, 0)]):
        pts.SetValue(i + 1, gp_Pnt(x, y, 0))
    curve = GeomAPI_PointsToBSpline(pts).Curve()
    w = BRepBuilderAPI_MakeWire()
    w.Add(BRepBuilderAPI_MakeEdge(curve).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(40, 0, 0), gp_Pnt(40, -15, 0)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(40, -15, 0), gp_Pnt(0, -15, 0)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(0, -15, 0), gp_Pnt(0, 0, 0)).Edge())
    face = BRepBuilderAPI_MakeFace(w.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 8)).Shape()


@pytest.mark.slow
def test_a_freeform_face_becomes_a_bspline_face(tmp_path):
    stl = _stl(_wave_solid(), tmp_path / "wave.stl", 0.02)
    r = reconstruct_mesh(stl, tolerance="coarse")
    assert not r.issues_with("BREP.FACETED_FALLBACK")
    rec = r.report.sections["reconstruction"]
    assert rec["level"] == "analytic_freeform"
    assert rec["freeform_faces"] == 1
    assert all(r.report.verdicts[c] == "pass" for c in ("S1", "S2", "S3"))
    assert r.status in (Status.SUCCESS, Status.INCONCLUSIVE)
    assert r.report.sections["deviation"]["combined_max_error"]["upper_mm"] < 0.1


@pytest.mark.slow
def test_without_freeform_fits_a_freeform_face_is_never_a_complete_reconstruction(tmp_path):
    stl = read_stl(_stl(_wave_solid(), tmp_path / "wave.stl", 0.02))
    handle, info, model = reconstruct(stl.vertices, stl.triangles, fit_tol_mm=0.05,
                                      sew_tol_mm=0.01, freeform=False)  # fmt: skip
    # the wave is no analytic surface: faceted, alone or in a mixed solid, never complete
    assert info["level"] in ("mixed", "faceted")
    if info["level"] == "mixed":
        assert 0.0 < info["fitted_area_share"] < 1.0
    assert model is None
    assert info["freeform_faces"] == 0
    assert all(c["status"] == "pass" for c in solid_checks(handle)[:3])


def test_cli_mode1(tmp_path, capsys):
    stl = _stl(_box_with_hole(), tmp_path / "part.stl")
    code = cli.main(["mode1", "--mesh", str(stl), "--tier", "standard", "--out",
                     str(tmp_path / "job")])  # fmt: skip
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK, out
    assert "best tier passed:" in out


def test_a_mixed_solid_failing_its_accuracy_is_replaced_by_facets(tmp_path, monkeypatch):
    import reshape.pipeline.mode1 as m1
    from reshape.core.tolerance import Measurement, Verdict
    from reshape.reference.estimate import ShapeDeviation

    real = m1.reconstruct

    def mixed(*a, **k):  # the real solid, reported as a partial (mixed) result
        handle, info, _model = real(*a, **k)
        info.update(level="mixed", freeform_regions=1, fitted_area_share=0.9)
        return handle, info, None

    def failing(*_a, **_k):
        m = Measurement(1.0, 1.0, "estimated", "forced", 1)
        return lambda _res: ShapeDeviation(m, m, m, Verdict.FAIL, {})

    monkeypatch.setattr(m1, "reconstruct", mixed)
    monkeypatch.setattr(m1, "shape_measure", failing)
    r = reconstruct_mesh(_stl(_box_with_hole(), tmp_path / "part.stl"), tolerance="standard",
                         output_dir=tmp_path / "job")  # fmt: skip
    rec = r.report.sections["reconstruction"]
    assert rec["level"] == "faceted"
    assert rec["mixed_rejected"] == "accuracy"
    said = r.report.sections["network_consistency"]["first_unresolved"]
    assert said["detail"] == "the mixed solid failed its accuracy"  # not of the mixed solid only
    assert r.report.verdicts["cad_reconstruction"] == "none"
    assert "BREP.FACETED_FALLBACK" in {i.code for i in r.issues}
