"""Mode 2 (reference CAD + deformed STL): known-answer cases built with ``rsbench.deform``.

The deformed STL is the exact field applied to a fine tessellation of the reference (float32),
so the true deformed shape is known; Mode 2 must reproduce it within the target, keep the
reference topology, flag ill-conditioned registrations and reject topology changes.
"""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from rsbench.deform import BendingParabolic, RigidMotion, UniformExpansion, make_mode2_input

from reshape.api import Status, morph_to_mesh
from reshape.kernel import ShapeHandle, write_step
from reshape.kernel.sampling import area_samples
from reshape.mesh import TriangleIndex, read_stl
from reshape.reference import register_rigid, slippage


def _stl(shape, fld, path, deflection=0.02):
    private = BRepBuilderAPI_Copy(shape, True, False).Shape()
    make_mode2_input(private, fld, path, deflection_mm=deflection, angular_rad=0.1)
    return path


@pytest.fixture
def step_of(tmp_path):
    def _write(shape, name="ref.step"):
        p = tmp_path / name
        write_step(ShapeHandle.from_shape(shape, "t"), p)
        return p

    return _write


def test_uniform_expansion_is_reproduced_on_the_exact_path(part_shape, step_of, tmp_path):
    ref = step_of(part_shape)
    stl = _stl(part_shape, UniformExpansion(0.05, 10.0), tmp_path / "exp.stl")
    r = morph_to_mesh(ref, stl, tolerance="standard", output_dir=tmp_path / "out")
    assert r.status is Status.SUCCESS, [i.code for i in r.issues]
    assert r.report.mode == "mode2"
    dev = r.report.sections["deviation"]
    assert dev["combined_max_error"]["upper_mm"] < 0.05
    assert "morph" not in r.report.sections  # affine field: exact transform path
    assert r.report.sections["registration"]["performed"] is False
    assert (tmp_path / "out" / "outputs" / "result.step").is_file()


@pytest.mark.slow
def test_bending_is_reproduced_by_the_morph_within_coarse(part_shape, step_of, tmp_path):
    ref = step_of(part_shape)
    fld = BendingParabolic(0.3, 20.0, axis=(0, 0, 1), centre=(0, 0, 5))
    stl = _stl(part_shape, fld, tmp_path / "bend.stl")
    r = morph_to_mesh(ref, stl, tolerance="coarse")
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    assert "morph" in r.report.sections
    obs = r.report.sections["observability"]
    assert obs["tangential_displacement"].startswith("assumed")
    assert any(f["n_slippable"] for f in obs["faces"])  # planes and the hole slide along


def test_registration_recovers_a_rigid_offset(tmp_path):
    shape = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    fld = RigidMotion(0.02, (0.3, 0.5, 1.0), (0, 0, 0), (0.4, -0.3, 0.2))
    stl = read_stl(_stl(shape, fld, tmp_path / "moved.stl", deflection=0.5))
    X = area_samples(ShapeHandle.from_shape(shape, "t"), 2.0)[0]
    index = TriangleIndex(stl.vertices, stl.triangles)
    R, t, info = register_rigid(X, index, stl.normals, max_distance_mm=5.0)
    Y = X @ R.T + t
    assert np.abs(Y - (X + fld.displacement(X))).max() < 1e-3
    assert not info["ill_conditioned"]


def test_turned_part_registration_is_flagged_ill_conditioned(step_of, tmp_path):
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0, 30.0).Shape()
    ref = step_of(cyl)
    stl = _stl(cyl, UniformExpansion(0.02, 10.0), tmp_path / "cyl.stl", deflection=0.05)
    r = morph_to_mesh(ref, stl, tolerance="coarse", register=True)
    assert r.issues_with("REFERENCE.REGISTRATION_ILL_CONDITIONED"), [i.code for i in r.issues]
    assert r.status is Status.SUCCESS  # the shape claim is unaffected


def test_a_removed_feature_is_a_topology_mismatch(part_shape, step_of, tmp_path):
    ref = step_of(part_shape)  # box with a through-hole
    solid_box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    stl = _stl(solid_box, UniformExpansion(0.0, 10.0), tmp_path / "nohole.stl", deflection=0.2)
    r = morph_to_mesh(ref, stl, tolerance="coarse")
    assert r.status is Status.FAILED
    assert r.issues_with("REFERENCE.TOPOLOGY_MISMATCH")


def test_stl_reader_and_slippage(tmp_path):
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0, 30.0).Shape()
    m = read_stl(_stl(cyl, UniformExpansion(0.0, 10.0), tmp_path / "c.stl", deflection=0.05))
    assert m.binary
    assert 0 < m.quantisation_mm < 1e-5
    assert 0.0 < m.sagitta_mm < 0.1  # faceting error of a 0.05 mm tessellation, estimated
    # slippage: a cylinder side slides along and around its axis (2), a plane in 3 ways
    X, N, lab = area_samples(ShapeHandle.from_shape(cyl, "c"), 1.0)
    s = {d["face"]: d["n_slippable"] for d in slippage(X, N, lab, 3)}
    kinds = sorted(s.values())
    assert kinds == [2, 3, 3], s


@pytest.mark.slow
def test_coarse_mesh_uses_vertices_and_sharp_edges(part_shape, step_of, tmp_path):
    """1.1: a coarse STL (0.2 mm, 0.5 rad; faceting estimate above COARSE_SAGITTA_MM) of a bent
    part: the facets are weighted by their chordal estimate, the vertices and the sharp edges
    anchor the field, and the true shape error (exact deformed surface to the result) stays
    within the coarse tier."""
    from reshape.kernel import BRepDistance, read_step

    ref = step_of(part_shape)
    fld = BendingParabolic(0.3, 20.0, axis=(0, 0, 1), centre=(0, 0, 5))
    stl = tmp_path / "bend_coarse.stl"
    make_mode2_input(BRepBuilderAPI_Copy(part_shape, True, False).Shape(), fld, stl,
                     deflection_mm=0.2, angular_rad=0.5)  # fmt: skip
    r = morph_to_mesh(ref, stl, tolerance="coarse", output_dir=tmp_path / "out")
    info = r.report.sections["correspondence"]["field"]
    assert info["coarse_mesh_anchors"] is True
    assert info["vertex_equations"] > 0
    assert info["edge_equations"] > 0
    assert info["facet_weighting"]
    assert r.status in (Status.SUCCESS, Status.INCONCLUSIVE), [i.code for i in r.issues]
    result = read_step(tmp_path / "out" / "outputs" / "result.step").handle
    X, _, _ = area_samples(ShapeHandle.from_shape(part_shape, "t"), 1.5)
    true = X + fld.displacement(X)
    assert BRepDistance(result).distance(true).distance.max() < 0.1
