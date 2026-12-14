# ruff: noqa: PT018, PT011
"""Tests for rsbench.deform: fields, nodal I/O, validator and benchmark input generation."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from rsbench.deform import (
    AxialElongation,
    BendingArc,
    BendingParabolic,
    LocalBump,
    NodalFormatError,
    Ovalisation,
    RadialNonUniform,
    RigidMotion,
    Thresholds,
    Torsion,
    UniformExpansion,
    field_from_spec,
    ground_truth_samples,
    make_inverse,
    make_mode2_input,
    make_mode3_input,
    make_roundtrip_data,
    place_far,
    read_nodal_file,
    validate_nodal,
    validate_nodal_file,
    write_nodal_file,
)
from rsbench.deform.inputs import exact_deformed_shape
from rsbench.deform.nodal_io import NodalData, parse_nodal_text
from rsbench.deform.validate import _exact_distance
from rsbench.occ_utils import bounding_box, volume_mm3


def make_box():
    return BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40, 30, 20).Shape()


def make_cylinder():
    ax = gp_Ax2(gp_Pnt(0, 0, -30), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeCylinder(ax, 10.0, 60.0).Shape()


def make_box_hole():
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    return BRepAlgoAPI_Cut(make_box(), hole).Shape()


RNG = np.random.default_rng(0)
PTS = RNG.uniform(-20, 20, (50, 3))

ALL_FIELDS = [
    RigidMotion(0.01, (1, 2, 3), (1, 0, 0), (0.1, -0.2, 0.3)),
    UniformExpansion(0.1, 10.0, (1, 2, 3)),
    AxialElongation(0.1, 30.0, 0.3, (0, 1, 0)),
    BendingParabolic(0.1, 30.0, (0, 0, 1), (1, 0, 0)),
    BendingArc(0.5, 30.0, (0, 0, 1), (1, 0, 0)),
    Torsion(0.1, 10.0, 30.0),
    RadialNonUniform(0.1, 10.0, 0.5, 30.0),
    Ovalisation(0.1),
    LocalBump(0.2, 6.0, (3, 2, 1), (1, 1, 0)),
]


# -- fields -------------------------------------------------------------------------------


@pytest.mark.parametrize("fld", ALL_FIELDS, ids=lambda f: f.kind)
def test_field_basics_and_jacobian(fld):
    u = fld.displacement(PTS)
    assert u.shape == (50, 3) and u.dtype == np.float64
    J = fld.jacobian(PTS)
    h = 1e-6
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        num = (fld.displacement(PTS + e) - fld.displacement(PTS - e)) / (2 * h)
        assert np.max(np.abs(J[:, :, j] - num)) < 1e-6
    rebuilt = field_from_spec(fld.spec())
    assert np.allclose(rebuilt.displacement(PTS), u, atol=1e-12)


def test_direction_label_only():
    f_hot = UniformExpansion(0.1, 10.0, direction="cold_to_hot")
    f_cold = UniformExpansion(0.1, 10.0, direction="hot_to_cold")
    assert np.array_equal(f_hot.displacement(PTS), f_cold.displacement(PTS))
    assert f_hot.direction == "cold_to_hot"
    with pytest.raises(ValueError):
        UniformExpansion(direction="sideways")
    assert (f_hot + f_cold).direction == "unspecified"


def test_rigid_motion_preserves_volume_and_distances():
    shape = make_box_hole()
    f = RigidMotion(0.3, (1, 1, 0), (2, 0, 0), (5, -3, 1))
    moved = f.transform_shape(shape)
    assert volume_mm3(moved) == pytest.approx(volume_mm3(shape), rel=1e-10)
    a, b = PTS[:25], PTS[25:]
    d0 = np.linalg.norm(a - b, axis=1)
    d1 = np.linalg.norm(f.deform(a) - f.deform(b), axis=1)
    assert np.allclose(d0, d1, atol=1e-12)
    assert f.is_similarity and f.is_affine


def test_uniform_expansion_volume_scales_cubically():
    shape = make_box_hole()
    f = UniformExpansion(0.5, 10.0, (1, 2, 3))
    s = 1 + f.strain
    scaled = f.transform_shape(shape)
    assert volume_mm3(scaled) == pytest.approx(volume_mm3(shape) * s**3, rel=1e-10)
    assert np.allclose(f.deform(PTS), (PTS - [1, 2, 3]) * s + [1, 2, 3], atol=1e-12)


def test_axial_elongation_exact_gtransform():
    shape = make_box()  # extents 40 x 30 x 20; axis y with half_length 15
    f = AxialElongation(0.3, 15.0, 0.25, (0, 1, 0))
    e = 0.3 / 15.0
    out = f.transform_shape(shape)
    expected = volume_mm3(shape) * (1 - 0.25 * e) ** 2 * (1 + e)
    assert volume_mm3(out) == pytest.approx(expected, rel=1e-9)
    assert not f.is_similarity
    lo, hi = bounding_box(out)
    assert hi[1] == pytest.approx(15 * (1 + e)) and lo[1] == pytest.approx(-15 * (1 + e))
    assert hi[0] == pytest.approx(20 * (1 - 0.25 * e))


def test_affine_sum_and_translation_consistency():
    f = RigidMotion(0.01, (0, 0, 1)) + UniformExpansion(0.1, 10.0)
    assert f.is_affine
    g = f.translated((100, 0, 0))
    X = PTS
    assert np.allclose(g.displacement(X + [100, 0, 0]), f.displacement(X), atol=1e-12)
    shape = make_box()
    moved, g2 = place_far(shape, f, (100, 200, 300))
    exp_lo, _ = bounding_box(g2.transform_shape(moved))
    assert exp_lo[0] > 50


def test_bending_formulas():
    A, h = 0.4, 30.0
    p = BendingParabolic(A, h, (0, 0, 1), (1, 0, 0))
    X = np.array([[1.0, 2.0, 15.0], [0.0, 0.0, 30.0], [5.0, -3.0, 0.0]])
    assert np.allclose(p.displacement(X), [[A * 0.25, 0, 0], [A, 0, 0], [0, 0, 0]])
    arc = BendingArc(A, h, (0, 0, 1), (1, 0, 0))
    R = 1 / arc.kappa
    assert arc.kappa == pytest.approx(2 * A / h**2)
    # neutral axis point maps onto the circle of radius R about the centre of curvature
    s = 20.0
    Y = arc.deform(np.array([[0.0, 0.0, s]]))[0]
    assert np.hypot(Y[2], Y[0] - R) == pytest.approx(R, rel=1e-12)
    assert Y[2] == pytest.approx(R * np.sin(s / R))
    # fibre at t offset keeps its arc radius R - t
    Z = arc.deform(np.array([[2.0, 7.0, s]]))[0]
    assert np.hypot(Z[2], Z[0] - R) == pytest.approx(R - 2.0, rel=1e-12)
    assert Z[1] == pytest.approx(7.0)
    # small-angle agreement with the parabola at the neutral axis
    assert arc.displacement(np.array([[0, 0, 15.0]]))[0, 0] == pytest.approx(A * 0.25, rel=1e-3)


def test_torsion_formula():
    f = Torsion(0.2, 10.0, 30.0, axis=(0, 0, 1))
    phi_end = 0.2 / 10.0
    X = np.array([[10.0, 0.0, 30.0], [0.0, 10.0, 15.0], [3.0, 4.0, 0.0]])
    Y = f.deform(X)
    assert np.allclose(Y[0], [10 * np.cos(phi_end), 10 * np.sin(phi_end), 30.0])
    assert np.allclose(Y[1], [-10 * np.sin(phi_end / 2), 10 * np.cos(phi_end / 2), 15.0])
    assert np.allclose(Y[2], X[2])  # no twist at s = 0
    assert np.allclose(np.hypot(Y[:, 0], Y[:, 1]), np.hypot(X[:, 0], X[:, 1]))


def test_radial_ovalisation_bump():
    r = RadialNonUniform(0.1, 10.0, 0.5, 30.0)
    u = r.displacement(np.array([[10.0, 0, 0], [0.0, 10.0, 30.0], [0, 0, 5.0]]))
    assert np.allclose(u, [[0.1, 0, 0], [0, 0.15, 0], [0, 0, 0]])
    o = Ovalisation(0.1)
    uo = o.displacement(
        np.array([[10.0, 0, 0], [0, 10.0, 0], [10 / np.sqrt(2), 10 / np.sqrt(2), 0]])
    )
    assert np.allclose(uo, [[0.1, 0, 0], [0, -0.1, 0], [0, 0, 0]], atol=1e-12)
    b = LocalBump(0.2, 6.0, (0, 0, 0), (0, 0, 1))
    assert b.displacement(np.array([[0, 0, 0.0]]))[0, 2] == pytest.approx(0.2)
    assert np.all(b.displacement(np.array([[6.0, 0, 0], [0, 7.0, 0]])) == 0)


def test_inverse_exact_and_fixed_point():
    aff = RigidMotion(0.05, (0, 1, 0), (1, 1, 1), (0.2, 0, 0.1), direction="cold_to_hot")
    inv, rec = make_inverse(aff, PTS)
    assert rec["generated_test_data"] and rec["method"] == "exact_affine_inverse"
    assert rec["residual_max_mm"] < 1e-12
    assert inv.direction == "hot_to_cold" and aff.direction == "cold_to_hot"  # label swapped only
    assert np.allclose(inv.deform(aff.deform(PTS)), PTS, atol=1e-12)
    nonaff = BendingArc(0.5, 30.0, (0, 0, 1), (1, 0, 0)) + LocalBump(0.3, 8.0)
    inv2, rec2 = make_inverse(nonaff, PTS)
    assert rec2["method"] == "fixed_point_iteration"
    assert rec2["residual_max_mm"] < 1e-9
    assert rec2["roundtrip_error_max_mm"] < 1e-9


# -- nodal I/O ----------------------------------------------------------------------------


@pytest.mark.parametrize("delim", ["comma", "semicolon", "tab", "space"])
def test_nodal_roundtrip_delimiters(tmp_path, delim):
    ids = np.array([5, 7, 9])
    X = RNG.uniform(-5, 5, (3, 3))
    U = RNG.uniform(-0.1, 0.1, (3, 3))
    meta = {
        "units": "mm",
        "direction": "cold_to_hot",
        "source": "unit test",
        "coordinate_system": "global",
    }
    p = write_nodal_file(tmp_path / "n.csv", ids, X, U, meta, delimiter=delim)
    d = read_nodal_file(p)
    assert np.array_equal(d.ids, ids)
    assert np.array_equal(d.X, X) and np.array_equal(d.U, U)  # 17 digits is lossless
    assert d.metadata == {k: str(v) for k, v in meta.items()}
    assert d.n_columns == 7 and d.has_header


@pytest.mark.parametrize(
    "header",
    ["NodeID;X;Y;Z;UX;UY;UZ", "node,x,y,z,Ux,Uy,Uz", "ID\tX(mm)\tY(mm)\tZ(mm)\tU1\tU2\tU3",
     "NODE ID, X, Y, Z, DX, DY, DZ"],
)  # fmt: skip
def test_nodal_header_variants(header):
    d = "\t" if "\t" in header else ";" if ";" in header else ","
    row = d.join(["3", "1.5", "2", "3", "0.1", "0.2", "0.3"])
    out = parse_nodal_text(f"# Units: mm\n{header}\n{row}\n")
    assert out.ids.tolist() == [3] and out.U[0].tolist() == [0.1, 0.2, 0.3]
    assert out.metadata["units"] == "mm"


def test_nodal_no_header_and_reordered_header_and_errors():
    out = parse_nodal_text("1 0 0 0 0.1 0 0\n2 1 0 0 0.1 0 0\n")
    assert not out.has_header and out.n == 2 and out.delimiter == "whitespace"
    out = parse_nodal_text("X,Y,Z,UX,UY,UZ,Node ID\n1,2,3,0,0,1,9\n")
    assert out.ids[0] == 9 and out.X[0].tolist() == [1, 2, 3]
    with pytest.raises(NodalFormatError):
        parse_nodal_text("1,2,3,4,5,6\n")
    with pytest.raises(NodalFormatError):
        parse_nodal_text("a,b,c\n1,2,3\n")


# -- validator ----------------------------------------------------------------------------


def _vertex_nodes(shape, fld, tmp_path, deflection=0.7):
    m3 = make_mode3_input(shape, fld, tmp_path / "n.csv", deflection_mm=deflection)
    return read_nodal_file(m3.csv_path), m3


def test_mode3_vertex_nodes_on_nominal_cad(tmp_path):
    shape = make_box_hole()
    fld = UniformExpansion(0.1, 10.0, direction="cold_to_hot")
    data, m3 = _vertex_nodes(shape, fld, tmp_path)
    rep = validate_nodal(data, shape)
    assert rep.status == "pass", rep.summary()
    chk = rep.get("node_to_cad_distance").values
    assert chk["exact_max_mm"] < 1e-9
    assert rep.get("face_coverage").values["fraction"] == 1.0
    assert rep.get("units").status == "pass"
    assert m3.metadata["direction"] == "cold_to_hot"
    # exact distance of every node to the nominal CAD (kernel), small sample
    for i in range(0, data.n, max(1, data.n // 40)):
        assert _exact_distance(shape, data.X[i]) < 1e-9


def test_validator_flags_units_offset_duplicates_nan(tmp_path):
    shape = make_box_hole()
    data, _ = _vertex_nodes(shape, RigidMotion(0.0, translation=(0.1, 0, 0)), tmp_path)

    metres = NodalData(data.ids, data.X / 1000, data.U / 1000, {"units": "m"})
    rep = validate_nodal(metres, shape)
    assert rep.get("units").status == "fail" and "metres" in rep.get("units").message
    assert rep.get("declared_units").status == "fail"
    assert rep.status == "fail"

    inch = NodalData(data.ids, data.X / 25.4, data.U, {"units": "mm"})
    assert validate_nodal(inch, shape).get("units").status == "fail"

    shifted = NodalData(data.ids, data.X + [15.0, -8.0, 4.0], data.U, {"units": "mm"})
    rep = validate_nodal(shifted, shape)
    cs = rep.get("coordinate_system")
    assert cs.status in ("warn", "fail")
    assert np.allclose(cs.values["bbox_centre_shift_mm"], [15, -8, 4], atol=1e-9)
    assert rep.get("node_to_cad_distance").status != "pass"

    ids = data.ids.copy()
    ids[5] = ids[4]
    dup = NodalData(ids, data.X, data.U, {"units": "mm"})
    rep = validate_nodal(dup, shape)
    assert rep.get("duplicate_ids").status == "fail"
    assert rep.get("duplicate_ids").values["n_duplicate_ids"] == 1

    gap = NodalData(data.ids[data.ids != 3], data.X[data.ids != 3], data.U[data.ids != 3])
    assert validate_nodal(gap, shape).get("missing_ids").values["n_missing"] == 1

    X = data.X.copy()
    X[2, 1] = np.nan
    U = data.U.copy()
    U[3, 0] = np.inf
    bad = NodalData(data.ids, X, U, {"units": "mm"})
    rep = validate_nodal(bad, shape)
    f = rep.get("finite")
    assert f.status == "fail" and f.values["n_nan"] == 1 and f.values["n_inf"] == 1


def test_validator_displacement_and_columns(tmp_path):
    shape = make_box()
    data, _ = _vertex_nodes(shape, RigidMotion(0.0, translation=(0.1, 0, 0)), tmp_path)
    big = NodalData(data.ids, data.X, data.U * 1e4, {"units": "mm"})
    assert validate_nodal(big, shape).get("displacement_magnitude").status == "fail"
    p = tmp_path / "six.csv"
    p.write_text("1,2,3,4,5,6\n")
    rep = validate_nodal_file(p, shape)
    assert rep.get("columns").status == "fail" and rep.status == "fail"
    edges = np.array([[0, 1], [1, 2]])
    d2 = NodalData(data.ids, data.X, data.U)
    assert validate_nodal(d2, shape, connectivity=edges, thresholds=Thresholds()).get(
        "neighbour_jump"
    )


def test_validator_far_nodes_and_partial_coverage(tmp_path):
    shape = make_box()
    data, _ = _vertex_nodes(shape, RigidMotion(0.0, translation=(0.1, 0, 0)), tmp_path)
    keep = data.X[:, 2] > 0  # only the upper half of the box
    sub = NodalData(data.ids[keep], data.X[keep], data.U[keep], {"units": "mm"})
    rep = validate_nodal(sub, shape)
    assert rep.get("face_coverage").status in ("warn", "fail")
    assert rep.get("face_coverage").values["fraction"] < 1.0
    pts = data.X.copy()
    pts[: len(pts) // 4] += [100.0, 0.0, 0.0]
    shifted = NodalData(data.ids, pts, data.U, {"units": "mm"})
    assert validate_nodal(shifted, shape).get("nodes_far_from_cad").status in ("warn", "fail")


# -- inputs and ground truth ------------------------------------------------------------------


def test_mode2_stl_vertices_are_exact_field_images(tmp_path):
    shape = make_cylinder()
    fld = BendingParabolic(0.1, 30.0, (0, 0, 1), (1, 0, 0))
    m2 = make_mode2_input(shape, fld, tmp_path / "d.stl", deflection_mm=0.3)
    mesh = trimesh.load(m2.stl_path, force="mesh", process=False)
    assert len(mesh.faces) == len(m2.nominal_mesh.triangles)
    assert mesh.vertices.shape[0] >= len(m2.deformed_vertices)  # STL vertices are unwelded
    tri = m2.deformed_vertices[m2.nominal_mesh.triangles].reshape(-1, 3)
    assert np.max(np.abs(np.asarray(mesh.triangles).reshape(-1, 3) - tri)) < 1e-4  # float32
    assert m2.metadata["float32_quantisation_max_mm"] < 1e-5
    assert np.allclose(m2.deformed_vertices - m2.nominal_mesh.vertices,
                       fld.displacement(m2.nominal_mesh.vertices))  # fmt: skip


def test_mode2_noise_is_seeded_and_far_placement(tmp_path):
    shape, fld = place_far(make_box(), UniformExpansion(0.1, 10.0), (5000.0, -4000.0, 3000.0))
    a = make_mode2_input(shape, fld, tmp_path / "a.stl", noise_sigma_mm=0.01, seed=3)
    b = make_mode2_input(shape, fld, tmp_path / "b.stl", noise_sigma_mm=0.01, seed=3)
    c = make_mode2_input(shape, fld, tmp_path / "c.stl", noise_sigma_mm=0.01, seed=4)
    assert np.array_equal(a.noise, b.noise) and not np.array_equal(a.noise, c.noise)
    assert abs(np.std(a.noise) - 0.01) < 0.005
    assert a.metadata["float32_quantisation_max_mm"] > 1e-5  # float32 at 5000 mm
    assert a.deformed_vertices.mean(axis=0)[0] > 4000


def test_mode3_surface_sample_on_exact_faces(tmp_path):
    shape = make_box_hole()
    m3 = make_mode3_input(shape, LocalBump(0.1, 8.0), tmp_path / "s.csv", source="surface_sample",
                          n_samples=150, seed=1, digits=6)  # fmt: skip
    assert len(m3.ids) == 150 and m3.face_ids is not None
    assert np.max([_exact_distance(shape, p) for p in m3.X_exact[:40]]) < 1e-9
    d = read_nodal_file(m3.csv_path)
    assert np.max(np.abs(d.X - m3.X_exact)) <= 0.5e-6 + 1e-12  # rounded to 6 decimals
    m3b = make_mode3_input(shape, LocalBump(0.1, 8.0), tmp_path / "s2.csv", source="surface_sample",
                           n_samples=150, seed=1)  # fmt: skip
    assert np.array_equal(m3.X_exact, m3b.X_exact)


def test_gt_samples_lie_on_nominal_faces(tmp_path):
    shape = make_box_hole()
    gt = ground_truth_samples(shape, BendingArc(0.3, 30.0), spacing_mm=3.0)
    assert len(gt.face_ids) > 100 and len(gt.edge_ids) > 10
    assert set(gt.face_ids) == set(range(1, 8))  # 6 box faces plus the hole wall
    sel = np.linspace(0, len(gt.face_ids) - 1, 60).astype(int)
    assert max(_exact_distance(shape, gt.points_nominal[i]) for i in sel) < 1e-9
    esel = np.linspace(0, len(gt.edge_ids) - 1, 30).astype(int)
    assert max(_exact_distance(shape, gt.edge_points_nominal[i]) for i in esel) < 1e-9
    assert np.allclose(np.linalg.norm(gt.normals_nominal, axis=1), 1.0)
    # outward normals: a point on the top face (z = 10) has normal +z
    top = gt.points_nominal[:, 2] > 9.999999
    assert np.allclose(
        gt.normals_nominal[top & (np.abs(gt.normals_nominal[:, 2]) > 0.5)][:, 2], 1.0
    )
    assert np.allclose(gt.points_deformed - gt.points_nominal,
                       BendingArc(0.3, 30.0).displacement(gt.points_nominal))  # fmt: skip


def test_gt_affine_matches_exact_deformed_cad():
    shape = make_box_hole()
    fld = AxialElongation(0.4, 15.0, 0.3, (0, 1, 0), direction="cold_to_hot")
    gt = ground_truth_samples(shape, fld, spacing_mm=4.0)
    exact = exact_deformed_shape(shape, fld)
    sel = np.linspace(0, len(gt.face_ids) - 1, 50).astype(int)
    assert max(_exact_distance(exact, gt.points_deformed[i]) for i in sel) < 1e-8
    # deformed normals: perpendicular to the deformed surface (check on the planar +z face)
    top = (gt.points_nominal[:, 2] > 9.999999) & (np.abs(gt.normals_nominal[:, 2]) > 0.5)
    assert np.allclose(gt.normals_deformed[top], [0, 0, 1], atol=1e-12)
    with pytest.raises(ValueError):
        exact_deformed_shape(shape, BendingArc(0.1, 30.0))


def test_roundtrip_data(tmp_path):
    shape = make_cylinder()
    fwd = BendingArc(0.4, 30.0, (0, 0, 1), (1, 0, 0), direction="cold_to_hot")
    out = make_roundtrip_data(shape, fwd, tmp_path / "f.csv", tmp_path / "i.csv", deflection_mm=1.0)
    inv = read_nodal_file(out["inverse_csv"])
    f = read_nodal_file(tmp_path / "f.csv")
    assert (
        inv.metadata["generated_test_data"] == "true" and inv.metadata["direction"] == "hot_to_cold"
    )
    assert np.max(np.linalg.norm(inv.X + inv.U - f.X, axis=1)) < 1e-9
    assert out["record"]["residual_max_mm"] < 1e-9
    assert np.allclose(inv.X, f.X + f.U)
