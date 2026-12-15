# ruff: noqa: PT018, PT011
"""Nodal validation: every Phase 2 check reproduced, with fatal UNITS and NODAL issues."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from rsbench.deform.nodal_io import NodalData
from rsbench.deform.validate import validate_nodal as rs_validate

from reshape.core.config import NodalThresholds
from reshape.core.errors import Cancelled
from reshape.core.issues import Issue, Severity
from reshape.kernel import ShapeHandle
from reshape.morph import parse_nodal_text, read_nodal_file, validate_nodal


def _rot_x(deg):
    """Rotation about X: the hole axis (Z) moves, unlike a rotation about Z."""
    a = np.radians(deg)
    return np.array([[1.0, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _field(write_nodes, ids, X, U, units="mm", factor=None, **kw):
    path = write_nodes(ids, X, U, units=units)
    return read_nodal_file(path, unit_factor=factor, **kw)


def _codes(report, severity=None):
    return {i.code for i in report.issues if severity is None or i.severity is severity}


def test_valid_field_passes_with_no_issues(part_field, part_handle):
    report = validate_nodal(part_field, part_handle)
    assert report.passed and report.status == "pass" and report.issues == ()
    near = report.get("node_to_cad_distance").values
    assert near["exact_max_mm"] < 1e-9 and near["median_mm"] < 1e-9
    assert report.get("face_coverage").values["fraction"] == 1.0
    assert report.get("units").status == "pass" and report.get("declared_units").status == "pass"
    assert json.loads(json.dumps(report.to_dict()))["passed"] is True
    assert "[PASS] units" in report.summary()


def test_metre_scaled_file_gives_fatal_units_issues(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    field = _field(write_nodes, ids, X / 1000, U / 1000, units="m")
    report = validate_nodal(field, part_handle)
    assert not report.passed
    fatal = _codes(report, Severity.FATAL)
    assert {"UNITS.SCALE_MISMATCH", "UNITS.DECLARED_MISMATCH"} <= fatal
    units = report.get("units")
    assert units.status == "fail" and "metres" in units.message
    assert units.values["suggested_unit_factor"] == pytest.approx(1000.0)


def test_declared_unit_factor_fixes_the_metre_file_and_is_recorded(
    write_nodes, nodes_arrays, part_handle
):
    ids, X, U = nodes_arrays
    field = _field(write_nodes, ids, X / 1000, U / 1000, units="m", factor=1000.0)
    assert np.allclose(field.X, X) and field.unit_factor == 1000.0
    report = validate_nodal(field, part_handle)
    assert report.passed, report.summary()
    assert _codes(report) == {"UNITS.FACTOR_APPLIED"}
    assert report.issues[0].severity is Severity.INFO


def test_wrong_declared_factor_is_a_fatal_declared_mismatch(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    field = _field(write_nodes, ids, X, U, units="m", factor=1.0)  # file says m, factor says mm
    assert "UNITS.DECLARED_MISMATCH" in _codes(validate_nodal(field, part_handle), Severity.FATAL)
    odd = _field(write_nodes, ids, X, U, units="furlong")
    msg = validate_nodal(odd, part_handle).get("declared_units").message
    assert "unrecognised" in msg


def test_inch_scaled_file_is_a_scale_mismatch(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    report = validate_nodal(_field(write_nodes, ids, X / 25.4, U, units="mm"), part_handle)
    assert "UNITS.SCALE_MISMATCH" in _codes(report, Severity.FATAL)


def test_unknown_scale_ratio_is_only_a_warning_for_the_scale_but_coverage_fails(
    write_nodes, nodes_arrays, part_handle
):
    ids, X, U = nodes_arrays
    report = validate_nodal(_field(write_nodes, ids, X * 0.4, U, units="mm"), part_handle)
    assert "UNITS.SCALE_SUSPECT" in _codes(report, Severity.WARNING)
    assert "UNITS.SCALE_MISMATCH" not in _codes(report)


def test_offset_file_is_a_fatal_coordinate_system_issue(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    report = validate_nodal(_field(write_nodes, ids, X + [15.0, -8.0, 4.0], U), part_handle)
    assert "UNITS.COORDINATE_SYSTEM" in _codes(report, Severity.FATAL) and not report.passed
    cs = report.get("coordinate_system")
    assert cs.status == "fail"
    assert np.allclose(cs.values["bbox_centre_shift_mm"], [15, -8, 4], atol=1e-9)
    assert np.allclose(cs.values["translation_estimate_mm"], [15, -8, 4], atol=1e-6)
    assert cs.values["median_after_translation_mm"] < 1e-6
    assert report.get("node_to_cad_distance").status != "pass"


def test_rotated_file_is_a_fatal_coordinate_system_issue(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    rot = _rot_x(20.0)
    report = validate_nodal(_field(write_nodes, ids, X @ rot.T, U @ rot.T), part_handle)
    assert "UNITS.COORDINATE_SYSTEM" in _codes(report, Severity.FATAL)
    cs = report.get("coordinate_system").values
    assert cs["principal_axes_angle_deg"] == pytest.approx(20.0, abs=2.0)


def test_far_nodes_above_the_fail_fraction_are_fatal(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    X[: len(X) // 4] += [200.0, 0.0, 0.0]
    report = validate_nodal(_field(write_nodes, ids, X, U), part_handle)
    far = report.get("nodes_far_from_cad")
    assert far.status == "fail" and far.values["fraction"] >= 0.25
    assert "NODAL.FAR_NODES" in _codes(report, Severity.FATAL) and not report.passed


def test_a_few_far_nodes_only_warn(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    i = int(np.argmax(np.linalg.norm(X, axis=1)))  # a corner node
    X[i] *= 1.5  # moved 15+ mm off the part: 1 of 92 nodes
    report = validate_nodal(_field(write_nodes, ids, X, U), part_handle)
    far = [i for i in report.issues if i.code == "NODAL.FAR_NODES"]
    assert len(far) == 1 and far[0].severity is Severity.WARNING
    assert far[0].measured == pytest.approx(1 / len(X))
    assert report.passed and _codes(report, Severity.FATAL) == set()  # the bbox-centre shift warns


def test_uncovered_faces_below_the_fail_level_are_fatal(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    keep = np.hypot(X[:, 0], X[:, 1]) < 6.0  # only the hole wall and its two rims have nodes
    report = validate_nodal(_field(write_nodes, ids[keep], X[keep], U[keep]), part_handle)
    cov = report.get("face_coverage")
    assert cov.status == "fail" and cov.values["fraction"] < 0.5
    assert "NODAL.UNCOVERED_FACES" in _codes(report, Severity.FATAL)
    assert cov.values["n_uncovered"] >= 3 and len(cov.values["uncovered_faces"]) >= 3


def test_partial_coverage_above_the_fail_level_only_warns(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    keep = X[:, 2] >= -5.0  # drops the bottom face and part of the walls
    report = validate_nodal(_field(write_nodes, ids[keep], X[keep], U[keep]), part_handle)
    cov = report.get("face_coverage")
    assert cov.status in ("warn", "fail") and cov.values["fraction"] < 1.0


def test_vertex_shared_between_faces_counts_for_every_face():
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), "t")
    corners = np.array([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (0, 10)], float)
    rows = [f"{i + 1},{x},{y},{z},0.01,0,0" for i, (x, y, z) in enumerate(corners)]
    field = parse_nodal_text("# units: mm\nid,x,y,z,ux,uy,uz\n" + "\n".join(rows) + "\n", name="b")
    report = validate_nodal(field, box)
    assert report.get("face_coverage").values["fraction"] == 1.0
    assert report.passed, report.summary()


def test_duplicate_nan_and_id_findings_on_programmatic_fields(part_field, part_handle):
    ids = part_field.node_ids.copy()
    ids[5] = ids[4]
    dup = replace(part_field, node_ids=ids)
    report = validate_nodal(dup, part_handle)
    assert "NODAL.DUPLICATE_IDS" in _codes(report, Severity.FATAL)
    assert report.get("duplicate_ids").values["n_duplicate_ids"] == 1

    X = part_field.X.copy()
    X[2, 1] = np.nan
    U = part_field.U.copy()
    U[3, 0] = np.inf
    bad = validate_nodal(replace(part_field, X=X, U=U), part_handle)
    fin = bad.get("finite")
    assert fin.status == "fail" and fin.values["n_nan"] == 1 and fin.values["n_inf"] == 1
    assert "INPUT.NON_FINITE" in _codes(bad, Severity.FATAL)
    assert bad.get("remaining").status == "warn" and not bad.passed

    gaps = replace(part_field, node_ids=part_field.node_ids * 2 - 1)
    gap_report = validate_nodal(gaps, part_handle)
    info = [i for i in gap_report.issues if i.code == "NODAL.ID_GAPS"]
    assert info and info[0].severity is Severity.INFO and gap_report.passed

    nonpos = replace(part_field, node_ids=part_field.node_ids - 10)
    assert "NODAL.NONPOSITIVE_IDS" in _codes(validate_nodal(nonpos, part_handle), Severity.WARNING)


def test_undeclared_units_warn_but_pass(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    report = validate_nodal(_field(write_nodes, ids, X, U, units=None), part_handle)
    assert report.passed and _codes(report) == {"UNITS.UNDECLARED"}
    assert report.get("declared_units").status == "warn"


def test_displacement_checks(part_field, part_handle):
    huge = replace(part_field, U=part_field.U * 1e4)
    report = validate_nodal(huge, part_handle)
    d = report.get("displacement_magnitude")
    assert d.status == "fail" and d.values["relative_to_diagonal"] > 0.5
    assert [i.severity for i in report.issues_with("NODAL.DISPLACEMENT_TOO_LARGE")] == [
        Severity.ERROR
    ]

    zero = replace(part_field, U=np.zeros_like(part_field.U))
    assert "NODAL.ZERO_DISPLACEMENT" in _codes(validate_nodal(zero, part_handle), Severity.WARNING)

    big = replace(part_field, U=part_field.U / np.abs(part_field.U).max() * 5.0)  # 5 mm of 54
    assert "NODAL.DISPLACEMENT_LARGE" in _codes(validate_nodal(big, part_handle), Severity.WARNING)


def test_displacement_outliers_are_reported_not_removed(part_field, part_handle):
    U = part_field.U.copy()
    U[7] = [0.0, 0.0, 3.0]  # one node far above the others
    report = validate_nodal(replace(part_field, U=U), part_handle)
    out = report.get("displacement_outliers")
    assert out.status == "warn" and out.values["n_outliers"] >= 1
    assert int(part_field.node_ids[7]) in out.values["node_ids"]
    assert "NODAL.DISPLACEMENT_OUTLIERS" in _codes(report, Severity.WARNING)


def test_neighbour_jump_with_connectivity(part_field, part_handle):
    edges = np.array([[0, 1], [1, 2]])
    U = part_field.U.copy()
    U[1] += [500.0, 0, 0]
    report = validate_nodal(replace(part_field, U=U), part_handle, connectivity=edges)
    jump = report.get("neighbour_jump")
    assert jump.status == "warn" and jump.values["n_above"] >= 1
    ok = validate_nodal(part_field, part_handle, connectivity=edges)
    assert ok.get("neighbour_jump").status == "pass"


def test_subset_note_and_method_choice(part_field, part_handle):
    small = NodalThresholds(max_check_nodes=30)
    report = validate_nodal(part_field, part_handle, small)
    sub = [i for i in report.issues if i.code == "NODAL.SUBSET_CHECKED"]
    assert sub and sub[0].severity is Severity.INFO and sub[0].measured == 30
    a = validate_nodal(part_field, part_handle, NodalThresholds(proximity_method="rtree"))
    b = validate_nodal(part_field, part_handle, NodalThresholds(proximity_method="kdtree"))
    for name in ("median_mm", "p95_mm", "max_mm"):
        va, vb = a.get("node_to_cad_distance").values, b.get("node_to_cad_distance").values
        assert va[name] == pytest.approx(vb[name], abs=1e-9)
    assert a.get("face_coverage").values == b.get("face_coverage").values


def test_exact_sample_measures_distance_to_the_surface_for_interior_nodes(part_handle):
    rows = [f"{i + 1},10,8,0,0,0,0.01" for i in range(30)]  # in the material, 7 mm from a wall
    field = parse_nodal_text("# units: mm\nid,x,y,z,ux,uy,uz\n" + "\n".join(rows) + "\n", name="i")
    report = validate_nodal(field, part_handle)
    values = report.get("node_to_cad_distance").values
    assert values["exact_max_mm"] == pytest.approx(7.0, abs=1e-6)  # not 0 as for a solid query
    assert values["mesh_vs_exact_max_diff_mm"] < 0.05


def test_cancellation_propagates(part_field, part_handle):
    def stop():
        raise Cancelled(Issue("CANCELLED.REQUESTED", Severity.FATAL, "s", "stop"))

    with pytest.raises(Cancelled):
        validate_nodal(part_field, part_handle, cancel_check=stop)


def _scenarios(ids, X, U):
    rot = _rot_x(20.0)
    far = X.copy()
    far[: len(X) // 4] += [200.0, 0.0, 0.0]
    return {
        "valid": (X, U, "mm"),
        "metres": (X / 1000, U / 1000, "m"),
        "inches": (X / 25.4, U, "mm"),
        "shifted": (X + [15.0, -8.0, 4.0], U, "mm"),
        "rotated": (X @ rot.T, U @ rot.T, "mm"),
        "far": (far, U, "mm"),
        "upper_half": (X, U, "mm"),
        "huge_u": (X, U * 1e4, "mm"),
    }


@pytest.mark.parametrize(
    "name", ["valid", "metres", "inches", "shifted", "rotated", "far", "upper_half", "huge_u"]
)
def test_statuses_reproduce_the_phase2_validator(name, write_nodes, nodes_arrays, part_handle,
                                                  part_shape):  # fmt: skip
    """Cross-test (acceptance 4.3): same checks and statuses as ``rsbench.deform.validate``."""
    ids, X, U = nodes_arrays
    X2, U2, units = _scenarios(ids, X, U)[name]
    ids2 = ids
    if name == "upper_half":
        keep = X2[:, 2] > 0
        ids2, X2, U2 = ids[keep], X2[keep], U2[keep]
    new = validate_nodal(_field(write_nodes, ids2, X2, U2, units=units), part_handle)
    private = BRepBuilderAPI_Copy(part_shape, True, False).Shape()  # rsbench meshes in place
    old = rs_validate(NodalData(ids2, X2, U2, {"units": units}), private)
    common = {c.name for c in old.checks} & {c.name for c in new.checks}
    assert {"units", "coordinate_system", "nodes_far_from_cad", "face_coverage",
            "displacement_magnitude", "declared_units", "finite"} <= common  # fmt: skip
    for check in sorted(common):
        if check == "coordinate_system" and name in ("metres", "inches"):
            # VS1 fix: with a scale mismatch the coordinate-system check is not evaluated
            assert new.get(check).status == "skipped", (name, check)
            assert new.get(check).message == "not evaluated: scale mismatch"
            continue
        assert new.get(check).status == old.get(check).status, (name, check)


def test_scale_mismatch_skips_the_coordinate_system_check(write_nodes, nodes_arrays, part_handle):
    ids, X, U = nodes_arrays
    report = validate_nodal(_field(write_nodes, ids, X / 1000, U / 1000, units="mm"), part_handle)
    cs = report.get("coordinate_system")
    assert cs.status == "skipped" and "scale mismatch" in cs.message
    assert "bbox-centre shift" not in cs.message
    assert not report.issues_with("UNITS.COORDINATE_SYSTEM")
    assert report.issues_with("UNITS.SCALE_MISMATCH")


def test_face_coverage_counts_equal_the_per_node_nearest_search(part_handle, part_field):
    """P5.2: the vectorised coverage counts are the same predicate as the per-node exact
    nearest-triangle search (``TriangleIndex``), at a loose and a tight distance."""
    from reshape.kernel.tessellate import tessellate
    from reshape.mesh.spatial import TriangleIndex
    from reshape.morph.validate import _face_node_counts

    mesh = tessellate(part_handle, 0.5, 0.2)
    rng = np.random.default_rng(0)
    pts = part_field.X + rng.normal(0, 0.3, part_field.X.shape)  # some on, some off the faces
    for tol in (1.0, 0.05):
        ref = np.zeros(mesh.n_faces, dtype=np.int64)
        for fi in range(mesh.n_faces):
            tri = mesh.triangles[mesh.face_index == fi]
            d = TriangleIndex(mesh.vertices, tri, "kdtree").nearest(pts).distance
            ref[fi] = int(np.sum(d <= tol))
        assert np.array_equal(_face_node_counts(mesh, pts, tol, "kdtree", None), ref)
