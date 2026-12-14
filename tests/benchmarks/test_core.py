"""Core benchmark framework: tolerances, splits, tessellation labels, I/O, rtree."""

import math

import numpy as np
import pytest
from rsbench import manifest, occ_utils, tolerances


def test_tiers_are_the_phase2_targets():
    assert tolerances.TIERS_MM == {
        "ultra_precision": 0.001,
        "high_precision": 0.005,
        "engineering": 0.010,
        "standard": 0.050,
        "coarse": 0.100,
    }


def test_target_combines_absolute_and_relative():
    t = tolerances.ToleranceTarget(absolute_mm=0.01, relative=1e-5)
    assert t.value_mm(100.0) == pytest.approx(0.001)  # relative is stricter
    assert t.value_mm(10_000.0) == pytest.approx(0.01)
    loose = tolerances.ToleranceTarget(absolute_mm=0.01, relative=1e-5, combine="looser")
    assert loose.value_mm(100.0) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="absolute or a relative"):
        tolerances.ToleranceTarget()


def test_float32_floor_makes_ultra_precision_unresolvable_far_from_origin():
    near = tolerances.InputCharacteristics(
        max_abs_coordinate_mm=100.0, diagonal_mm=100.0, coordinate_precision="float32"
    )
    far = tolerances.InputCharacteristics(
        max_abs_coordinate_mm=50_000.0, diagonal_mm=100.0, coordinate_precision="float32"
    )
    assert (
        tolerances.judge(0.0005, tolerances.ToleranceTarget.tier("ultra_precision"), near).status
        == "pass"
    )
    # 2^-24 * 50 m = 0.003 mm > 0.001 mm
    assert (
        tolerances.judge(0.0005, tolerances.ToleranceTarget.tier("ultra_precision"), far).status
        == "not_resolvable"
    )
    report = tolerances.tier_report(0.02, near)
    assert report["coarse"] == "pass"
    assert report["engineering"] == "fail"


def test_splits_are_deterministic_and_balanced():
    keys = [f"model_{i:05d}" for i in range(5000)]
    first = [manifest.split_of(k) for k in keys]
    assert first == [manifest.split_of(k) for k in reversed(keys)][::-1]
    shares = {s: first.count(s) / len(keys) for s in ("dev", "val", "test")}
    assert shares["dev"] == pytest.approx(0.6, abs=0.03)
    assert shares["test"] == pytest.approx(0.2, abs=0.03)


def test_tessellation_labels_and_exact_vertices(make_part, reference):
    shape = make_part()
    mesh = occ_utils.tessellate(shape, 0.05, 0.3)
    faces = occ_utils.face_map(shape)
    assert set(np.unique(mesh.face_ids)) == set(range(1, faces.Size() + 1))
    # vertices of the hole wall lie on the exact cylinder
    cyl = [
        i
        for i in range(1, faces.Size() + 1)
        if occ_utils.surface_type(faces.FindKey(i)) == "cylinder"
    ]
    assert len(cyl) == 1
    vids = np.unique(mesh.triangles[mesh.face_ids == cyl[0]])
    cx, cy = reference.hole_center_xy
    r = np.hypot(mesh.vertices[vids, 0] - cx, mesh.vertices[vids, 1] - cy)
    assert np.max(np.abs(r - reference.hole_radius)) < 1e-9
    # welded and closed: every edge is shared by exactly two triangles
    e = np.sort(
        np.concatenate(
            [mesh.triangles[:, [0, 1]], mesh.triangles[:, [1, 2]], mesh.triangles[:, [2, 0]]]
        ),
        axis=1,
    )
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_exact_properties_and_step_roundtrip(make_part, reference, tmp_path):
    shape = make_part()
    assert occ_utils.is_valid(shape)
    assert occ_utils.volume_mm3(shape) == pytest.approx(reference.volume, rel=1e-9)
    path = tmp_path / "part.step"
    occ_utils.write_step(shape, path)
    back = occ_utils.read_step(path)
    assert occ_utils.volume_mm3(back) == pytest.approx(reference.volume, rel=1e-9)
    assert occ_utils.face_map(back).Size() == occ_utils.face_map(shape).Size()


def test_binary_stl_is_float32(make_part, tmp_path):
    import trimesh

    mesh = occ_utils.tessellate(make_part(), 0.1, 0.5)
    path = tmp_path / "part.stl"
    occ_utils.write_stl_binary(mesh, path)
    back = trimesh.load_mesh(path)
    assert len(back.faces) == len(mesh.triangles)
    assert back.is_watertight
    err = np.abs(back.vertices.max(axis=0) - mesh.vertices.max(axis=0))
    assert np.all(err <= 2.0**-24 * 64 + 1e-12)


def test_rtree_enables_trimesh_proximity():
    import trimesh

    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    _, dist, _ = trimesh.proximity.closest_point(box, [[3.0, 0.0, 0.0]])
    assert dist[0] == pytest.approx(2.0)
    assert box.contains([[0.0, 0.0, 0.0]])[0]
    mc = trimesh.curvature.discrete_mean_curvature_measure(box, [[1.0, 1.0, 1.0]], 0.1)
    assert math.isfinite(mc[0])
