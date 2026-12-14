"""Metrics framework against analytic answers (fast; no stored data)."""

import json

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, topods
from rsbench import occ_utils as ou
from rsbench.metrics import (
    brep,
    continuity,
    displacement,
    distance,
    features,
    perf,
    report,
    sampling,
    segmentation,
)


def box(a=10.0, b=20.0, c=30.0):
    return BRepPrimAPI_MakeBox(a, b, c).Shape()


def moved(shape, v):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*v))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def scaled(shape, s):
    t = gp_Trsf()
    t.SetScale(gp_Pnt(0, 0, 0), s)
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def filleted_box(r=2.0):
    shape = box()
    mk = BRepFilletAPI_MakeFillet(shape)
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = []
    while exp.More():
        e = topods.Edge(exp.Current())
        if not any(e.IsSame(s) for s in seen):
            seen.append(e)
            p0 = ou.bounding_box(e)
            if abs((p0[1] - p0[0])[2]) > 1.0:  # vertical edges only
                mk.Add(r, e)
        exp.Next()
    return mk.Shape()


# ------------------------------------------------------------------ sampling / distance


def test_samples_lie_on_exact_surface_and_follow_area():
    sph = BRepPrimAPI_MakeSphere(gp_Pnt(1, 2, 3), 10.0).Shape()
    s = sampling.sample_brep_area_uniform(sph, 400, evaluation_deflection_mm=0.5, seed=1)
    r = np.linalg.norm(s.points - [1, 2, 3], axis=1)
    assert np.abs(r - 10.0).max() < 1e-9
    assert s.measurement_resolution_mm == 0.5
    assert np.all(np.einsum("ij,ij->i", s.normals, s.points - [1, 2, 3]) > 0)  # outward
    b = box()
    sb = sampling.sample_brep_area_uniform(b, 6000, evaluation_deflection_mm=0.1, seed=2)
    areas = np.array([ou.area_mm2(ou.face_map(b).FindKey(i)) for i in range(1, 7)])
    frac = np.bincount(sb.face_ids, minlength=7)[1:] / len(sb)
    assert np.abs(frac - areas / areas.sum()).max() < 0.03


def test_uv_grid_samples_are_inside_faces():
    s = sampling.sample_brep_uv_grid(box(), 5, 4)
    assert len(s) == 6 * 20
    d, _ = distance.distance_to_brep(s.points[:20], box())
    assert d.max() < 1e-9


def test_concentric_spheres_distance():
    a = BRepPrimAPI_MakeSphere(10.0).Shape()
    b = BRepPrimAPI_MakeSphere(10.5).Shape()
    res = distance.compare_surfaces(a, b, n=150, evaluation_deflection_mm=0.3)
    assert res.hausdorff_mm == pytest.approx(0.5, abs=1e-8)
    assert res.chamfer_mm == pytest.approx(0.5, abs=1e-8)
    assert res.rms_mm == pytest.approx(0.5, abs=1e-8)
    assert res.a_to_b.n == res.b_to_a.n == 150
    assert res.measurement_resolution_mm == pytest.approx(0.3 * np.sqrt(2))
    assert res.verdicts["hausdorff"]["standard"] in ("pass", "fail", "not_resolvable")


def test_concentric_cylinders_lateral_distance():
    a = BRepPrimAPI_MakeCylinder(5.0, 40.0).Shape()
    b = BRepPrimAPI_MakeCylinder(6.0, 40.0).Shape()
    s = sampling.sample_brep_area_uniform(a, 600, evaluation_deflection_mm=0.2, seed=3)
    mid = np.abs(s.points[:, 2] - 20.0) < 10.0
    lateral = mid & (np.hypot(s.points[:, 0], s.points[:, 1]) > 4.99)
    assert lateral.sum() > 100
    d, _ = distance.distance_to_brep(s.points[lateral][:60], b)
    assert np.abs(d - 1.0).max() < 1e-9
    dm, _ = distance.distance_to_mesh(s.points[lateral], ou.tessellate(b, 0.001, 0.05))
    assert np.abs(dm - 1.0).max() < 2e-3  # mesh chord error bound


def test_hausdorff_of_translated_box_equals_translation():
    a = box()
    b = moved(a, (2.0, 0.0, 0.0))
    res = distance.compare_surfaces(a, b, n=400, evaluation_deflection_mm=0.5)
    assert res.hausdorff_mm == pytest.approx(2.0, abs=1e-9)
    # mesh-based path agrees (box tessellation is exact)
    res_m = distance.compare_surfaces(ou.tessellate(a, 1.0), ou.tessellate(b, 1.0), n=2000, seed=5)
    assert res_m.hausdorff_mm == pytest.approx(2.0, abs=1e-9)


def test_signed_distance_to_brep_and_mesh_agree():
    c = BRepPrimAPI_MakeCylinder(10.0, 60.0).Shape()
    pts = np.array([[10.1, 0.0, 30.0], [9.9, 0.0, 30.0], [0.0, 10.5, 20.0]])
    ds, _ = distance.distance_to_brep(pts, c, signed=True)
    assert ds == pytest.approx([0.1, -0.1, 0.5], abs=1e-9)
    dm, _ = distance.distance_to_mesh(pts, ou.tessellate(c, 0.0005, 0.05), signed=True)
    assert dm == pytest.approx([0.1, -0.1, 0.5], abs=1e-3)


def test_stats_conventions():
    st = distance.one_sided_stats(np.array([0.0, 1.0, 2.0, 3.0]))
    assert st.max == 3.0
    assert st.mean == 1.5
    assert st.rms == pytest.approx(np.sqrt(3.5))
    bi = distance.bidirectional_stats(np.array([1.0, 1.0]), np.array([3.0, 5.0]))
    assert bi.hausdorff_mm == 5.0
    assert bi.chamfer_mm == pytest.approx(0.5 * (1.0 + 4.0))


# ------------------------------------------------------------------ brep


def test_volume_error_of_scaled_box():
    gt = box()
    cmp = brep.compare_properties(scaled(gt, 1.02), gt)
    assert cmp.volume_rel_error == pytest.approx(1.02**3 - 1.0, rel=1e-9)
    assert cmp.area_rel_error == pytest.approx(1.02**2 - 1.0, rel=1e-9)
    assert cmp.centroid_error_mm == pytest.approx(0.02 * np.linalg.norm([5, 10, 15]), rel=1e-9)
    assert not cmp.criteria["volume_below_1pct"]
    assert not cmp.criteria["all"]
    near = brep.compare_properties(scaled(gt, 1.001), gt)
    assert near.criteria["all"]


def test_topology_euler_genus_and_validity():
    t = brep.topology_counts(box())
    assert (t.solids, t.shells, t.faces, t.edges, t.vertices) == (1, 1, 6, 12, 8)
    assert t.shell_details[0].euler_characteristic == 2
    assert t.shell_details[0].genus == 0
    sph = brep.topology_counts(BRepPrimAPI_MakeSphere(5.0).Shape())
    assert sph.shell_details[0].euler_characteristic == 2
    assert sph.degenerated_edges == 2
    tor = brep.topology_counts(BRepPrimAPI_MakeTorus(10.0, 2.0).Shape())
    assert tor.shell_details[0].euler_characteristic == 0
    assert tor.shell_details[0].genus == 1
    v = brep.validity(box())
    assert v.brep_check_valid
    assert v.watertight
    assert v.free_edges == 0
    assert v.volume_mm3 == pytest.approx(6000.0)


def test_open_shell_is_not_watertight():
    b = box()
    faces = ou.face_map(b)
    shell = TopoDS_Shell()
    builder = BRep_Builder()
    builder.MakeShell(shell)
    for i in range(1, 6):
        builder.Add(shell, faces.FindKey(i))
    v = brep.validity(shell)
    assert v.free_edges == 4
    assert not v.watertight
    assert brep.topology_counts(shell).shell_details[0].closed is False


# ------------------------------------------------------------------ continuity


def test_filleted_box_continuity():
    shape = filleted_box(2.0)
    rep = continuity.edge_continuity(shape)
    g1 = [e for e in rep.edges if e.classification == "G1"]
    c0 = [e for e in rep.edges if e.classification == "C0"]
    assert len(g1) == 8
    assert len(c0) == 16
    assert max(e.g1_angle_max_deg for e in g1) < 1e-5
    assert max(e.g0_gap_max_mm for e in rep.edges) < 1e-6
    for e in c0:
        assert e.g1_angle_max_deg == pytest.approx(90.0, abs=1e-6)
    # plane-fillet junction: curvature jumps by 1/r
    assert max(e.g2_jump_max for e in g1) == pytest.approx(0.5, rel=1e-6)
    assert rep.summary()["counts"] == {"C0": 16, "G1": 8, "G2": 0}
    json.dumps(rep.to_dict())


def test_mesh_normal_jump_agrees_with_brep_classification():
    shape = filleted_box(2.0)
    rep = continuity.edge_continuity(shape)
    mesh = ou.tessellate(shape, 0.01, 0.1)
    jumps = continuity.mesh_normal_jump(mesh)
    for e in rep.edges:
        key = f"{min(e.faces)}-{max(e.faces)}"
        if e.classification == "C0":
            assert jumps[key]["max_deg"] == pytest.approx(90.0, abs=1e-6)
        else:
            assert jumps[key]["max_deg"] < 6.0  # faceting only (angular deflection 0.1 rad)


# ------------------------------------------------------------------ segmentation


@pytest.fixture
def box_mesh():
    return ou.tessellate(box(), 1.0)


def test_perfect_segmentation(box_mesh):
    m = box_mesh
    rep = segmentation.segmentation_metrics(
        m.face_ids,
        m.face_ids,
        mesh=(m.vertices, m.triangles),
        gt_types={i: "plane" for i in range(1, 7)},
        pred_types={i: "plane" for i in range(1, 7)},
    )
    assert rep.accuracy == 1.0
    assert rep.mean_iou == 1.0
    assert rep.over_segmented_faces == rep.under_segmenting_segments == 0
    assert rep.boundary["precision"] == rep.boundary["recall"] == 1.0
    assert rep.type_accuracy == 1.0
    assert rep.confusion["plane"]["plane"] == 6
    # label names are arbitrary
    perm = (m.face_ids * 7) % 11 + 100
    assert segmentation.segmentation_metrics(m.face_ids, perm).accuracy == 1.0


def test_merged_and_split_faces(box_mesh):
    m = box_mesh
    areas = segmentation.triangle_areas(m.vertices, m.triangles)
    total = areas.sum()
    fa, fb = map(int, next(iter(continuity.mesh_normal_jump(m))).split("-"))  # adjacent faces
    a1 = areas[m.face_ids == fa].sum()
    a2 = areas[m.face_ids == fb].sum()
    pred = m.face_ids.copy()
    pred[pred == fa] = fb  # merge two adjacent faces
    rep = segmentation.segmentation_metrics(m.face_ids, pred, mesh=(m.vertices, m.triangles))
    assert rep.accuracy == pytest.approx(1.0 - min(a1, a2) / total)
    assert rep.under_segmenting_segments == 1
    assert rep.merged_faces == 1
    assert rep.boundary["recall"] < 1.0
    assert rep.boundary["precision"] == 1.0
    # split face 3 into two segments (one of its two triangles)
    pred2 = m.face_ids.copy()
    first = np.nonzero(pred2 == 3)[0][0]
    pred2[first] = 99
    a3 = areas[m.face_ids == 3].sum()
    rep2 = segmentation.segmentation_metrics(m.face_ids, pred2, areas=areas)
    assert rep2.over_segmented_faces == 1
    assert rep2.extra_segments == 1
    assert rep2.accuracy == pytest.approx(1.0 - areas[first] / total)
    assert rep2.iou_per_face[3] == pytest.approx((a3 - areas[first]) / a3)


def test_type_confusion(box_mesh):
    m = box_mesh
    gt_t = {i: "plane" for i in range(1, 7)}
    pr_t = {**gt_t, 4: "cylinder"}
    rep = segmentation.segmentation_metrics(m.face_ids, m.face_ids, gt_types=gt_t, pred_types=pr_t)
    assert rep.type_accuracy == pytest.approx(5 / 6)
    assert rep.confusion["plane"]["cylinder"] == 1


# ------------------------------------------------------------------ displacement


def _cylinder_points(r0=10.0, n=200, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(10, 50, n)
    n0 = np.stack([np.cos(th), np.sin(th), np.zeros(n)], axis=1)
    x = r0 * n0 + np.stack([np.zeros(n), np.zeros(n), z], axis=1)
    return x, n0


def test_uniform_expansion_preservation_matches_section_9_5():
    x, n0 = _cylinder_points()
    u = 0.1 * n0
    free = BRepPrimAPI_MakeCylinder(10.1, 60.0).Shape()  # free fit: radius is a parameter
    nominal = BRepPrimAPI_MakeCylinder(10.0, 60.0).Shape()
    r_free = displacement.displacement_preservation(x, n0, u, predicted_surface=free)
    assert r_free.preservation_ratio == pytest.approx(1.0, abs=1e-9)
    assert r_free.reconstruction_error["max"] < 1e-9
    assert r_free.max_abs_u_n == pytest.approx(0.1)
    assert r_free.max_abs_u_t < 1e-12
    r_nom = displacement.displacement_preservation(x, n0, u, predicted_surface=nominal)
    assert r_nom.preservation_ratio == pytest.approx(0.0, abs=1e-9)
    assert r_nom.lost_normal_deformation_max == pytest.approx(0.1)
    assert r_nom.reconstruction_error["max"] == pytest.approx(0.1)


def test_axial_motion_has_no_normal_part_and_correspondence_error():
    x, n0 = _cylinder_points()
    u = np.zeros_like(x)
    u[:, 2] = 0.1
    cyl = BRepPrimAPI_MakeCylinder(10.0, 60.0).Shape()
    rep = displacement.displacement_preservation(x, n0, u, predicted_surface=cyl)
    assert rep.preservation_ratio is None
    assert rep.max_abs_u_t == pytest.approx(0.1)
    # surface cannot see the tangential motion; positions can
    pos = x.copy()  # predicts no motion at all
    rep2 = displacement.displacement_preservation(x, n0, u, predicted_positions=pos)
    assert rep2.correspondence_error["max"] == pytest.approx(0.1)
    assert rep2.correspondence_tangential_max == pytest.approx(0.1)
    assert rep2.correspondence_normal_max < 1e-12
    rep3 = displacement.displacement_preservation(x, n0, u, predicted_positions=x + u)
    assert rep3.correspondence_error["max"] < 1e-15


# ------------------------------------------------------------------ features


def test_feature_matching_toy_sets():
    F = features.Feature
    truth = [
        F("hole", {"radius": 5.0, "axis": [0, 0, 1]}),
        F("hole", {"radius": 3.0, "axis": [0, 0, 1]}),
        F("fillet", {"radius": 2.0}),
        F("slot", {"width": 4.0}),
    ]
    pred = [
        F("hole", {"radius": 3.001, "axis": [0, 0, 1]}),  # matches the r=3 hole
        F("hole", {"radius": 5.2, "axis": [0, 0, 1]}),  # outside tolerance
        F("fillet", {"radius": 2.0}),
        F("pocket", {"depth": 1.0}),  # spurious
    ]
    tol = {"radius": (0.01, 0.0), "axis": (1e-6, 0.0)}
    rep = features.match_features(pred, truth, tolerances=tol)
    assert (rep.tp, rep.fp, rep.fn) == (2, 2, 2)
    assert rep.precision == 0.5
    assert rep.recall == 0.5
    assert rep.f1 == pytest.approx(0.5)
    assert rep.param_mismatches == 1
    assert rep.per_kind["hole"]["tp"] == 1
    assert rep.per_kind["pocket"]["fp"] == 1
    assert rep.per_kind["slot"]["fn"] == 1
    err = [e for e in rep.parameter_errors if e["kind"] == "hole"][0]["errors"]
    assert err["radius"] == pytest.approx(0.001, abs=1e-12)
    # relative tolerance accepts the 5.2 hole
    loose = features.match_features(pred, truth, tolerances={"radius": (0.0, 0.05)})
    assert loose.per_kind["hole"]["tp"] == 2


# ------------------------------------------------------------------ perf and report


def test_perf_measure():
    def work():
        return np.ones(5_000_000)  # 40 MB

    res, rec = perf.measure(work)
    assert res.size == 5_000_000
    assert rec.runtime_s > 0
    assert rec.tracemalloc_peak_bytes >= 39_000_000
    assert rec.peak_working_set_bytes > 0
    assert rec.process_peak_working_set_bytes > 0


def test_record_schema_json_and_markdown(tmp_path):
    _, pr = perf.measure(lambda: sum(range(1000)))
    rec = report.BenchmarkRecord(
        case_id="box_001",
        mode="mode1",
        intent="design_intent",
        dataset="synthetic",
        split="dev",
        tolerance_target={"name": "engineering", "absolute_mm": 0.01, "relative": None},
        metrics={"hausdorff_mm": 0.0031, "n": 5000, "nested": {"a": 1}},
        verdicts={"overall": "pass"},
        runtime_s=pr.runtime_s,
        memory=pr.to_dict(),
        provenance={"seed": 1, "input_sha256": "0" * 64},
    )
    d = rec.to_dict()
    assert report.validate_record(d) == []
    bad = dict(d, mode="mode9")
    del bad["case_id"]
    errs = report.validate_record(bad)
    assert any("mode" in e for e in errs)
    assert any("case_id" in e for e in errs)
    path = report.write_records_json(tmp_path / "r.json", [rec])
    assert json.loads(path.read_text())["records"][0]["case_id"] == "box_001"
    md = report.render_markdown([rec])
    assert "box_001" in md
    assert "hausdorff_mm" in md
    assert "nested" not in md
    schema = json.loads(report.SCHEMA_PATH.read_text())
    assert set(schema["required"]) <= set(d)
