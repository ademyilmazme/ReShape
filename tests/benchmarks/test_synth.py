"""Fast tests of the synthetic CAD generator (exact ground truth)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCC.Core.gp import gp_Pnt
from rsbench import occ_utils as ou
from rsbench.manifest import split_of
from rsbench.synth import FAMILIES, FAR_OFFSET_MM, generate_part, naca, part_id_of, write_part

INDICES = (0, 1, 2)
SURFACE_TYPES = {"plane", "cylinder", "cone", "sphere", "torus", "bspline", "revolution"}


@pytest.fixture(scope="module")
def parts():
    return {(fam, i): generate_part(fam, i) for fam in FAMILIES for i in INDICES}


def test_every_family_builds_a_valid_solid(parts):
    assert len(FAMILIES) >= 10
    for (fam, i), p in parts.items():
        assert ou.is_valid(p.shape), (fam, i)
        assert p.gt.volume_mm3 > 0, (fam, i)
        assert p.gt.area_mm2 > 0
        assert all(lo < hi for lo, hi in zip(p.gt.bbox_min, p.gt.bbox_max, strict=True))


def test_closed_form_volumes(parts):
    checked = 0
    for (fam, i), p in parts.items():
        if p.expected_volume is None:
            continue
        rel = abs(p.gt.volume_mm3 - p.expected_volume) / p.expected_volume
        assert rel < 1e-9, (fam, i, rel)
        checked += 1
    assert checked >= 25


def test_face_labels_cover_all_faces(parts):
    for (fam, i), p in parts.items():
        n_faces = ou.face_map(p.shape).Size()
        assert [f.index for f in p.gt.faces] == list(range(1, n_faces + 1)), (fam, i)
        assert len(p.gt.edges) == ou.edge_map(p.shape).Size()
        for f in p.gt.faces:
            assert f.surface_type in SURFACE_TYPES, (fam, i, f.surface_type)
            assert f.role in {"primary", "fillet", "chamfer"}
            assert f.feature_id is not None
            assert f.area_mm2 > 0
        assert sum(f.area_mm2 for f in p.gt.faces) == pytest.approx(p.gt.area_mm2, rel=1e-6)
        feature_ids = {ft.feature_id for ft in p.gt.features}
        assert {f.feature_id for f in p.gt.faces} <= feature_ids


def test_analytic_parameters_are_exact(parts):
    cone = parts[("prim_cyl_cone", 2)]
    face = cone.gt.faces[[f.surface_type for f in cone.gt.faces].index("cone")]
    assert face.params["half_angle_deg"] == pytest.approx(
        cone.gt.params["half_angle_deg"], abs=1e-9
    )
    assert 1.0 <= face.params["half_angle_deg"] <= 5.0
    cyl = next(f for f in parts[("prim_cyl_cone", 0)].gt.faces if f.surface_type == "cylinder")
    assert cyl.params["radius"] == pytest.approx(parts[("prim_cyl_cone", 0)].gt.params["r"])
    sph = parts[("prim_sph_torus", 0)].gt
    assert sph.faces[0].surface_type == "sphere"
    assert sph.faces[0].params["radius"] == pytest.approx(sph.params["r"])
    tor = parts[("prim_sph_torus", 1)].gt
    assert tor.faces[0].surface_type == "torus"
    assert tor.faces[0].params["major_radius"] == pytest.approx(tor.params["major"])
    assert tor.faces[0].params["minor_radius"] == pytest.approx(tor.params["minor"])
    lemon = parts[("prim_sph_torus", 2)].gt
    assert lemon.faces[0].surface_type == "torus"
    assert lemon.faces[0].params["minor_radius"] > lemon.faces[0].params["major_radius"]
    bs = parts[("bspline_solid", 0)].gt
    top = [f for f in bs.faces if f.surface_type == "bspline"]
    assert len(top) == 1
    assert top[0].params["u_degree"] == 3
    assert top[0].params["n_poles_u"] == 6


def test_fillet_labels_and_edge_continuity(parts):
    p = parts[("block_fillets", 0)]  # four vertical fillets on a block
    gt = p.gt
    fillets = {f.index for f in gt.faces if f.role == "fillet"}
    assert len(fillets) == 4
    assert all(gt.faces[i - 1].surface_type == "cylinder" for i in fillets)
    assert {f.surface_type for f in gt.faces if f.role == "primary"} == {"plane"}
    tangent = [e for e in gt.edges if e.continuity == "G1"]
    sharp = [e for e in gt.edges if e.continuity == "C0"]
    assert len(tangent) == 8
    assert len(sharp) == 16
    for e in tangent:
        assert len(set(e.faces) & fillets) == 1
        assert e.dihedral_deg == pytest.approx(0.0, abs=1e-4)
    for e in sharp:
        assert e.dihedral_deg == pytest.approx(90.0, abs=1e-6)
    # the kernel's encoded continuity agrees with the measurement for this part
    assert all(d.get("consistent", True) for d in p.edge_details)
    feat = next(ft for ft in gt.features if ft.kind == "fillet")
    assert set(feat.faces) == fillets


def test_vertex_blends_and_chamfers(parts):
    corner = generate_part("block_fillets", 2)  # all 12 edges: spherical vertex blends
    types = [(f.surface_type, f.role) for f in corner.gt.faces]
    assert types.count(("sphere", "fillet")) == 8
    assert types.count(("cylinder", "fillet")) == 12
    assert all(e.continuity in ("G1", "degenerate") for e in corner.gt.edges if len(e.faces) == 2)
    cham = generate_part("block_fillets", 3)
    chamfer_faces = [f for f in cham.gt.faces if f.role == "chamfer"]
    assert len(chamfer_faces) == 4
    assert all(f.surface_type == "plane" for f in chamfer_faces)
    angles = {round(e.dihedral_deg, 6) for e in cham.gt.edges if e.dihedral_deg is not None}
    assert angles == {45.0, 60.0, 90.0}  # 60: chamfer-chamfer corner mitre


def test_feature_faces_from_history(parts):
    gt = parts[("block_features", 1)].gt  # counterbore + countersink
    {ft.feature_id: ft for ft in gt.features}
    cb = [ft for ft in gt.features if ft.params.get("subtype") == "counterbore"][0]
    cs = [ft for ft in gt.features if ft.params.get("subtype") == "countersink"][0]
    assert sorted(gt.faces[i - 1].surface_type for i in cb.faces) == [
        "cylinder",
        "cylinder",
        "plane",
    ]
    assert sorted(gt.faces[i - 1].surface_type for i in cs.faces) == ["cone", "cylinder"]
    assert set(cb.faces).isdisjoint(cs.faces)
    pattern = by_id_pattern(parts[("flange", 0)].gt)
    assert len(pattern.faces) == pattern.params["count"]


def by_id_pattern(gt):
    return next(ft for ft in gt.features if ft.kind == "pattern")


def test_naca_section_matches_formula():
    # NACA 0012: maximum half thickness 0.06 near x = 0.3
    assert naca.thickness(np.array([0.3]), 0.12)[0] == pytest.approx(0.0600, abs=2e-4)
    assert naca.thickness(np.array([1.0]), 0.12)[0] == pytest.approx(0.0, abs=1e-9)
    m, p, t = 0.02, 0.4, 0.12
    upper, lower = naca.section_points(m, p, t, n=41)
    x = np.linspace(0.0, 1.0, 101)
    yc, dyc = naca.camber(x, m, p)
    yt = naca.thickness(x, t)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    curve = naca.interpolate_curve(np.column_stack([upper, np.zeros(len(upper))]))
    dists = []
    for a, b in zip(xu[1:-1], yu[1:-1], strict=True):
        proj = GeomAPI_ProjectPointOnCurve(gp_Pnt(a, b, 0.0), curve)
        dists.append(proj.LowerDistance())
    assert max(dists) < 2e-4  # chord = 1

    blade = generate_part("aerofoil", 0)
    assert blade.gt.params["naca"] == "2412"
    assert [f.surface_type for f in blade.gt.faces].count("bspline") == 2


def test_determinism():
    a, b = generate_part("shaft", 1), generate_part("shaft", 1)
    assert a.gt.params == b.gt.params
    assert a.gt.volume_mm3 == b.gt.volume_mm3
    assert [f.surface_type for f in a.gt.faces] == [f.surface_type for f in b.gt.faces]
    assert part_id_of("shaft", 1) == a.gt.part_id
    assert generate_part("shaft", 2).gt.params != a.gt.params
    assert generate_part("shaft", 1, base_seed=7).gt.params != a.gt.params


def test_write_part_outputs(tmp_path):
    p = generate_part("block_fillets", 0)
    rec = write_part(p, tmp_path, {"medium": (0.1, 0.5, False), "rel": (0.01, 0.3, True)})
    out = tmp_path / p.gt.part_id
    for name in ("part.step", "gt.json", "mesh_medium.stl", "mesh_medium.npz", "mesh_far.npz"):
        assert (out / name).exists(), name
    assert rec["step_roundtrip_ok"]
    assert rec["split"] == split_of(p.gt.part_id)
    doc = json.loads((out / "gt.json").read_text())
    assert doc["split"] == rec["split"]
    assert doc["valid"]
    assert len(doc["faces"]) == 10
    assert doc["seed"] == p.gt.seed
    assert "edge_details" in doc
    near = np.load(out / "mesh_medium.npz")
    far = np.load(out / "mesh_far.npz")
    assert near["vertices"].dtype == np.float64
    assert far["face_ids"].max() == len(p.gt.faces)
    assert set(near["face_ids"]) == set(range(1, 11))
    assert np.allclose(far["vertices"] - near["vertices"], FAR_OFFSET_MM)
    # STL stores float32: quantisation error is large for the shifted copy only
    dtype = [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]

    def stl_error(name: str, npz) -> float:
        raw = np.frombuffer((out / f"mesh_{name}.stl").read_bytes()[84:], dtype=dtype)
        return float(np.abs(raw["v"] - npz["vertices"][npz["triangles"]]).max())

    assert stl_error("medium", near) < 1e-4
    assert stl_error("far", far) > 1e-4
    # the exported STEP reads back with the same face order
    assert ou.face_map(ou.read_step(out / "part.step")).Size() == 10


def test_mesh_labels_match_faces(parts):
    p = parts[("flange", 0)]
    mesh = ou.tessellate(p.shape, 0.1, 0.5)
    assert set(np.unique(mesh.face_ids)) == set(range(1, len(p.gt.faces) + 1))


def test_step_checksum_is_reproducible(tmp_path):
    p = generate_part("prim_box", 0)
    one = write_part(p, tmp_path / "a", {}, far=False)
    two = write_part(generate_part("prim_box", 0), tmp_path / "b", {}, far=False)
    assert one["step_sha256"] == two["step_sha256"]
