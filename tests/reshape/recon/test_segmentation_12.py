"""Mode 1 segmentation (1.2): a smooth surface is one face, the part's primitives are found
whole, and a fillet's tessellation does not tilt the plane it touches."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest
from rsbench import occ_utils as ou
from rsbench.synth.generate import generate_part

from reshape.mesh.stl import read_stl
from reshape.recon import fits as F
from reshape.recon.reconstruct import reconstruct
from reshape.recon.regions import find_regions


def _write_stl(path, V, T):
    t = V[T].astype(np.float32)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), t
    path.write_bytes(b"\0" * 80 + np.uint32(len(T)).tobytes() + rec.tobytes())
    return path


def _mesh(family, index, tmp_path, linear_mm, angular_rad=0.5):
    part = generate_part(family, index)
    m = ou.tessellate(part.shape, linear_mm, angular_rad)
    return read_stl(_write_stl(tmp_path / "part.stl", np.asarray(m.vertices, float), m.triangles))


def test_a_plane_is_fitted_by_area_not_by_the_vertices_of_a_fine_neighbour():
    # a coarse plane (4 vertices) and the first 0.3 mm of a finely tessellated fillet of radius
    # 4 rolling off it (within 0.025 mm of the plane: region growing takes it)
    rng = np.random.default_rng(0)
    plane = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]], float)
    s = rng.uniform(0.0, 0.3, 400)
    band = np.c_[20.0 + s, rng.uniform(0, 20, 400), -(s**2) / 8.0]
    P = np.vstack([plane, band])
    w = np.r_[np.full(4, 100.0), np.full(400, 0.015)]  # a third of the area of their facets
    assert abs(F.fit_plane(P).params["d"]) > 1e-3  # least squares: pulled by the band
    f = F.fit_plane(P, w)
    assert abs(f.params["n"][2]) == pytest.approx(1.0, abs=1e-8)
    assert abs(f.params["d"]) < 1e-4


@pytest.mark.slow
def test_an_aerofoil_is_one_bspline_face_per_side(tmp_path):
    # 1.1: 104 regions (56 cylinders, 31 planes, ...) for its 4 faces at this tessellation
    stl = _mesh("aerofoil", 0, tmp_path, 0.05)
    r = find_regions(stl.vertices, stl.triangles, fit_tol_mm=0.025,
                     facet_cap_mm=2.0 * stl.sagitta_mm + 1e-4)  # fmt: skip
    kinds = Counter(k for k, _g in r.fits.values())
    assert len(r.types) <= 10
    assert kinds["bspline"] == 2
    assert kinds["plane"] >= 2
    area = np.bincount(r.labels, weights=r.table.tri_area)
    big = sorted((a, r.fits[k][0]) for k, a in enumerate(area) if k in r.fits)[-4:]
    assert sum(a for a, _k in big) > 0.98 * area.sum()  # the four faces hold all but slivers


@pytest.mark.slow
def test_a_filleted_shaft_is_its_eighteen_primitive_faces(tmp_path):
    # 1.1: 189 regions (158 planes, 23 spheres) and a faceted solid of 25865 faces
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
    from rsbench.deform import UniformExpansion, make_mode2_input

    shape = generate_part("shaft", 1).shape
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     tmp_path / "p.stl", deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    stl = read_stl(tmp_path / "p.stl")
    solid, info, _model = reconstruct(stl.vertices, stl.triangles, fit_tol_mm=0.025,
                                      sew_tol_mm=0.005,
                                      facet_cap_mm=2.0 * stl.sagitta_mm + 1e-4)  # fmt: skip
    assert info["level"] == "analytic", info.get("fallback_reason")
    assert len(solid.index.faces) == 18
    assert solid.index.surface_type_counts() == {"plane": 7, "torus": 3, "cone": 2,
                                                 "cylinder": 6}  # fmt: skip
    assert math.isclose(sum(info["region_types"].values()), 18)


def test_an_analytic_solid_must_lie_on_the_mesh():
    # every region's vertices can be within tau of its surface while a trimmed B-spline face
    # reaches where no point held it (block_fillets_005: 1.7 mm); the solid is measured
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

    from reshape.kernel import ShapeHandle
    from reshape.recon.reconstruct import mesh_distance

    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape(), "box")
    m = ou.tessellate(box.shape, 0.01, 0.5)
    V, T = np.asarray(m.vertices, float), np.asarray(m.triangles)
    # from above: the faces' tessellation at the deflection, plus the deflection (planes: exact)
    assert mesh_distance(box, V, T, 1e-3) == pytest.approx(1e-3, abs=1e-6)
    assert mesh_distance(box, V + [0.0, 0.0, 1.0], T, 1e-3) == pytest.approx(1.001, abs=1e-6)


@pytest.mark.slow
def test_a_folded_analytic_solid_falls_back_to_facets(tmp_path):
    # block_fillets_005: the fillet loop as one B-spline gave a BRepCheck-valid solid that a far
    # point is not outside of (S3 failed, S4 found a crossing); the faceted solid is the result
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
    from rsbench.deform import UniformExpansion, make_mode2_input

    from reshape.kernel.checks import solid_report

    shape = generate_part("block_fillets", 5).shape
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     tmp_path / "p.stl", deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    stl = read_stl(tmp_path / "p.stl")
    solid, info, _model = reconstruct(stl.vertices, stl.triangles, fit_tol_mm=0.025,
                                      sew_tol_mm=0.005,
                                      facet_cap_mm=2.0 * stl.sagitta_mm + 1e-4)  # fmt: skip
    so = solid_report(solid)
    assert so.n_solids == 1
    assert so.far_point_outside
    if info["level"] != "faceted":
        assert info["analytic_build"]["mesh_distance_mm"] < 0.1
