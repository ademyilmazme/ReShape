"""Mode 1 As-Is with freeform faces: B-spline fits of regions without an analytic surface."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from rsbench.deform import UniformExpansion, make_mode2_input

from reshape.api import Status, reconstruct_mesh
from reshape.recon.freeform import cut_open, fit_freeform


def _grid(nx: int, ny: int):
    """Triangles of an ``nx`` x ``ny`` vertex grid (row-major), consistently oriented."""
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])


def _height(x, y):
    return 2.0 * np.sin(x / 7.0) * np.cos(y / 9.0) + 0.02 * x


def test_a_height_field_is_fitted_within_tolerance_between_the_vertices():
    x, y = np.meshgrid(np.linspace(0, 40, 41), np.linspace(0, 30, 31))
    P = np.stack([x.ravel(), y.ravel(), _height(x, y).ravel()], 1)
    res = fit_freeform(P, _grid(41, 31), 0.01)
    assert res is not None
    assert res.surface.method == "pca"
    assert res.split_u is None
    assert res.max_resid <= 0.005
    rng = np.random.default_rng(1)
    q = rng.uniform([2, 2], [38, 28], size=(500, 2))  # off the vertices, inside the region
    Q = np.stack([q[:, 0], q[:, 1], _height(q[:, 0], q[:, 1])], 1)
    assert np.abs(res.surface.distance(Q)).max() < 0.01


def test_a_translated_region_gives_the_same_poles_translated():
    """The poles are solved about the data's centroid: a region far from the origin (with a
    hole, poles without data, and the small penalty of a description-length fit) gives the
    same surface translated (1e-8 mm before the data were centred)."""
    x, y = np.meshgrid(np.linspace(0, 40, 41), np.linspace(0, 30, 31))
    P = np.stack([x.ravel(), y.ravel(), _height(x, y).ravel()], 1)
    tri = _grid(41, 31)
    keep = np.linalg.norm(P[:, :2] - [20.0, 15.0], axis=1) > 6.0
    vi, inv = np.unique(tri[keep[tri].all(axis=1)], return_inverse=True)
    t = np.array([1.0e3, -2.0e3, 5.0e2])
    r0 = fit_freeform(P[vi], inv.reshape(-1, 3), 0.01, mdl_sigma0=1e-4)
    r1 = fit_freeform(P[vi] + t, inv.reshape(-1, 3), 0.01, mdl_sigma0=1e-4)
    assert r0.surface.poles.shape == r1.surface.poles.shape
    assert np.abs(r1.surface.poles - t - r0.surface.poles).max() < 1e-9


def _tube(n_theta: int = 72, n_z: int = 21):
    """Elliptic tube (semi-axes 10 and 3, length 20), vertices shared around: closed in theta;
    the mesh edges at theta = 0 are returned as the crease."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z = np.linspace(0, 20, n_z)
    tt, zz = np.meshgrid(th, z)
    P = np.stack([10 * np.cos(tt).ravel(), 3 * np.sin(tt).ravel(), zz.ravel()], 1)
    idx = np.arange(n_z * n_theta).reshape(n_z, n_theta)
    nxt = np.roll(idx, -1, axis=1)
    a, b, c, d = idx[:-1].ravel(), nxt[:-1].ravel(), idx[1:].ravel(), nxt[1:].ravel()
    tri = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    crease = np.stack([idx[:-1, 0], idx[1:, 0]], 1)
    return P, tri, crease


def test_a_wrapped_region_is_cut_open_at_its_crease_and_split_in_two():
    P, tri, crease = _tube()
    new_tri, orig = cut_open(tri, crease)
    assert len(orig) == len(P) + 21  # the crease vertices are duplicated
    res = fit_freeform(P, tri, 0.01, crease=crease)
    assert res is not None
    assert res.surface.method == "lscm"
    assert res.split_u is not None
    assert 0.2 < res.split_u < 0.8
    assert res.max_resid <= 0.01
    side = res.tri_uv[:, 0] >= res.split_u
    assert 0.3 < side.mean() < 0.7  # two halves, one on each side of the split line


def _bspline_box(tmp_path):
    from rsbench.synth.families import box, height_surface, spline_cap_tool
    from rsbench.synth.model import Model

    surf, _sp, _vol = height_surface(50.0, 40.0, 15.0, 3.0, np.random.default_rng(7))
    m = Model(box(50.0, 40.0, 19.0))
    m.add_feature("top", "freeform_face", {})
    m.cut(spline_cap_tool(surf, 9.0), "top")
    path = tmp_path / "part.stl"
    make_mode2_input(BRepBuilderAPI_Copy(m.shape, True, False).Shape(),
                     UniformExpansion(0.0, 10.0), path, deflection_mm=0.01,
                     angular_rad=0.1)  # fmt: skip
    return path


@pytest.mark.slow
def test_a_box_with_a_bspline_top_becomes_an_analytic_freeform_solid(tmp_path):
    r = reconstruct_mesh(_bspline_box(tmp_path), tolerance="standard", output_dir=tmp_path / "o")
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    rec = r.report.sections["reconstruction"]
    assert rec["level"] == "analytic_freeform"
    assert rec["region_types"] == {"bspline": 1, "plane": 5}
    assert rec["freeform_faces"] == 1
    assert rec["freeform_surfaces"][0]["type"] == "bspline"
    assert not r.issues_with("BREP.FACETED_FALLBACK")
    assert all(r.report.verdicts[c] == "pass" for c in ("S1", "S2", "S3", "S4"))
    assert r.report.verdicts["step_roundtrip"] == "pass"
    assert r.report.sections["deviation"]["combined_max_error"]["upper_mm"] < 0.05
