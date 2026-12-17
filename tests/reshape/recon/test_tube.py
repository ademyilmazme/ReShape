"""Closed freeform regions (1.3): a tube is mapped one-to-one onto the unit square, fitted as
one surface closed round it, and built as one face with a seam."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rsbench import occ_utils as ou

from reshape.mesh.stl import read_stl
from reshape.recon.bsurface import PERIODIC, FreeformSurface
from reshape.recon.freeform import _signed_areas
from reshape.recon.reconstruct import reconstruct
from reshape.recon.tube import (
    _periodic_knots,
    cut_path,
    parametrise_tube,
    tube_topology,
)


def _write_stl(path, V, T):
    t = V[T].astype(np.float32)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), t
    path.write_bytes(b"\0" * 80 + np.uint32(len(T)).tobytes() + rec.tobytes())
    return path


def _stl(shape, tmp_path, linear_mm, angular_rad=0.3):
    m = ou.tessellate(shape, linear_mm, angular_rad)
    return read_stl(_write_stl(tmp_path / "part.stl", np.asarray(m.vertices, float), m.triangles))


def _twisted_tube(n_sec: int = 4, twist_deg: float = 40.0, height: float = 30.0):
    """A solid lofted through ellipses turning about z (one lateral face, closed round, no
    analytic type) closed by two planar ends."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt

    thru = BRepOffsetAPI_ThruSections(True, False, 1e-6)
    for k, s in enumerate(np.linspace(0.0, 1.0, n_sec)):
        a = np.radians(twist_deg * s)
        ax = gp_Ax2(gp_Pnt(0, 0, height * s), gp_Dir(0, 0, 1),
                    gp_Dir(float(np.cos(a)), float(np.sin(a)), 0.0))  # fmt: skip
        e = BRepBuilderAPI_MakeEdge(gp_Elips(ax, 12.0 - 2.0 * k / n_sec, 5.0)).Edge()
        thru.AddWire(BRepBuilderAPI_MakeWire(e).Wire())
    thru.Build()
    return thru.Shape()


def test_a_tube_maps_one_to_one_onto_the_unit_square(tmp_path):
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder

    stl = _stl(BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape(), tmp_path, 0.05)
    T, V = stl.triangles, stl.vertices
    t = V[T]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    side = T[np.abs(n[:, 2]) < 0.5 * np.linalg.norm(n, axis=1)]
    vi, inv = np.unique(side, return_inverse=True)
    lt, P = inv.reshape(-1, 3), V[vi]
    topo = tube_topology(P, lt)
    assert topo is not None
    assert not topo[2]  # two ends, no hole
    assert {round(float(P[topo[0], 2].mean())), round(float(P[topo[1], 2].mean()))} == {0, 30}
    path = cut_path(P, lt, *topo)
    assert path is not None
    par = parametrise_tube(P, lt, *topo, path)
    assert par is not None
    assert par.uv.min() >= 0.0
    assert par.uv.max() <= 1.0
    assert _signed_areas(par.uv, par.tri).min() > 0.0  # one-to-one
    copies = np.isin(par.orig, path)
    assert set(np.round(par.uv[copies, 0], 9)) == {0.0, 1.0}  # the cut: u = 0 and u = 1
    assert par.perimeter == pytest.approx(2.0 * np.pi * 10.0, rel=1e-2)
    assert par.span == pytest.approx(30.0, rel=1e-2)
    disk = T[n[:, 2] > 0.5 * np.linalg.norm(n, axis=1)]
    _, dinv = np.unique(disk, return_inverse=True)
    assert tube_topology(V[np.unique(disk)], dinv.reshape(-1, 3)) is None  # a disk


def test_a_periodic_surface_is_the_same_closed_surface_in_opencascade():
    from reshape.kernel.build import bspline_surface

    rng = np.random.default_rng(1)
    n, p = 9, 3
    ku = _periodic_knots(np.sort(rng.uniform(0.05, 0.95, n - 1)))
    kv = np.r_[np.zeros(4), [0.3, 0.6], np.ones(4)]
    base = rng.normal(size=(n, len(kv) - 4, 3))
    fs = FreeformSurface(base[np.r_[0:n, 0:p]], ku, kv, np.zeros((1, 3)), np.zeros((1, 2)),
                         "tube", closure=PERIODIC)  # fmt: skip
    occ = bspline_surface(fs)  # held clamped and closed in u, as a STEP file holds it
    assert occ.IsUClosed()
    assert not occ.IsVClosed()
    u, v = rng.uniform(0.0, 1.0, 40), rng.uniform(0.0, 1.0, 40)
    got = np.array([occ.Value(float(a), float(b)).Coord() for a, b in zip(u, v, strict=True)])
    assert np.abs(got - fs.evaluate(u, v)).max() < 1e-9
    # all round: u and u + 1 are one point
    assert np.abs(fs.evaluate(u, v) - fs.evaluate(u + 1.0 - 1e-15, v)).max() < 1e-9


@pytest.mark.slow
def test_a_twisted_tube_is_one_closed_face_between_its_ends(tmp_path):
    stl = _stl(_twisted_tube(), tmp_path, 0.02, 0.3)
    solid, info, _model = reconstruct(stl.vertices, stl.triangles, fit_tol_mm=0.025,
                                      sew_tol_mm=0.0025,
                                      facet_cap_mm=2.0 * stl.sagitta_mm + 1e-4)  # fmt: skip
    assert info["level"] == "analytic_freeform", info.get("fallback_reason")
    assert solid.index.surface_type_counts() == {"bspline": 1, "plane": 2}
    (surf,) = info["freeform_surfaces"]
    assert surf["closure"] == PERIODIC
    assert info["analytic_build"]["mesh_distance_mm"] < 0.1


NASA_VANE = (Path(__file__).resolve().parents[3] / "data" / "external" / "nasa_eee" / "meshes"
             / "hpt_vane1_medium.stl")  # fmt: skip


@pytest.mark.slow
@pytest.mark.skipif(not NASA_VANE.is_file(), reason="NASA EEE data not fetched "
                    "(benchmarks/scripts/run_nasa_eee.py --fetch --run)")  # fmt: skip
def test_the_nasa_hpt_vane_airfoil_is_one_closed_bspline_face():
    # the HPT stage-1 airfoil (NTRS 20150003286): one u-closed B-spline face and its two end
    # sections, as in the original; 1.2 left it faceted (a tube with islands of false creases)
    stl = read_stl(NASA_VANE)
    solid, info, _model = reconstruct(stl.vertices, stl.triangles, fit_tol_mm=0.025,
                                      sew_tol_mm=0.005,
                                      facet_cap_mm=2.0 * stl.sagitta_mm + 1e-4)  # fmt: skip
    assert info["level"] == "analytic_freeform", info.get("fallback_reason")
    assert solid.index.surface_type_counts() == {"bspline": 1, "plane": 2}
    assert info["analytic_build"]["mesh_distance_mm"] < 0.05
