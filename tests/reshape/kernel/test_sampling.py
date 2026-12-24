"""Points on a tessellation: no denser than asked for, whatever the shape of its triangles."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reshape.kernel import sampling


@pytest.mark.parametrize(("tri", "most"), [
    ([[0, 0, 0], [50, 0.02, 0], [50, -0.02, 0]], 110),  # a needle (a full grid: 1326 points)
    ([[50, -0.02, 0], [0, 0, 0], [50, 0.02, 0]], 110),  # its corners in another order
    ([[0, 0, 0], [20, 0, 0], [20, 4, 0]], 120),
    ([[0, 0, 0], [10, 0, 0], [5, 8, 0]], 70),
])  # fmt: skip
def test_a_needle_gets_points_along_it_only(monkeypatch, tri, most):
    tri = np.array(tri, float)
    mesh = SimpleNamespace(vertices=tri, triangles=np.array([[0, 1, 2]]), face_index=np.array([0]))
    monkeypatch.setattr(sampling, "tessellate", lambda *_a: mesh)
    P, faces = sampling.tessellation_points(None, 1.0, 0.1)
    assert len(P) <= most
    assert set(faces.tolist()) == {0}
    inside = np.random.default_rng(1).dirichlet(np.ones(3), 5000) @ tri
    assert cKDTree(P).query(inside)[0].max() < 0.75  # of the spacing 1.0


def test_the_points_of_a_mesh_are_on_its_triangles_and_no_point_comes_twice():
    """A strip of needles beside wide triangles, as the mesh of a rounded edge is."""
    x = np.linspace(0.0, 12.0, 5)
    V = np.array([[a, b, 0.1 * a] for b in (0.0, 0.05, 4.0) for a in x])
    T = np.array([t for i in (0, 1, 2, 3, 5, 6, 7, 8)
                  for t in ((i, i + 1, i + 6), (i, i + 6, i + 5))])  # fmt: skip
    P, of = sampling.triangle_points(V, T, 0.5)
    assert len(P) == len(of)
    assert len(np.unique(np.round(P, 9), axis=0)) == len(P)
    assert cKDTree(P).query(V)[0].max() < 1e-12  # every vertex is a point
    t = V[T[of]]
    w = np.stack([np.linalg.lstsq(np.vstack([a.T, np.ones(3)]), np.r_[p, 1.0], rcond=None)[0]
                  for a, p in zip(t, P, strict=True)])  # fmt: skip
    assert w.min() > -1e-9  # inside the triangle it is said to be on
    assert np.abs(np.einsum("ij,ijk->ik", w, t) - P).max() < 1e-9
    rng = np.random.default_rng(2)
    inside = np.einsum("kj,mjc->mkc", rng.dirichlet(np.ones(3), 200), V[T]).reshape(-1, 3)
    assert cKDTree(P).query(inside)[0].max() < 0.5


def _converted(shape):
    """The same shape with B-spline surfaces, as a handle."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

    from reshape.kernel import ShapeHandle

    return ShapeHandle.from_shape(BRepBuilderAPI_NurbsConvert(shape, True).Shape(), "converted")


def _torus():
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeTorus

    return BRepPrimAPI_MakeTorus(10.0, 3.0).Shape()


@pytest.mark.parametrize("spline", [False, True])
def test_samples_cover_a_face_the_mesher_leaves_far_off(monkeypatch, spline):
    """The kernel's mesher left triangles 0.07 mm off a face at 0.01 mm: their samples were left
    out, three quarters of some faces of SimJEB 248."""
    from reshape.kernel import ShapeHandle

    part = _converted(_torus()) if spline else ShapeHandle.from_shape(_torus(), "part")
    good, _, _ = sampling.area_samples(part, 1.0)
    mesh, asked = sampling.tessellate, []

    def careless(shape, deflection_mm, *a):
        asked.append(deflection_mm)
        return mesh(shape, 40.0 * deflection_mm, 1.0)

    monkeypatch.setattr(sampling, "tessellate", careless)
    P, n, _ = sampling.area_samples(part, 1.0)
    assert len(asked) == 1
    across = np.hypot(P[:, 0], P[:, 1])
    ring = P * [1.0, 1.0, 0.0] * (10.0 / across)[:, None]  # the nearest point of the centre line
    assert np.abs(np.linalg.norm(P - ring, axis=1) - 3.0).max() < 1e-9
    assert np.abs(n - (P - ring) / 3.0).max() < 1e-6  # outwards
    assert cKDTree(P).query(good)[0].max() < 1.0  # no hole anywhere


def test_samples_of_splines_are_those_of_the_surfaces_they_were_made_of():
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCone

    from reshape.kernel import ShapeHandle

    for shape in (_torus(), BRepPrimAPI_MakeCone(6.0, 2.0, 9.0).Shape()):
        P, n, face = sampling.area_samples(ShapeHandle.from_shape(shape, "part"), 1.0)
        Q, m, other = sampling.area_samples(_converted(shape), 1.0)
        for (A, a, i), (B, b, j) in (((P, n, face), (Q, m, other)), ((Q, m, other), (P, n, face))):
            for k in np.unique(i):  # no sample of one far from those of the other
                d, near = cKDTree(B[j == k]).query(A[i == k])
                assert d.max() < 1.0
                close = d < 1e-6
                assert np.abs(a[i == k][close] - b[j == k][near[close]]).max(initial=0.0) < 1e-6


def test_the_samples_of_a_periodic_spline_go_across_its_seam():
    """A patch of a closed surface over its seam: (u, v) of the mesh outside the first period."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCC.Core.Geom import Geom_BSplineSurface, Geom_ToroidalSurface
    from OCC.Core.GeomConvert import geomconvert
    from OCC.Core.gp import gp_Ax3

    from reshape.kernel import ShapeHandle

    s = geomconvert.SurfaceToBSplineSurface(Geom_ToroidalSurface(gp_Ax3(), 10.0, 3.0))
    s = Geom_BSplineSurface.DownCast(s)
    s.SetUPeriodic()
    s.SetVPeriodic()
    u, v = s.UPeriod(), s.VPeriod()
    face = BRepBuilderAPI_MakeFace(s, 0.8 * u, 1.2 * u, 0.9 * v, 1.3 * v, 1e-7).Face()
    P, _, _ = sampling.area_samples(ShapeHandle.from_shape(face, "face"), 0.5)
    angle = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    assert len(P) > 200
    assert angle.min() < -60.0
    assert angle.max() > 60.0
    assert np.abs(angle).max() < 80.0  # none on the far side
    assert cKDTree(P).query(P, k=2)[0][:, 1].max() < 0.75


def test_a_tessellation_knows_the_parameters_of_its_corners():
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCC.Core.gp import gp_Trsf, gp_Vec
    from OCC.Core.TopLoc import TopLoc_Location

    from reshape.kernel import ShapeHandle

    move = gp_Trsf()
    move.SetTranslation(gp_Vec(5.0, -3.0, 2.0))
    placed = _torus().Moved(TopLoc_Location(move))  # by a location, its surfaces stay as they are
    turned = BRepBuilderAPI_Transform(_torus(), move, True).Shape()
    for shape in (placed, turned, _converted(_torus()).shape):
        h = ShapeHandle.from_shape(shape, "part")
        fm = sampling.tessellate(h, 0.1)
        assert fm.uv.shape == (len(fm.triangles), 3, 2)
        for t, k, uv in list(zip(fm.triangles, fm.face_index, fm.uv, strict=True))[::25]:
            surf = BRep_Tool.Surface(h.index.face(h.index.faces[k]))
            at = [surf.Value(*x).Coord() for x in uv.tolist()]
            assert np.abs(np.array(at) - fm.vertices[t]).max() < 1e-9
