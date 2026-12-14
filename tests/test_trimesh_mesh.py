"""trimesh smoke tests on an STL tessellated from the reference B-Rep by OpenCascade."""

import math

import numpy as np
import pytest
import trimesh
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.GProp import GProp_GProps
from OCC.Core.StlAPI import StlAPI_Writer

LINEAR_DEFLECTION = 0.01  # absolute chord sag limit, model units
ANGULAR_DEFLECTION = 0.1  # radians
COORD_ATOL = 1e-9  # planar coordinates survive float32 STL storage exactly here


@pytest.fixture(scope="module")
def brep_and_mesh(make_part, tmp_path_factory):
    part = make_part()
    props = GProp_GProps()
    brepgprop.VolumeProperties(part, props)
    brep_volume = props.Mass()
    props = GProp_GProps()
    brepgprop.SurfaceProperties(part, props)
    brep_area = props.Mass()

    mesher = BRepMesh_IncrementalMesh(part, LINEAR_DEFLECTION, False, ANGULAR_DEFLECTION, True)
    assert mesher.IsDone()
    path = tmp_path_factory.mktemp("stl") / "box_with_hole.stl"
    writer = StlAPI_Writer()
    writer.SetASCIIMode(False)
    assert writer.Write(part, str(path))

    mesh = trimesh.load_mesh(path, file_type="stl")
    return brep_volume, brep_area, mesh


def test_stl_import(brep_and_mesh):
    _, _, mesh = brep_and_mesh
    assert isinstance(mesh, trimesh.Trimesh)
    assert not mesh.is_empty


def test_vertex_and_face_access(brep_and_mesh, reference):
    _, _, mesh = brep_and_mesh
    v, f = mesh.vertices, mesh.faces
    assert v.ndim == 2
    assert v.shape[1] == 3
    assert f.ndim == 2
    assert f.shape[1] == 3
    assert np.issubdtype(f.dtype, np.integer)
    assert f.min() >= 0
    assert f.max() < len(v)
    # STL stores a triangle soup; trimesh must have merged shared corners.
    assert len(v) < 3 * len(f)
    np.testing.assert_allclose(v.min(axis=0), [0.0, 0.0, 0.0], atol=COORD_ATOL)
    np.testing.assert_allclose(
        v.max(axis=0), [reference.lx, reference.ly, reference.lz], atol=COORD_ATOL
    )
    # Box with one through-hole has genus 1: Euler characteristic V - E + F = 0.
    assert mesh.euler_number == 0


def test_face_normals(brep_and_mesh, reference):
    _, _, mesh = brep_and_mesh
    n = mesh.face_normals
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-9)

    c = mesh.triangles_center
    top = np.isclose(c[:, 2], reference.lz, atol=COORD_ATOL)
    bottom = np.isclose(c[:, 2], 0.0, atol=COORD_ATOL)
    assert top.any()
    assert bottom.any()
    np.testing.assert_allclose(n[top], np.tile([0.0, 0.0, 1.0], (top.sum(), 1)), atol=1e-6)
    np.testing.assert_allclose(n[bottom], np.tile([0.0, 0.0, -1.0], (bottom.sum(), 1)), atol=1e-6)

    # Hole wall: outward normals of the solid point towards the hole axis.
    radial = c[:, :2] - np.asarray(reference.hole_center_xy)
    wall = (np.linalg.norm(radial, axis=1) < reference.hole_radius) & ~top & ~bottom
    assert wall.any()
    assert np.all(np.einsum("ij,ij->i", n[wall, :2], radial[wall]) < 0.0)


def test_face_adjacency(brep_and_mesh):
    _, _, mesh = brep_and_mesh
    # Closed 2-manifold: every edge is shared by exactly two faces.
    assert mesh.face_adjacency.shape == (3 * len(mesh.faces) // 2, 2)
    angles = mesh.face_adjacency_angles
    # Coplanar neighbours meet at 0; the sharpest edges are the 90-degree ones.
    assert angles.min() == pytest.approx(0.0, abs=1e-6)
    assert angles.max() == pytest.approx(math.pi / 2, abs=1e-6)


def test_watertight_and_winding(brep_and_mesh):
    _, _, mesh = brep_and_mesh
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert mesh.is_volume


def test_volume_and_area_against_brep(brep_and_mesh, reference):
    brep_volume, brep_area, mesh = brep_and_mesh
    assert brep_volume == pytest.approx(reference.volume, rel=1e-9)
    assert brep_area == pytest.approx(reference.area, rel=1e-9)

    r, d = reference.hole_radius, LINEAR_DEFLECTION
    # Mesh nodes lie on the exact surfaces, so the hole becomes a polygon
    # inscribed in the circle: the mesh can only gain volume, at most the
    # hole-wall area times the chord sag limit.
    dv = mesh.volume - brep_volume
    assert -1e-9 * brep_volume <= dv <= reference.curved_area * d

    # Area: the wall loses at most a fraction ~d/(3r) (bounded here by d/r);
    # each cap gains at most perimeter * d between circle and polygon.
    area_bound = reference.curved_area * d / r + 2 * (2 * math.pi * r) * d
    assert abs(mesh.area - brep_area) <= area_bound
