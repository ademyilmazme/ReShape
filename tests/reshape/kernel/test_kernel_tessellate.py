# ruff: noqa: PT018, PT011
"""Face-labelled tessellation as numpy arrays."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.core.errors import KernelError
from reshape.kernel import area, inject_fault, tessellate, volume


def test_labels_welding_and_read_only(part_handle):
    mesh = tessellate(part_handle, 0.05, 0.3)
    assert mesh.n_faces == 7
    assert set(np.unique(mesh.face_index)) == set(range(7))
    assert mesh.vertices.shape[1] == 3 and mesh.triangles.shape[1] == 3
    assert mesh.triangles.max() < len(mesh.vertices)
    assert len(np.unique(mesh.vertices, axis=0)) == len(mesh.vertices)  # welded
    for arr in (mesh.vertices, mesh.triangles, mesh.face_index):
        assert not arr.flags.writeable


def test_triangle_areas_and_oriented_volume_match_the_exact_values(part_handle):
    mesh = tessellate(part_handle, 0.01, 0.1)
    tri = mesh.vertices[mesh.triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.linalg.norm(cross, axis=1).sum() / 2 == pytest.approx(area(part_handle), rel=2e-3)
    signed_volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    assert signed_volume == pytest.approx(volume(part_handle), rel=2e-3)  # outward orientation


def test_face_labels_follow_the_topology_index_order(part_handle):
    mesh = tessellate(part_handle, 0.05)
    idx = part_handle.index
    for fi, kind in enumerate(idx.surface_types):
        tri = mesh.vertices[mesh.triangles[mesh.face_index == fi]]
        if kind == "plane":  # all vertices of a planar face share one coordinate plane
            flat = np.ptp(tri.reshape(-1, 3), axis=0).min()
            assert flat < 1e-9


def test_deflection_controls_density_and_validation(part_handle):
    coarse = tessellate(part_handle, 0.5)
    fine = tessellate(part_handle, 0.01)
    assert len(fine.triangles) > len(coarse.triangles)
    with pytest.raises(ValueError):
        tessellate(part_handle, 0.0)


def test_tessellation_failure_is_a_kernel_error(part_handle):
    with inject_fault("tessellate", "not_done"), pytest.raises(KernelError):
        tessellate(part_handle, 0.1)
