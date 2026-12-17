# ruff: noqa: PT018, PT011
"""Exact point-triangle distance and the nearest-triangle index (E9)."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from reshape.core.errors import Cancelled
from reshape.core.issues import Issue, Severity
from reshape.mesh import METHODS, TriangleIndex, closest_points_on_triangles


def _random_triangles(rng, n):
    a = rng.uniform(-5, 5, (n, 3))
    return a, a + rng.uniform(-3, 3, (n, 3)), a + rng.uniform(-3, 3, (n, 3))


def test_closest_point_matches_trimesh_on_random_and_degenerate_triangles():
    rng = np.random.default_rng(1)
    a, b, c = _random_triangles(rng, 400)
    # degenerate: collinear, coincident vertices, tiny needle
    b[:10] = a[:10] + 2.0 * (c[:10] - a[:10])
    b[10:20] = a[10:20]
    c[20:30] = a[20:30] + 1e-9
    p = rng.uniform(-8, 8, (400, 3))
    ours = closest_points_on_triangles(p, a, b, c)
    theirs = trimesh.triangles.closest_point(np.stack([a, b, c], axis=1), p)
    d_ours, d_theirs = np.linalg.norm(ours - p, axis=1), np.linalg.norm(theirs - p, axis=1)
    assert d_ours == pytest.approx(d_theirs, abs=1e-9)
    assert np.isfinite(ours).all()


def test_closest_point_regions_of_a_unit_triangle():
    a, b, c = (np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]]))
    cases = {
        (0.2, 0.2, 3.0): (0.2, 0.2, 0.0),  # interior
        (-1.0, -1.0, 0.0): (0, 0, 0),  # vertex a
        (2.0, -1.0, 0.0): (1, 0, 0),  # vertex b
        (-1.0, 3.0, 0.0): (0, 1, 0),  # vertex c
        (0.5, -2.0, 0.0): (0.5, 0, 0),  # edge ab
        (-2.0, 0.5, 0.0): (0, 0.5, 0),  # edge ac
        (1.0, 1.0, 0.0): (0.5, 0.5, 0),  # edge bc
    }
    for p, expected in cases.items():
        q = closest_points_on_triangles(np.array([p]), a, b, c)[0]
        assert q == pytest.approx(expected, abs=1e-12)


def _brute_force(vertices, triangles, pts):
    tri = vertices[triangles]
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        q = closest_points_on_triangles(
            np.broadcast_to(p, (len(tri), 3)), tri[:, 0], tri[:, 1], tri[:, 2]
        )
        out[i] = np.linalg.norm(q - p, axis=1).min()
    return out


@pytest.fixture(scope="module")
def sphere_mesh():
    m = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    return np.asarray(m.vertices), np.asarray(m.faces)


@pytest.fixture(scope="module")
def needle_mesh():
    """A long thin box tessellated into needle triangles (E9's hard case)."""
    m = trimesh.creation.box(extents=(200.0, 1.0, 1.0))
    m = m.subdivide().subdivide()
    return np.asarray(m.vertices), np.asarray(m.faces)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("which", ["sphere_mesh", "needle_mesh"])
def test_nearest_is_exact_against_brute_force(method, which, request):
    vertices, triangles = request.getfixturevalue(which)
    rng = np.random.default_rng(5)
    span = np.ptp(vertices, axis=0)
    pts = rng.uniform(vertices.min(0) - 0.2 * span, vertices.max(0) + 0.2 * span, (60, 3))
    res = TriangleIndex(vertices, triangles, method).nearest(pts)
    assert res.distance == pytest.approx(_brute_force(vertices, triangles, pts), abs=1e-9)
    assert np.linalg.norm(res.point - pts, axis=1) == pytest.approx(res.distance, abs=1e-9)
    assert res.triangle.min() >= 0 and res.triangle.max() < len(triangles)


@pytest.mark.parametrize("method", METHODS)
def test_points_on_the_mesh_have_zero_distance(method, sphere_mesh):
    vertices, triangles = sphere_mesh
    res = TriangleIndex(vertices, triangles, method).nearest(vertices[:20])
    assert res.distance.max() < 1e-9
    centroids = vertices[triangles[:20]].mean(axis=1)
    assert TriangleIndex(vertices, triangles, method).nearest(centroids).distance.max() < 1e-9


def test_both_methods_agree(sphere_mesh):
    vertices, triangles = sphere_mesh
    pts = np.random.default_rng(2).uniform(-15, 15, (50, 3))
    a = TriangleIndex(vertices, triangles, "rtree").nearest(pts).distance
    b = TriangleIndex(vertices, triangles, "kdtree").nearest(pts).distance
    assert a == pytest.approx(b, abs=1e-9)


def test_index_validation_and_cancellation(sphere_mesh):
    vertices, triangles = sphere_mesh
    with pytest.raises(ValueError):
        TriangleIndex(vertices, triangles, "octree")
    with pytest.raises(ValueError):
        TriangleIndex(vertices, triangles[:0])
    with pytest.raises(ValueError):
        TriangleIndex(vertices, triangles + len(vertices))
    with pytest.raises(ValueError):
        TriangleIndex(vertices[:, :2], triangles)

    def stop():
        raise Cancelled(Issue("CANCELLED.REQUESTED", Severity.FATAL, "s", "stop"))

    with pytest.raises(Cancelled):
        TriangleIndex(vertices, triangles).nearest(np.zeros((5, 3)), cancel_check=stop)
    assert TriangleIndex(vertices, triangles).n_triangles == len(triangles)


def test_nearest_in_batches_is_the_same_as_one_point_at_a_time(needle_mesh):
    # rtree answers in batches of BATCH points (one box query, one vectorised distance per
    # batch); kdtree one point at a time: across batch boundaries both are exact and equal
    from reshape.mesh.spatial import BATCH

    vertices, triangles = needle_mesh
    rng = np.random.default_rng(9)
    span = np.ptp(vertices, axis=0)
    pts = rng.uniform(vertices.min(0) - 0.2 * span, vertices.max(0) + 0.2 * span,
                      (2 * BATCH + 37, 3))  # fmt: skip
    pts[:50] = vertices[:50]  # on the mesh: nearest at a vertex shared by triangles
    a = TriangleIndex(vertices, triangles, "rtree").nearest(pts)
    b = TriangleIndex(vertices, triangles, "kdtree").nearest(pts)
    assert a.distance == pytest.approx(b.distance, abs=1e-9)
    sub = rng.choice(len(pts), 80, replace=False)
    assert a.distance[sub] == pytest.approx(_brute_force(vertices, triangles, pts[sub]), abs=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_within_is_nearest_inside_the_radius(method, needle_mesh):
    vertices, triangles = needle_mesh
    rng = np.random.default_rng(11)
    span = np.ptp(vertices, axis=0)
    pts = rng.uniform(vertices.min(0) - 0.2 * span, vertices.max(0) + 0.2 * span, (300, 3))
    index = TriangleIndex(vertices, triangles, method)
    full = index.nearest(pts)
    near = index.within(pts, 0.5)
    hit = full.distance <= 0.5
    assert hit.any() and (~hit).any()
    assert near.distance[hit] == pytest.approx(full.distance[hit], abs=1e-9)
    assert np.isinf(near.distance[~hit]).all() and (near.triangle[~hit] == -1).all()
