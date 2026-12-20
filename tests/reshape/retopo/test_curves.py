# ruff: noqa: PT018
"""Curves on the mesh (``retopo.curves``): picking by view rays, paths along mesh edges that
follow the projection of the segment between two picks, smooth display curves."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from reshape.mesh.spatial import TriangleIndex
from reshape.retopo.curves import path, pick, projection_offset, smooth, vertex_normals
from reshape.retopo.edit import add_corner

TOP, Y0 = 5, 2


# -- pick -------------------------------------------------------------------------------------


def test_pick_hits_the_nearest_face_and_reports_nearby_topology(box, vertex_at):
    hit = pick(box, (15.2, 10.1, 50.0), (0.0, 0.0, -2.0))  # straight down onto the top face
    assert hit["region"] == TOP and box.labels[hit["triangle"]] == TOP
    assert np.allclose(hit["point"], (15.2, 10.1, 10.0)) and hit["distance"] == pytest.approx(20)
    assert hit["vertex"] == vertex_at(box, (15.0, 10.0, 10.0))
    assert hit["boundary_vertex"] is None and hit["topology_vertex"] is None
    up = pick(box, (3.0, 4.0, -5.0), (0.0, 0.0, 1.0))  # from below: the bottom face first
    assert up["region"] == 4 and up["point"][2] == pytest.approx(0.0)
    edge = pick(box, (14.0, 0.3, 50.0), (0.0, 0.0, -1.0))  # beside the edge TOP | Y0
    assert edge["boundary_vertex"] == vertex_at(box, (15.0, 0.0, 10.0))
    assert edge["topology_vertex"] is None
    marked = pick(add_corner(box, edge["boundary_vertex"]), (14.0, 0.3, 50.0), (0, 0, -1))
    assert marked["topology_vertex"] == edge["boundary_vertex"]
    near_corner = pick(box, (0.4, 0.3, 50.0), (0.0, 0.0, -1.0))
    assert near_corner["topology_vertex"] == vertex_at(box, (0.0, 0.0, 10.0))  # a junction
    assert pick(box, (100.0, 100.0, 100.0), (1.0, 0.0, 0.0)) is None
    through_vertex = pick(box, (15.0, 10.0, 50.0), (0.0, 0.0, -1.0))  # exactly on a vertex
    assert through_vertex is not None and through_vertex["region"] == TOP
    with pytest.raises(ValueError, match="non-zero"):
        pick(box, (0, 0, 0), (0, 0, 0))


# -- path -------------------------------------------------------------------------------------


def shortest(net, a, b, region):
    """The plain shortest path along the region's mesh edges (lengths only)."""
    T = net.triangles[net.labels == region]
    n = len(net.vertices)
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    keys = np.unique(he.min(axis=1) * n + he.max(axis=1))
    u, v = keys // n, keys % n
    g = sp.csr_matrix((np.linalg.norm(net.vertices[u] - net.vertices[v], axis=1), (u, v)),
                      shape=(n, n))  # fmt: skip
    _, pred = dijkstra(g, directed=False, indices=a, return_predecessors=True)
    out = [b]
    while out[-1] != a:
        out.append(int(pred[out[-1]]))
    return np.asarray(out[::-1])


def in_region(net, chain, region) -> bool:
    """Every edge of the chain is an edge of a triangle of the region."""
    T = net.triangles[net.labels == region]
    n = len(net.vertices)
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    keys = set((he.min(axis=1) * n + he.max(axis=1)).tolist())
    lo, hi = np.minimum(chain[:-1], chain[1:]), np.maximum(chain[:-1], chain[1:])
    return all(k in keys for k in (lo * n + hi).tolist())


def test_path_on_a_face_stays_in_it_and_on_the_segment(box, vertex_at):
    a, b = vertex_at(box, (0.0, 2.5, 10.0)), vertex_at(box, (30.0, 17.5, 10.0))
    chain = path(box, a, b, TOP)
    assert chain[0] == a and chain[-1] == b and in_region(box, chain, TOP)
    X, A, B = box.vertices[chain], box.vertices[a], box.vertices[b]
    t = np.clip((X - A) @ (B - A) / ((B - A) @ (B - A)), 0.0, 1.0)
    off = np.linalg.norm(X - A - t[:, None] * (B - A), axis=1)
    assert off.max() <= 0.5 * np.hypot(3.75, 2.5)  # within half a cell diagonal of the line
    with pytest.raises(ValueError, match="not on region 5"):
        path(box, a, vertex_at(box, (15.0, 0.0, 5.0)), TOP)
    inner = vertex_at(box, (15.0, 5.0, 10.0))
    across = path(box, inner, vertex_at(box, (15.0, 0.0, 5.0)))  # no region: over the edge
    rim = box.vertices[across]
    assert np.any((rim[:, 1] == 0.0) & (rim[:, 2] == 10.0))  # through the edge y = 0, z = 10
    assert path(box, a, a).tolist() == [a]


def test_path_follows_the_projected_segment_where_a_shortest_path_wanders(cylinder):
    n = 48
    N = vertex_normals(cylinder.vertices, cylinder.triangles[cylinder.labels == 0])
    for (ka, ia), (kb, ib) in [((2, 0), (20, 10)), ((1, 3), (22, 30)), ((0, 0), (24, 24))]:
        a, b = ka * n + ia, kb * n + ib
        ours, plain = path(cylinder, a, b, 0), shortest(cylinder, a, b, 0)
        V = cylinder.vertices
        off = projection_offset(V[ours], N[ours], V[a], V[b])
        off_plain = projection_offset(V[plain], N[plain], V[a], V[b])
        edge = float(np.linalg.norm(V[n] - V[0]))
        assert in_region(cylinder, ours, 0)
        assert off.max() <= 0.5 * edge  # measured 0.22-0.54 mm, edges 1.25 mm
        assert off.max() < 0.25 * off_plain.max()  # the plain path: 2.5-4.6 mm away


def test_no_path_between_disconnected_parts(cylinder):
    keep = cylinder.labels != 0  # the two caps alone are not connected
    bottom_rim, top_rim = 0, 24 * 48
    with pytest.raises(ValueError, match="not on region 2"):
        path(cylinder, bottom_rim, top_rim, 2)
    caps_only = type(cylinder)(cylinder.vertices, cylinder.triangles[keep],
                               cylinder.labels[keep])  # fmt: skip
    with pytest.raises(ValueError, match="no path joins"):
        path(caps_only, bottom_rim, top_rim)


# -- smooth -----------------------------------------------------------------------------------


def turning(X: np.ndarray) -> float:
    d = np.diff(X, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 0]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return float(np.arccos(np.clip((d[1:] * d[:-1]).sum(axis=1), -1.0, 1.0)).sum())


def test_smooth_curve_lies_on_the_mesh_holds_its_ends_and_turns_less(cylinder):
    n = 48
    chain = path(cylinder, 2 * n, 20 * n + 10, 0)  # a staircase along a helix-like curve
    X = smooth(cylinder, chain, 0.10)
    V = cylinder.vertices
    assert np.array_equal(X[0], V[chain[0]]) and np.array_equal(X[-1], V[chain[-1]])
    assert len(X) == 4 * (len(chain) - 1) + 1
    on_mesh = TriangleIndex(V, cylinder.triangles).nearest(X).distance
    assert on_mesh.max() < 1e-9
    radial = np.hypot(X[:, 0], X[:, 1])
    assert np.all(radial <= 10.0 + 1e-9) and np.all(radial >= 10.0 * np.cos(np.pi / n) - 1e-9)
    assert turning(X) < 0.5 * turning(V[chain])
    assert np.allclose(smooth(cylinder, chain[:2], 0.1), V[chain[:2]])
    with pytest.raises(ValueError, match="not in the mesh"):
        smooth(cylinder, [0, 10**7], 0.1)
