"""Curves drawn on the mesh, projected exactly (``retopo.cut``): the triangles are cut along the
curve, the mesh stays closed and consistently wound, untouched triangles keep their indices, and
the curve splits its region where it was drawn, also on a coarse mesh without interior vertices.
"""

from __future__ import annotations

import numpy as np
import pytest

from reshape.retopo.curves import pick
from reshape.retopo.cut import cut_curve, insert_point
from reshape.retopo.edit import split_region
from reshape.retopo.fit import region_key
from reshape.retopo.network import Network, check, edge_pairs


def _closed_and_wound(net: Network) -> None:
    T = net.triangles
    _, tri = edge_pairs(net)
    assert 2 * len(tri) == 3 * len(T)  # every edge has exactly two triangles
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    assert len(np.unique(he, axis=0)) == len(he)  # no directed edge twice: consistent winding


def _pick(net, x, y, z, d):
    h = pick(net, np.array([x, y, z], float), np.array(d, float))
    assert h is not None
    return h["point"], h["triangle"]


def test_a_cut_across_a_coarse_face_is_straight_and_splits_it_there(make_box):
    V, T, F = make_box(1)  # two triangles per side: no interior vertex anywhere
    net = Network(V, T, F)
    top = int(F[np.argmax(V[T].mean(axis=1)[:, 2])])
    before = {r: region_key(net, np.nonzero(net.labels == r)[0], "auto")
              for r in range(6) if r != top}  # fmt: skip
    picks = [_pick(net, 12.0, 0.5, 20.0, (0, 0, -1)), _pick(net, 12.0, 19.5, 20.0, (0, 0, -1))]
    new, chain = cut_curve(net, picks, top)
    _closed_and_wound(new)
    assert check(new) == []
    P = new.vertices[chain]
    assert np.allclose(P[:, 0], 12.0, atol=1e-9)  # where it was drawn, not along a diagonal
    assert np.allclose(P[:, 2], 10.0, atol=1e-12)
    assert np.isclose(P[0, 1], 0.0)  # ends on the boundary
    assert np.isclose(P[-1, 1], 20.0)
    # the curve's ends split the boundary edges they lie on, so the two regions there gain a
    # vertex; every other triangle keeps its index and vertices
    at_ends = np.any(np.isin(new.triangles, [chain[0], chain[-1]]), axis=1)
    ends = {int(r) for r in new.labels[at_ends]}
    assert ends - {top} == {2, 3}
    m = len(T)
    keep = ~np.isin(net.labels, list(ends))
    assert np.array_equal(new.triangles[:m][keep], net.triangles[keep])
    split = split_region(new, chain)
    assert check(split) == []
    assert len(split.regions()) == 7
    tops = [r for r in split.regions().tolist() if r not in before]
    assert len(tops) == 2
    for r in tops:  # each side of the cut lies on one side of x = 12
        cx = split.vertices[split.triangles[split.labels == r]].mean(axis=1)[:, 0]
        assert (cx < 12.0).all() or (cx > 12.0).all()
    after = {r: region_key(split, np.nonzero(split.labels == r)[0], "auto") for r in before}
    assert {r for r in before if after[r] == before[r]} == set(before) - ends  # their fits kept


def test_a_cut_with_a_bend_and_points_inside_triangles(make_box):
    V, T, F = make_box(2)
    net = Network(V, T, F)
    top = int(F[np.argmax(V[T].mean(axis=1)[:, 2])])
    picks = [_pick(net, 3.0, 0.4, 20.0, (0, 0, -1)), _pick(net, 17.0, 9.0, 20.0, (0, 0, -1)),
             _pick(net, 26.0, 19.6, 20.0, (0, 0, -1))]  # fmt: skip
    new, chain = cut_curve(net, picks, top)
    _closed_and_wound(new)
    assert np.allclose(new.vertices[chain][:, 2], 10.0)
    assert any(np.allclose(new.vertices[v], [17.0, 9.0, 10.0]) for v in chain)  # the bend
    assert len(split_region(new, chain).regions()) == 7


def test_insert_point_on_a_vertex_an_edge_and_inside(make_box):
    V, T, F = make_box(1)
    net = Network(V, T, F)
    t = int(np.argmax(V[T].mean(axis=1)[:, 2]))
    P = V[T[t]]
    same, v = insert_point(net, P[0], t)
    assert same is net
    assert v == int(T[t][0])
    mid = 0.5 * (P[0] + P[1])
    on_edge, v = insert_point(net, mid, t)
    assert len(on_edge.triangles) == len(T) + 2
    assert np.allclose(on_edge.vertices[v], mid)
    _closed_and_wound(on_edge)
    inside, v = insert_point(net, P.mean(axis=0), t)
    assert len(inside.triangles) == len(T) + 2
    _closed_and_wound(inside)
    n0 = np.cross(P[1] - P[0], P[2] - P[0])
    for tri in inside.triangles[np.any(inside.triangles == v, axis=1)]:
        Q = inside.vertices[tri]
        assert np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ n0 > 0  # wound as the triangle it split


def test_a_cut_on_a_cylinder_lies_on_its_mesh(make_cylinder):
    V, T, L = make_cylinder(24, 6)
    net = Network(V, T, L)
    picks = [_pick(net, 30.0, 0.0, 2.0, (-1, 0, 0)), _pick(net, 30.0, 0.0, 28.0, (-1, 0, 0))]
    new, chain = cut_curve(net, picks, 0, first_on_boundary=True, last_on_boundary=True)
    _closed_and_wound(new)
    P = new.vertices[chain]
    assert np.isclose(P[0, 2], 0.0)
    assert np.isclose(P[-1, 2], 30.0)
    assert np.allclose(P[:, 1], 0.0, atol=1e-9)  # the section by the plane y = 0
    # every inserted point lies on an edge of the input mesh (the same surface)
    r = np.hypot(P[:, 0], P[:, 1])
    assert (r <= 10.0 + 1e-9).all()
    assert (r >= 10.0 * np.cos(np.pi / 24) - 1e-9).all()


def test_a_curve_that_leaves_its_region_is_refused(make_box):
    V, T, F = make_box(2)
    net = Network(V, T, F)
    top = int(F[np.argmax(V[T].mean(axis=1)[:, 2])])
    side = _pick(net, 15.0, -5.0, 5.0, (0, 1, 0))  # a point on another face
    with pytest.raises(ValueError, match="leaves the region"):
        cut_curve(net, [_pick(net, 15.0, 10.0, 20.0, (0, 0, -1)), side], top,
                  first_on_boundary=False, last_on_boundary=False)  # fmt: skip
