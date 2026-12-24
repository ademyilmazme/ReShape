"""A closed mesh may hold triangles without area (report 39): they have no face, and the facets on
their two sides are joined all the same."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.kernel import analyzer_report, closure_report, solid_report
from reshape.kernel.build import analytic_solid
from reshape.kernel.facets import Facets, faceted_solid
from reshape.kernel.queries import volume

SIZE = np.array([20.0, 12.0, 3.0])


def _plate():
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * SIZE
    Q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return V, np.array([t for q in Q for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])


def _split(V, T, i: int, k: int, s: float):
    """A vertex on edge ``k`` of triangle ``i`` that only the triangle across the edge uses; a
    triangle without area closes the mesh."""
    a, b, c = int(T[i, k]), int(T[i, (k + 1) % 3]), len(V)
    V = np.r_[V, [(1 - s) * V[a] + s * V[b]]]
    e = [(tuple(t), m) for t in T.tolist() for m in range(3) if (t[m], t[(m + 1) % 3]) == (b, a)]
    (t, m), = e
    d = t[(m + 2) % 3]
    keep = ~(T == t).all(axis=1)
    return V, np.r_[T[keep], [[b, c, d], [c, a, d], [a, c, b]]]


def _whole(handle, want: float) -> None:
    assert analyzer_report(handle).valid
    c, s = closure_report(handle), solid_report(handle)
    assert not c.free_edges
    assert not c.non_manifold_edges
    assert s.n_solids == 1
    assert all(s.shells_closed)
    assert volume(handle) == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_a_faceted_solid_is_closed_across_triangles_without_area(seed):
    rng = np.random.default_rng(seed)
    V, T = _plate()
    for _ in range(1 + seed % 6):  # (again on the edges of triangles that are flat already)
        V, T = _split(V, T, int(rng.integers(len(T))), int(rng.integers(3)), rng.uniform(0.2, 0.8))
    V = V @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    t = V[T]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        T = T[:, ::-1]
    _whole(faceted_solid(V, T), float(SIZE.prod()))


def test_two_vertices_in_one_place_are_one():
    V, T = _plate()
    c = len(V)  # a second vertex at corner 7, used by some of the triangles round it
    V = np.r_[V, V[7:8]]
    at = np.flatnonzero((T == 7).any(axis=1))
    e = {(a, b) for i in at[2:] for a, b in zip(T[i], np.roll(T[i], -1), strict=True)}
    T = T.copy()
    for i in at[:2]:
        T[i][T[i] == 7] = c
    both = {(a, b) for i in at[:2] for a, b in zip(T[i], np.roll(T[i], -1), strict=True)}
    flat = []
    for a, b in both:  # where a triangle of c meets one of 7 a triangle (c, 7, x) closes the mesh
        if b == c and (7, a) in e:
            flat.append([c, a, 7])
        if a == c and (b, 7) in e:
            flat.append([b, c, 7])
    T = np.r_[T, flat]
    fc = Facets(V)
    fc.flatten(T)
    assert fc.same == {c: 7}
    _whole(faceted_solid(V, T), float(SIZE.prod()))


def test_the_facets_beside_a_fitted_face_too():
    """The upper face keeps its plane, the others are facets; one has a triangle without area."""
    V, T = _plate()
    top = (V[T][:, :, 2] == SIZE[2]).all(axis=1)
    i = next(i for i in np.flatnonzero(~top) if (V[T[i], 2] > 0).sum() == 1)
    k = next(k for k in range(3) if V[T[i, [k, (k + 1) % 3]], 2].max() == 0.0)
    V, T = _split(V, T, i, k, 0.4)
    top = (V[T][:, :, 2] == SIZE[2]).all(axis=1)
    fits = {1: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": float(SIZE[2])})}
    handle, info = analytic_solid(V, T, top.astype(int), fits, sew_tolerance_mm=1e-4)
    assert handle is not None, info
    _whole(handle, float(SIZE.prod()))


def test_an_ordinary_mesh_is_left_as_it_is():
    V, T = _plate()
    fc = Facets(V)
    fc.flatten(T)
    assert not fc.inner
    assert not fc.same
    assert not fc.flat
    assert len(faceted_solid(V, T).index.faces) == 6
