"""Rows of swept surfaces are no analytic faces; a torus, a tapered shaft and a bent pipe are."""

from __future__ import annotations

import numpy as np

from reshape.recon import workclock
from reshape.recon.exactsplit import _Search, exact_faces
from reshape.recon.fits import Fit
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.segment import SegParams
from reshape.recon.slices import swept_rows, torus_circles

TAU = 0.05


def _grid(rings: np.ndarray):
    """The triangles of closed rings ``(n, k, 3)``: an open tube."""
    n, k = rings.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing="ij")
    a, b = i * k + j, i * k + (j + 1) % k
    T = np.stack([np.stack([a, b, b + k], -1), np.stack([a, b + k, a + k], -1)], 2)
    return rings.reshape(-1, 3), T.reshape(-1, 3)


def _pipe(path: np.ndarray, normals: np.ndarray, radius, around: int = 24):
    """Rings of ``radius`` about the points of a plane curve (``normals``: in its plane)."""
    t = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    z = np.array([0.0, 0.0, 1.0])
    r = np.broadcast_to(radius, len(path))[:, None, None]
    return path[:, None] + r * (np.cos(t)[None, :, None] * normals[:, None]
                                + np.sin(t)[None, :, None] * z)  # fmt: skip


def _exact(V, T):
    table = build_edge_table(V, T)
    faces, left, _band = exact_faces(MeshCtx(table, TAU), table, np.arange(len(T)),
                                     SegParams(tau_mm=TAU), workclock.now() + 3000.0)  # fmt: skip
    return sorted(k for _r, k, _f in faces), left


def _straight(xs):
    path = np.column_stack([xs, np.zeros(len(xs)), np.zeros(len(xs))])
    return path, np.tile([0.0, 1.0, 0.0], (len(xs), 1))


def test_a_pipe_along_a_free_curve_is_not_cut_into_cylinders():
    s = np.linspace(0.0, 1.0, 25)
    path = np.column_stack([30.0 * s, 5.0 * np.sin(2.2 * s) + 3.0 * s**3, np.zeros(len(s))])
    d = np.gradient(path, s, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    # each row between two circles about its own chord: a thin pipe's is exactly a cylinder
    kinds, left = _exact(*_grid(_pipe(path, np.column_stack([-d[:, 1], d[:, 0], 0 * s]), 0.1, 36)))
    assert kinds == []
    assert len(left) == 24 * 2 * 36


def test_a_turned_free_profile_is_not_cut_into_cones():
    x = np.linspace(0.0, 20.0, 21)
    path, n = _straight(x)
    kinds, _left = _exact(*_grid(_pipe(path, n, 5.0 + np.sin(0.3 * x) + 0.02 * x**1.5, 48)))
    assert kinds == []  # thirteen cones and a torus before the rows were judged together


def test_a_tapered_shaft_is_a_cylinder_a_cone_and_a_cylinder():
    path, n = _straight(np.array([0.0, 10.0, 16.0, 30.0]))
    kinds, left = _exact(*_grid(_pipe(path, n, np.array([5.0, 5.0, 4.5, 4.5]))))
    assert kinds == ["cone", "cylinder", "cylinder"]
    assert not len(left)


def test_a_bent_pipe_is_two_cylinders_and_a_finely_meshed_torus():
    a = np.linspace(0.0, 0.5 * np.pi, 13)
    arc = np.column_stack([np.sin(a), 1.0 - np.cos(a), 0 * a]) * 4.0
    path = np.concatenate([[[-15.0, 0.0, 0.0]], arc, [[4.0, 19.0, 0.0]]])
    na = np.column_stack([-np.sin(a), np.cos(a), 0 * a])
    kinds, left = _exact(*_grid(_pipe(path, np.concatenate([na[:1], na, na[-1:]]), 1.0)))
    assert kinds == ["cylinder", "cylinder", "torus"]
    assert not len(left)


def _solid_ring(R: float, h: float, wall: float, n: int = 48):
    """A closed washer: two flat rings and two cylinders of height ``h``."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c = np.column_stack([np.cos(t), np.sin(t), 0 * t])
    loops = [(R, 0.0), (R, h), (R - wall, h), (R - wall, 0.0)]
    V = np.concatenate([r * c + [0.0, 0.0, z] for r, z in loops])
    i = np.arange(n)
    T = []
    for k in range(4):
        a, b = k * n + i, k * n + (i + 1) % n
        up = ((k + 1) % 4 - k) * n
        T += [np.column_stack([a, b, b + up]), np.column_stack([a, b + up, a + up])]
    return V, np.concatenate(T)


def test_a_flat_ring_is_a_cylinder_not_the_sphere_through_its_two_circles():
    kinds, left = _exact(*_solid_ring(4.4754, 0.21, 1.0))
    assert kinds == ["cylinder", "cylinder", "plane", "plane"]
    assert not len(left)


def test_a_coarse_sphere_is_one_face():
    # equilateral facets are c^2 kappa / 6 off the sphere at their centres, four times what the
    # angles across their edges tell
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=2, radius=30.0)
    kinds, left = _exact(np.asarray(m.vertices), np.asarray(m.faces))
    assert kinds == ["sphere"]
    assert not len(left)


def test_an_arc_may_border_two_rows():
    # beyond one arc of the middle row the next row is in two halves: the row there is one of
    # them, not the one with the mean of their numbers
    around = 24
    V, T = _grid(_pipe(*_straight(np.linspace(0.0, 6.0, 4)), 2.0, around))
    before, middle, beyond = np.arange(len(T)).reshape(3, -1)
    half = np.isin(beyond % (2 * around) // 2 % around, np.arange(around // 2))
    x = np.array([1.0, 0.0, 0.0])
    leaning = np.array([np.cos(0.1), np.sin(0.1), 0.0])
    rows = {0: (before, leaning), 2: (middle, x),
            4: (beyond[half], leaning), 8: (beyond[~half], leaning)}  # fmt: skip
    gone = swept_rows(V, T, build_edge_table(V, T), rows, np.zeros(len(T), bool), lambda _t: None)
    assert 2 in gone


def test_a_flat_ring_between_two_fillets_is_a_plane_not_the_torus_through_their_next_circles():
    # ABC 1913: three circles about one axis are exactly on a torus, whatever they were cut from
    a = np.linspace(0.0, 0.5 * np.pi, 12)
    x = np.r_[-7.0, 3.0 * np.sin(a), 3.0 * np.cos(a), -7.0]
    rho = np.r_[7.5, 10.5 - 3.0 * np.cos(a), 12.0 + 3.0 * np.sin(a), 15.0]
    path, n = _straight(x)
    V, T = _grid(_pipe(path, n, rho, 144))
    table = build_edge_table(V, T)
    faces, left, _band = exact_faces(MeshCtx(table, TAU), table, np.arange(len(T)),
                                     SegParams(tau_mm=TAU), workclock.now() + 3000.0)  # fmt: skip
    assert not len(left)
    rows = sorted((k, len(r) // (2 * 144)) for r, k, _f in faces)
    assert rows == [("cylinder", 1), ("cylinder", 1), ("plane", 1), ("torus", 11), ("torus", 11)]


def test_a_torus_of_two_rows_of_its_own_is_kept():
    # three circles as well, but none of its facets is on the faces beside it
    a = np.linspace(0.0, 0.5 * np.pi, 3)
    path, n = _straight(np.r_[-7.0, np.sin(a)])
    V, T = _grid(_pipe(path, n, np.r_[8.0, 9.0 - np.cos(a)], 72))
    table = build_edge_table(V, T)
    s = _Search(MeshCtx(table, TAU), table, np.arange(len(T)), SegParams(tau_mm=TAU))
    axis = {"c": np.array([0.0, 0.0, 0.0]), "a": np.array([1.0, 0.0, 0.0])}
    wall, fillet = np.arange(2 * 72), np.arange(2 * 72, len(T))
    s.take(wall, Fit("cylinder", {"p0": axis["c"], "a": axis["a"], "R": 8.0}, 0.0, 0.0))
    s.take(fillet, Fit("torus", {**axis, "R": 9.0, "r": 1.0}, 0.0, 0.0))
    assert s.undetermined(fillet, s.faces[1][2], 1e-4)
    s.give_back_borrowed(1e-4)
    assert [k for _r, k, _f in s.faces] == ["cylinder", "torus"]


def test_a_rim_with_two_equal_chamfers_is_no_torus():
    # the synthetic disk: the four circles of cone, cylinder and cone are exactly on one torus
    path, n = _straight(np.array([-7.0, -6.0, 6.0, 7.0]))
    kinds, left = _exact(*_grid(_pipe(path, n, np.array([29.0, 30.0, 30.0, 29.0]), 144)))
    assert kinds == ["cone", "cone", "cylinder"]
    assert not len(left)


def test_two_cones_that_meet_at_a_crease_are_no_torus():
    path, n = _straight(np.array([-7.0, 0.0, 6.0]))
    kinds, left = _exact(*_grid(_pipe(path, n, np.array([30.0, 28.0, 21.0]), 144)))
    assert kinds == ["cone", "cone"]
    assert not len(left)


def test_the_fourth_circle_of_a_symmetric_profile_is_no_evidence_for_a_torus():
    def circles(steps):
        t = np.radians(np.cumsum(np.r_[20.0, steps]))
        P = np.column_stack([10.0 + 2.0 * np.cos(t), np.zeros(len(t)), 2.0 * np.sin(t)])
        g = {"c": np.zeros(3), "a": np.array([0.0, 0.0, 1.0]), "R": 10.0, "r": 2.0}
        return torus_circles(g, P, 1e-3)

    assert circles([8.0, 82.0, 8.0]) == 3
    assert circles([30.0, 30.0, 30.0]) == 4  # an arc in equal steps
    assert circles([20.0, 30.0, 40.0]) == 4
    assert circles([8.0, 40.0, 40.0, 8.0]) == 5
