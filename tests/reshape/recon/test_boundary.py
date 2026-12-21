"""Explicit boundary topology (report 36, priorities 5 and 7): the continuous trimming curve of
two fitted surfaces against the mesh boundary, its continuity, and proven incompatibility."""

from __future__ import annotations

import numpy as np

from reshape.recon.boundary import network_curves, no_common_point, trim_curve

FLOOR = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0})
Z = np.array([0.0, 0, 1])


def _tube(R):
    return ("cylinder", {"p0": np.zeros(3), "a": Z, "R": R})


def test_the_trimming_curve_is_the_surfaces_intersection_not_the_mesh_staircase():
    th = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    stair = 0.3 * (np.arange(24) % 2)  # the labels change at a staircase of mesh vertices
    P = np.column_stack([5.0 * np.cos(th), 5.0 * np.sin(th), stair])
    X, gap = trim_curve(FLOOR, _tube(5.0), P)
    assert gap.max() < 1e-9
    assert np.abs(X[:, 2]).max() < 1e-9
    assert np.allclose(np.hypot(X[:, 0], X[:, 1]), 5.0)


def test_tangent_surfaces_meet_without_a_determined_position_along_them():
    # a cylinder of radius 2 lying on the floor touches it along x = 0: G1 contact
    lying = ("cylinder", {"p0": np.array([0.0, 0, 2]), "a": np.array([0.0, 1, 0]), "R": 2.0})
    P = np.column_stack([np.full(5, 0.01), np.arange(5.0), np.zeros(5)])
    X, gap = trim_curve(FLOOR, lying, P)
    assert gap.max() < 1e-4
    assert np.linalg.norm(X - P, axis=1).max() < 0.02  # not thrown along the tangent


def test_surfaces_that_cannot_meet_near_the_boundary_are_proven_incompatible():
    p = np.array([[5.0, 0.0, 0.0]])
    apart = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.4})  # parallel floor 0.4 mm above
    assert no_common_point(FLOOR, apart, p, 0.5, 0.05).all()
    # the same gap within the tolerance is no proof; nor are surfaces that cross nearby
    assert not no_common_point(FLOOR, apart, p, 0.5, 0.25).any()
    assert not no_common_point(FLOOR, _tube(5.2), p, 0.5, 0.05).any()
    # a coaxial cylinder 0.4 mm larger: curvature is in the bound, still proven
    assert no_common_point(_tube(5.0), _tube(5.4), p, 0.5, 0.05).all()


def test_the_proof_never_excludes_an_existing_common_point():
    rng = np.random.default_rng(4)
    n_proven = 0
    for _ in range(300):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        R = rng.uniform(2.0, 20.0)
        sph = ("sphere", {"c": rng.normal(size=3), "R": R})
        pl = ("plane", {"n": n, "d": float(n @ sph[1]["c"]) + R * rng.uniform(0.9, 1.1)})
        q = rng.normal(size=3)
        p = sph[1]["c"] + R * (n + 0.2 * q) / np.linalg.norm(n + 0.2 * q)
        rho = rng.uniform(0.1, 1.0)
        if no_common_point(sph, pl, p[None], rho, 0.0)[0]:
            n_proven += 1
            Y = p + rho * rng.uniform(0, 1, (4000, 1)) ** (1 / 3) * _unit(
                rng.normal(size=(4000, 3)))  # fmt: skip
            fs = np.linalg.norm(Y - sph[1]["c"], axis=1) - R
            fp = Y @ n - pl[1]["d"]
            # no sampled point is on both sides' zero set: the difference keeps its sign
            s = np.sign((p - sph[1]["c"]) @ n)
            g = fs - s * fp
            assert (np.sign(g) == np.sign(g[0])).all()
    assert n_proven > 10


def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_a_box_edge_network_has_shared_g0_curves_between_its_corners():
    # an open corner of three unit squares: one curve per pair, each from the corner vertex
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
                 float)  # fmt: skip
    T = np.array([[0, 1, 4], [0, 4, 2], [0, 5, 1], [0, 3, 5], [0, 2, 6], [0, 6, 3]])
    labels = np.array([0, 0, 1, 1, 2, 2])
    planes = {0: ("plane", {"n": Z, "d": 0.0}),
              1: ("plane", {"n": np.array([0.0, 1, 0]), "d": 0.0}),
              2: ("plane", {"n": np.array([1.0, 0, 0]), "d": 0.0})}  # fmt: skip
    cs = network_curves(V, T, labels, planes, delta_mm=0.05)
    assert sorted(c.regions for c in cs) == [(0, 1), (0, 2), (1, 2)]
    assert all(c.continuity == "G0" and c.status == "compatible" for c in cs)
    planes[1] = ("plane", {"n": np.array([0.0, 0, 1]), "d": 3.0})  # cannot reach region 0
    bad = {c.regions: c.status for c in network_curves(V, T, labels, planes, delta_mm=0.05)}
    assert bad[(0, 1)] == "incompatible"
    assert bad[(0, 2)] == "compatible"
