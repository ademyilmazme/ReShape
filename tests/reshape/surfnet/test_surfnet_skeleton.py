"""Authoritative vertices, edges and budgets of a surface network (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bcurve import Curve
from reshape.geometry.primitives import primitive_distance
from reshape.surfnet import Clearance, EdgeInput, build_skeleton
from reshape.surfnet.skeleton import MIN_BUDGET_MM, onto_supports

LINE_KNOTS = np.array([0.0, 0.0, 1.0, 1.0])


def _plane(o, z) -> tuple[str, dict]:
    z = np.array(z, float) / np.linalg.norm(z)
    x = np.cross(z, [0.3, 0.5, 0.9])
    return "plane", {"O": np.array(o, float), "z": z, "x": x / np.linalg.norm(x)}


def _cylinder(o, z, r) -> tuple[str, dict]:
    kind, f = _plane(o, z)
    return "cylinder", {**f, "R": float(r)}


def _line(p, q) -> Curve:
    return Curve(np.array([p, q], float), np.ones(2), LINE_KNOTS, 1)


def _edge(e, faces, v0, v1, X, shift=(0.0, 0.0, 0.0)) -> EdgeInput:
    c = _line(X[v0], X[v1])
    moved = Curve(c.poles + np.array(shift), c.weights, c.knots, c.p)
    return EdgeInput(e, faces, 0.0, 1.0, v0, v1, c, moved)


def test_a_point_moves_onto_all_its_surfaces_or_as_close_as_the_cap_allows():
    s = [
        _plane([0, 0, 0], [0, 0, 1]),
        _plane([0, 0, 0], [0, 1, 0]),
        _cylinder([0, 0, 0], [0, 1, 0], 5),
    ]
    x = np.array([[5.01, 0.008, -0.006]])
    y = onto_supports(x, s, cap_mm=0.05)
    assert max(abs(float(primitive_distance(*q, y)[0])) for q in s) < 2.1e-5
    assert np.linalg.norm(y - x) < 0.02
    near = onto_supports(x, s, cap_mm=0.004)
    assert np.linalg.norm(near - x) <= 0.004


def test_tangent_surfaces_move_a_point_by_the_misfit_and_not_to_a_far_branch():
    """A cylinder 0.01 mm short of its tangent plane: the exact intersection is sqrt(2 R d) =
    0.32 mm away on either side; the least move that is close enough stays near the point."""
    s = [_plane([0, 0, 0], [0, 0, 1]), _cylinder([0, 0, 4.99], [0, 1, 0], 5.0)]
    y = np.linspace(0, 10, 21)
    X = np.c_[np.full(21, 1e-3) * np.cos(y), y, np.zeros(21)]
    Q = onto_supports(X, s, cap_mm=0.025)
    assert np.linalg.norm(Q - X, axis=1).max() < 0.025
    assert np.linalg.norm(np.diff(Q, axis=0) - np.diff(X, axis=0), axis=1).max() < 5e-3


def test_edges_end_on_their_vertices_and_lie_on_their_analytic_faces():
    X = np.array([[0.0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]])
    edges = {0: _edge(0, (0, 1), 0, 1, X, (0, 0.004, 0.003)),
             1: _edge(1, (0, 2), 0, 2, X, (0.002, 0, 0)),
             2: _edge(2, (1, 2), 0, 3, X)}  # fmt: skip
    planes = {0: _plane([0, 0, 0.001], [0, 0, 1]), 1: _plane([0, 0.002, 0], [0, 1, 0])}
    faces = {0: {0, 1, 2}, 1: {0, 1}, 2: {0, 2}, 3: {1, 2}}
    sk = build_skeleton(edges, X, faces, planes, Clearance(edges, X), budget_mm=0.0125,
                        cap_mm=0.025, fit_tol_mm=1e-4)  # fmt: skip
    t = np.linspace(0, 1, 101)
    for e, s in sk.edges.items():
        C = sk.points(e, t)
        assert np.array_equal(C[0], sk.vertices[s.v0])
        assert np.array_equal(C[-1], sk.vertices[s.v1])
        for k in set(s.faces) & set(planes):
            assert np.abs(primitive_distance(*planes[k], C)).max() < 1.5e-4
    assert max(sk.discrepancy().values()) < 1.5e-4
    assert sk.vertex_moved_mm.max() < 0.003


def test_a_free_edge_without_a_shift_keeps_the_predicted_curve():
    X = np.array([[0.0, 0, 0], [10, 0, 0]])
    edges = {0: _edge(0, (0, 1), 0, 1, X)}
    sk = build_skeleton(edges, X, {0: {0, 1}, 1: {0, 1}}, {}, Clearance(edges, X),
                        budget_mm=0.0125, cap_mm=0.025, fit_tol_mm=1e-4)  # fmt: skip
    assert sk.edges[0].curve is edges[0].predicted
    assert sk.edges[0].moved_mm == 0.0


def test_the_budget_follows_the_gap_of_a_cusp_and_ignores_a_corner():
    """Edges that leave a vertex tangentially part with r^2; at a corner of 30 degrees the angle
    tells them apart and the constant holds."""
    X = np.array([[0.0, 0, 0], [10, 0, 0], [10, 2.5, 0], [10, 10 * np.tan(np.radians(30)), 0]])
    cusp = Curve(np.array([X[0], [5, 0, 0], X[2]]), np.ones(3), np.r_[[0.0] * 3, [1.0] * 3], 2)
    edges = {0: _edge(0, (0, 1), 0, 1, X), 1: EdgeInput(1, (0, 2), 0.0, 1.0, 0, 2, cusp, cusp),
             2: _edge(2, (3, 1), 0, 3, X)}  # fmt: skip
    c = Clearance(edges, X)
    x = np.array([0.01, 0.1, 1.0, 5.0])
    gap = 2.5 * (x / 10) ** 2  # height of the parabola above edge 0
    assert c.gap(0, x / 10) == pytest.approx(gap, rel=0.05, abs=2e-7)
    b = c.budget(0, x / 10, 0.0125)
    assert b == pytest.approx(np.clip(0.2 * gap, MIN_BUDGET_MM, 0.0125), rel=0.05)
    alone = Clearance({0: edges[0], 2: edges[2]}, X)
    assert np.all(alone.budget(0, x / 10, 0.0125) == 0.0125)


def test_a_short_edge_is_not_distorted_by_the_moves_of_its_ends():
    """Vertices of an edge of 0.05 mm whose faces ask for opposite moves of 0.01 mm."""
    X = np.array([[0.0, 0, 0], [0.05, 0, 0]])
    edges = {0: _edge(0, (2, 3), 0, 1, X)}
    planes = {0: _plane([-0.01, 0, 0], [1, 0, 0]), 1: _plane([0.06, 0, 0], [1, 0, 0])}
    sk = build_skeleton(edges, X, {0: {0, 2, 3}, 1: {1, 2, 3}}, planes, Clearance(edges, X),
                        budget_mm=0.0125, cap_mm=0.025, fit_tol_mm=1e-4)  # fmt: skip
    assert np.linalg.norm(sk.vertices[1] - sk.vertices[0]) == pytest.approx(0.05, rel=0.05)
    assert sk.discrepancy()[0] > 0.005  # reported, not hidden
