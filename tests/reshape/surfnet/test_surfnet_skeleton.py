"""Authoritative vertices, edges and budgets of a surface network (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch, greville
from reshape.geometry.primitives import primitive_distance, primitive_project
from reshape.surfnet import Clearance, EdgeInput, build_skeleton
from reshape.surfnet.clearance import MIN_BUDGET_MM
from reshape.surfnet.skeleton import FADE_MM, PatchSupport, _solve_edge, onto_supports

LINE_KNOTS = np.array([0.0, 0.0, 1.0, 1.0])


def _plane(o, z) -> tuple[str, dict]:
    z = np.array(z, float) / np.linalg.norm(z)
    x = np.cross(z, [0.3, 0.5, 0.9])
    return "plane", {"O": np.array(o, float), "z": z, "x": x / np.linalg.norm(x)}


def _cylinder(o, z, r) -> tuple[str, dict]:
    kind, f = _plane(o, z)
    return "cylinder", {**f, "R": float(r)}


def _sheet_of(support) -> Patch:
    """0.1 x 0.1 mm of a plane or cylinder around its point nearest to the origin, as a spline."""
    kind, f = support
    c = primitive_project(kind, f, np.zeros((1, 3)))[0]
    way = c / np.linalg.norm(c)
    a = np.cross(way, [0.3, 0.5, 0.9])
    a /= np.linalg.norm(a)
    x = np.linspace(-0.05, 0.05, 6)
    G = c + np.array([[s * a + t * np.cross(way, a) for t in x] for s in x]).reshape(-1, 3)
    P = primitive_project(kind, f, G).reshape(6, 6, 3)
    k = np.r_[[0.0] * 4, 1 / 3, 2 / 3, [1.0] * 4]
    return Patch(P, np.ones((6, 6)), k, k, 3, 3)


def _off(support, X) -> float:
    """The distance of one point from its support."""
    s = support
    d = s.distance(X) if isinstance(s, PatchSupport) else primitive_distance(*s, X)
    return abs(float(d[0]))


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


@pytest.mark.parametrize(("supports", "off"), [
    ([_plane([0, 0, 0.03], [0, 0, 1])], [0.03]),
    ([_cylinder([0, 0, 5.03], [0, 1, 0], 5)], [0.03]),
    ([_plane([0, 0, 0.03], [0, 0, 1]), _plane([0, 0.04, 0], [0, 1, 0])], [0.03, 0.04]),
])  # fmt: skip
@pytest.mark.parametrize("spline", [False, True])
def test_a_point_that_cannot_reach_its_surfaces_goes_as_far_as_the_cap_allows(
    supports, off, spline
):
    """It stayed where it was as soon as the most cautious step was longer than the cap, up to half
    of it farther off than necessary (SimJEB 345: eleven analytic faces were given up for that)."""
    if spline:
        supports = [PatchSupport(_sheet_of(s), np.full((1, 2), 0.5)) for s in supports]
    X = np.zeros((1, 3))
    Y = onto_supports(X, supports, cap_mm=0.01)
    assert np.linalg.norm(Y) == pytest.approx(0.01)
    assert np.linalg.norm(Y) <= 0.01
    left = np.array([_off(s, Y) for s in supports])
    assert np.linalg.norm(left) == pytest.approx(np.linalg.norm(off) - 0.01, abs=2e-5)
    assert np.all(left < off)


def test_a_point_within_the_cap_lies_on_its_surface_whatever_the_others_need():
    X = np.array([[0.0, 0, 0], [1.0, 0, 0.025]])
    Y = onto_supports(X, [_plane([0, 0, 0.03], [0, 0, 1])], cap_mm=0.01)
    assert Y == pytest.approx(np.array([[0.0, 0, 0.01], [1.0, 0, 0.03]]), abs=1e-9)


def test_points_between_faces_that_cross_lie_on_them_exactly():
    """It costs nothing, and at the tip of a narrow face two others pass within 1e-6 mm of each
    other (SimJEB 192)."""
    s = [_plane([0, 0, 0.004], [0.1, 0, 1]), _cylinder([0, 0, 0], [0, 0, 1], 5)]
    a = np.linspace(0, 1, 9)
    X = np.column_stack([5 * np.cos(a), 5 * np.sin(a), -0.5 * np.cos(a)])
    Y = onto_supports(X, s, cap_mm=0.05)
    assert max(float(np.abs(primitive_distance(*q, Y)).max()) for q in s) < 1e-8


def test_a_narrow_corner_lies_closer_to_faces_that_are_nearly_one():
    """Two planes at 0.6 degrees that cross 0.003 mm beside a corner. Where two edges leave it
    only 6e-6 mm apart it is put on both planes; between edges at 45 degrees it needs not move, it
    is within 2e-5 mm of them (SimJEB 345)."""
    planes = {0: _plane([0, 0, 0], [0, 0, 1]), 1: _plane([0, 0, 3e-5], [-0.01, 0, 1])}
    faces = {0: {0, 1, 2}, 1: {0, 2}, 2: {1, 2}}
    off = {}
    for slope in (0.003, 1.0):
        X = np.array([[0.0, 0, 1.5e-5], [0, 10, 0], [10 * slope, 10, 0]])
        edges = {0: _edge(0, (0, 2), 0, 1, X), 1: _edge(1, (1, 2), 0, 2, X)}
        sk = build_skeleton(edges, X, faces, planes, Clearance(edges, X), budget_mm=0.0125,
                            cap_mm=0.025, fit_tol_mm=1e-4)  # fmt: skip
        off[slope] = max(sk.vertex_discrepancy[0].values())
        assert sk.vertex_moved_mm[0] < 0.004
    assert off[0.003] < 2e-7
    assert 1e-6 < off[1.0] < 2.1e-5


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


@pytest.mark.parametrize("length", [32.0, 4.0])
def test_an_edge_stays_within_the_cap_when_its_ends_lie_beside_its_face(length):
    """The ends are 0.03 mm above a plane, the middle as much below it. Brought onto the plane, and
    then moved by what its ends miss, the whole edge was 0.03 mm above it, 0.06 mm from where it
    was predicted (cap: 0.05 mm)."""
    k = np.r_[[0.0] * 4, np.linspace(0, 1, 7)[1:-1], [1.0] * 4]
    x = greville(k, 3)
    c = Curve(np.c_[length * x, 0 * x, 0.03 * np.cos(2.0 * np.pi * x)], np.ones(9), k, 3)
    ends = c.evaluate(np.array([0.0, 1.0]))
    floor = _plane([0, 0, 0], [0, 0, 1])
    edge = EdgeInput(0, (0,), 0.0, 1.0, 0, 1, c, c)
    curve = _solve_edge(edge, ends, {0: floor}, lambda t: 1e-4 + 0 * t, 0.05, 1e-5).curve
    t = np.linspace(0.0, 1.0, 201)
    Q = curve.evaluate(t)
    assert np.abs(Q[[0, -1]] - ends).max() < 1e-12
    assert np.linalg.norm(Q - c.evaluate(t), axis=1).max() <= 0.05
    if length > 2 * FADE_MM:
        far = np.minimum(Q[:, 0], length - Q[:, 0]) > 1.1 * FADE_MM
        assert np.abs(Q[far, 2]).max() < 1e-5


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


def test_what_has_not_changed_is_not_solved_again():
    """The network is solved after every face that is given up. Edges and vertices whose own faces
    are the same as before keep their curves and places."""
    X = np.array([[0.0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [10, 10, 0]])
    edges = {0: _edge(0, (0, 1), 0, 1, X, (0, 0.004, 0.003)),
             1: _edge(1, (0, 2), 0, 2, X, (0.002, 0, 0)),
             2: _edge(2, (0, 3), 1, 4, X, (0.003, 0, 0.001))}  # fmt: skip
    at = {0: ([0, 0, 0.001], [0, 0, 1]), 1: ([0, 0.002, 0], [0, 1, 0]),
          2: ([0.001, 0, 0], [1, 0, 0]), 3: ([10.002, 0, 0], [1, 0, 0])}  # fmt: skip
    planes = {k: _plane(*q) for k, q in at.items()}
    faces = {0: {0, 1, 2}, 1: {0, 1, 3}, 2: {0, 2}, 4: {0, 3}}
    known = {}

    def build(planes, **more):
        return build_skeleton(edges, X, faces, planes, Clearance(edges, X), budget_mm=0.0125,
                              cap_mm=0.025, fit_tol_mm=1e-4, known=known, **more)  # fmt: skip

    some = build(planes, only=[1])
    old = build(planes)
    assert old.edges[1] is some.edges[1]
    moved = planes | {3: _plane([10.003, 0, 0], [1, 0, 0])}
    new = build(moved)
    fresh = build_skeleton(edges, X, faces, moved, Clearance(edges, X), budget_mm=0.0125,
                           cap_mm=0.025, fit_tol_mm=1e-4)  # fmt: skip
    assert new.edges[1] is old.edges[1]  # neither its faces nor its ends know of it
    assert new.edges[0] is not old.edges[0]  # an end moved
    assert new.edges[2] is not old.edges[2]
    assert np.array_equal(new.vertices, fresh.vertices)
    for e in edges:
        assert np.array_equal(new.edges[e].curve.poles, fresh.edges[e].curve.poles)
    given_up = build({k: s for k, s in planes.items() if k != 2})
    assert given_up.edges[1].discrepancy.keys() == {0}


def test_only_edges_in_reach_are_measured():
    """A plate with 300 holes: the gaps are those to all other edges, looked for one by one."""
    rng = np.random.default_rng(3)
    X = np.vstack([rng.uniform(0, 60, (300, 3)) * [1, 1, 0], np.zeros((300, 3))])
    X[300:] = X[:300] + rng.normal(0, 0.4, (300, 3)) * [1, 1, 0]
    edges = {e: _edge(e, (0, e + 1), e, 300 + e, X) for e in range(300)}
    c = Clearance(edges, X)
    t = np.linspace(0, 1, 9)
    seen = 0
    for e in range(0, 300, 7):
        P = c.edges[e].reference.evaluate(t)
        gaps = np.full(len(t), np.inf)
        for q in set(edges) - {e}:
            a, b = X[q], X[300 + q]
            w = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            gaps = np.minimum(gaps, np.linalg.norm(P - a - w[:, None] * (b - a), axis=1))
        assert c.gap(e, t) == pytest.approx(gaps, abs=1e-9)
        near = np.where(gaps <= 0.5, gaps, np.inf)
        assert c.gap(e, t, 0.5) == pytest.approx(near, abs=1e-9)
        assert c.gap(e, t, 0.5) is c.gap(e, t, 0.5)
        seen += np.isfinite(near).sum()
    assert 20 < seen < 300
