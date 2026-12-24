"""Points that go to and fro between surfaces that pass each other, and work that is not done twice
(report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch, feet
from reshape.geometry.primitives import primitive_distance
from reshape.surfnet import skeleton as SK
from reshape.surfnet.settle import FaceUse, FileEdge, Memory, settle

R = 5.0


def _plane(z: float = 0.0) -> tuple[str, dict]:
    return "plane", {"O": np.array([0.0, 0, z]), "z": np.array([0.0, 0, 1]),
                     "x": np.array([1.0, 0, 0])}  # fmt: skip


def _roller(gap: float) -> tuple[str, dict]:
    """A cylinder along y whose lowest line lies ``gap`` above the plane."""
    return "cylinder", {"O": np.array([0.0, 0, R + gap]), "z": np.array([0.0, 1, 0]),
                        "x": np.array([1.0, 0, 0]), "R": R}  # fmt: skip


def _points(x: float, n: int = 7) -> np.ndarray:
    return np.c_[np.full(n, x), np.linspace(0, 6, n), np.zeros(n)]


def test_points_between_surfaces_that_do_not_meet_are_told_apart_from_slow_ones():
    """The roller passes 0.004 mm above the plane. With next to no damping the steps look for a
    common point that does not exist and never get shorter; with enough of it they rest."""
    on = [_plane(), _roller(0.004)]
    with pytest.raises(SK._RestlessError):
        SK._damped(_points(0.01), on, 1e-7)
    X = SK._damped(_points(0.01), on, 1e-1)
    assert np.abs(X - SK._damped(X, on, 1e-1, start=X)).max() < 0.02
    touching = SK._damped(_points(0.3), [_plane(), _roller(0.0)], 1e-3)
    assert np.isfinite(touching).all()


def test_only_the_points_that_are_judged_count():
    """The ends of an edge are placed by its vertices: what they do is no reason to stop. Here
    they lie where a saddle passes 0.004 mm above the plane; between them it dips into it."""
    g = np.linspace(-1.0, 1.0, 4)
    x, y = np.meshgrid(5.0 * g, 5.0 * g, indexing="ij")
    B = np.stack([[1, 3, 3, 1][i] * ((g + 1) / 2) ** i * ((1 - g) / 2) ** (3 - i)
                  for i in range(4)], axis=1)  # fmt: skip
    z = np.linalg.solve(B, np.linalg.solve(B, 0.1 * x**2 + 0.004 - 0.012 * y**2).T).T
    k = np.r_[[0.0] * 4, [1.0] * 4]
    saddle = Patch(np.stack([x, y, z], axis=-1), np.ones((4, 4)), k, k, 3, 3)
    inner = np.c_[np.full(5, 1.7), np.linspace(4.0, 4.9, 5), np.zeros(5)]
    P = np.vstack([_points(0.01, 1), inner, _points(0.01, 1)])

    def on():
        return [_plane(), SK.PatchSupport(saddle, P[:, :2] / 10.0 + 0.5)]

    with pytest.raises(SK._RestlessError):
        SK._damped(P, on(), 1e-7)
    use = on()
    X = SK._damped(P, use, 1e-7, judged=SK.INNER)[1:-1]
    assert np.abs(X[:, 2]).max() < 1e-6
    assert use[1].distance(X, np.arange(1, 6)).max() < 1e-6


@pytest.mark.parametrize("gap", [0.0, 0.004, 0.02])
def test_a_damping_that_rests_is_found_beside_a_near_miss(gap):
    """Whatever the gap, the points end between the surfaces, half of it off each at best, and
    stay near where they started."""
    on = [_plane(), _roller(gap)]
    X0 = _points(0.02)
    X = SK.onto_supports(X0, on, cap_mm=0.05)
    assert np.linalg.norm(X - X0, axis=1).max() <= 0.05
    d = np.array([np.abs(primitive_distance(*s, X)) for s in on]).max(axis=0)
    before = np.array([np.abs(primitive_distance(*s, X0)) for s in on]).max(axis=0)
    assert np.all(d <= np.maximum(0.62 * before, SK.NEAR_MM * 1.05))


def _wavy(n: int = 9) -> Patch:
    x = np.linspace(0.0, 20.0, n)
    P = np.stack([*np.meshgrid(x, x, indexing="ij"), np.zeros((n, n))], axis=-1)
    P[..., 2] = np.sin(P[..., 0] / 3.0) * np.cos(P[..., 1] / 4.0)
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    return Patch(P, np.ones((n, n)), k, k, 3, 3)


def test_a_search_that_knows_the_surface_at_its_start_finds_the_same_feet():
    p, rng = _wavy(), np.random.default_rng(2)
    uv0 = rng.uniform(0.05, 0.95, (200, 2))
    X = p.evaluate(*uv0.T) + rng.normal(0.0, 0.3, (200, 3))
    fresh = feet(p, X, uv0)
    again = feet(p, X, uv0, known=p.derivatives(*uv0.T))
    for a, b in zip(fresh, again, strict=True):
        assert np.array_equal(a, b)


def test_a_support_that_went_astray_starts_again_from_its_first_parameters():
    p, rng = _wavy(), np.random.default_rng(6)
    uv0 = rng.uniform(0.2, 0.8, (40, 2))
    X = p.evaluate(*uv0.T) + 0.05
    s = SK.PatchSupport(p, uv0)
    first = s.distance(X)
    s.distance(X + [6.0, -5.0, 0.0])  # far away: other feet
    assert np.abs(s.uv - uv0).max() > 0.1
    s.restart()
    assert np.array_equal(s.uv, uv0)
    assert np.array_equal(s.distance(X), first)
    some = np.array([3, 17, 21])  # a part of the points keeps its own feet
    assert s.distance(X[some], some) == pytest.approx(first[some], abs=1e-12)


def _sheet(o, a, b) -> Patch:
    o, a, b = (np.array(x, float) for x in (o, a, b))
    k = np.array([0.0, 0, 1, 1])
    return Patch(np.array([[o, o + b], [o + a, o + a + b]]), np.ones((2, 2)), k, k, 1, 1)


def _file_edges(off: float) -> dict[int, FileEdge]:
    """Two edges of 30 mm in a row along x, ``off`` beside the line in which floor and wall
    meet; the second one's trimming curves are out of step as well."""
    floor = _sheet((-5, -20, 0), (70, 0, 0), (0, 40, 0))
    wall = _sheet((-5, 0, -20), (70, 0, 0), (0, 0, 40))
    out = {}
    for e in (0, 1):

        def trim(t, e=e):
            slip = 0.02 * e * np.sin(np.pi * t)
            return np.column_stack([(5 + 30 * (t + e) + slip) / 70, np.full(len(t), 0.5)])

        ends = np.array([[30.0 * e, off, 0], [30.0 * (e + 1), off, 0]])
        c = Curve(ends, np.ones(2), np.array([0.0, 0, 1, 1]), 1)
        out[e] = FileEdge(c, 0.0, 1.0, e, e + 1, (FaceUse(0, floor, trim), FaceUse(1, wall, trim)),
                          0.08)  # fmt: skip
    return out


def test_settling_with_a_memory_gives_what_it_gives_without():
    """The rounds of a conversion settle nearly the same edges again and again."""
    edges = _file_edges(0.03)
    X = np.array([[0.0, 0.03, 0], [30, 0.03, 0], [60, 0.03, 0]])
    tol = dict.fromkeys(range(3), 0.08)
    memory = Memory()
    first = settle(edges, X, tol, memory=memory)
    assert set(first.curves) == {0, 1}
    same = settle(edges, X, tol, memory=memory)
    assert all(same.curves[e] is first.curves[e] for e in (0, 1))  # nothing is done twice
    held = settle(edges, X, tol, fixed=(1,), memory=memory)  # another question, the old memory
    fresh = settle(edges, X, tol, fixed=(1,))
    t = np.linspace(0.0, 1.0, 101)
    assert set(held.curves) == set(fresh.curves)
    assert set(held.trims) == set(fresh.trims)
    for a, b in ((held.curves, fresh.curves), (held.trims, fresh.trims)):
        for key in b:
            assert np.array_equal(a[key].evaluate(t), b[key].evaluate(t))
    assert held.vertices.keys() == fresh.vertices.keys()
