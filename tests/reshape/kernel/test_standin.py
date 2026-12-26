"""A mesh of the part's own points, assembled on surfaces that only stand in for the part's: what a
large network keeps of the mesh (``build.MANY``), and an ordinary one does not."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

from reshape.kernel import build, tangency
from reshape.kernel.arrangement import edge_gap
from reshape.kernel.build import analytic_solid
from reshape.kernel.queries import area, volume
from reshape.recon.bsurface import PERIODIC, FreeformSurface

HEIGHT = 5.0


@pytest.fixture
def large(monkeypatch) -> None:
    """Every network counts as a large one."""
    monkeypatch.setattr(build, "MANY", 0)


def _prism(outline: np.ndarray, sides: list[int]):
    """A prism over a convex polygon: ``(V, T, labels)``. ``sides``: the region of the side after
    every corner; the regions -2 and -1 of the ends become the last two."""
    n = len(outline)
    V = np.concatenate([np.c_[outline, np.zeros(n)], np.c_[outline, np.full(n, HEIGHT)]])
    T, labels, last = [], [], max(sides)
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j, j + n), (i, j + n, i + n)]
        labels += [sides[i]] * 2
    for i in range(1, n - 1):
        T += [(0, i + 1, i), (n, n + i, n + i + 1)]
        labels += [last + 1, last + 2]
    return V, np.array(T), np.array(labels)


def _planes(outline: np.ndarray, sides: list[int]) -> dict[int, tuple[str, dict]]:
    """The planes of the ends, and of the sides through their first and last corners."""
    n, last = len(outline), max(sides)
    fits = {last + 1: ("plane", {"n": np.array([0.0, 0.0, -1.0]), "d": 0.0}),
            last + 2: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": HEIGHT})}  # fmt: skip
    for r in set(sides):
        at = [i for i in range(n) if sides[i] == r]
        a, b = outline[at[0]], outline[(at[-1] + 1) % n]
        out = np.array([b[1] - a[1], a[0] - b[0], 0.0]) / np.linalg.norm(b - a)
        fits[r] = ("plane", {"n": out, "d": float(out[:2] @ a)})
    return fits


def _exact(sagitta_mm: float = 0.001) -> tangency.Moved:
    moved = tangency.Moved()
    moved.sagitta_mm = sagitta_mm
    return moved


def _volume(V: np.ndarray, T: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0)


@pytest.mark.parametrize("off_mm", [0.0, 0.03])
def test_a_short_border_is_not_turned_round_by_the_surfaces_beside_it(off_mm, large):
    """A chamfer of 0.03 mm between two sides whose planes are 0.03 mm off: they meet it on the
    wrong sides of each other. The corners stay where the mesh has them."""
    outline = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.02, 10.0], [0.0, 9.98]])
    sides = [0, 1, 2, 3, 4]
    V, T, labels = _prism(outline, sides)
    fits = _planes(outline, sides)
    for r in (2, 4):  # (the sides y = 10 and x = 0, into the part)
        fits[r][1]["d"] -= off_mm
    moved = _exact()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    at = {v for v in range(len(V)) if np.linalg.norm(V[v][:2] - [0.0, 10.0]) < 0.1}
    assert (moved.held >= at) == bool(off_mm)
    assert volume(solid) == pytest.approx(_volume(V, T), rel=0.01)


@pytest.mark.parametrize("held", [False, True])
def test_the_border_of_two_planes_whose_corners_are_held_follows_the_mesh(monkeypatch, held, large):
    """A side of 10 mm that bulges by 0.04 mm on a plane: the plane of the end meets it in a
    straight line, within the tolerance; the border of the mesh is an arc. An edge from vertex to
    vertex of the mesh is that arc."""
    x = np.linspace(10.0, 0.0, 41)
    arc = np.c_[x, 6.0 + 0.04 * (1.0 - ((x - 5.0) / 5.0) ** 2)]
    outline = np.concatenate([[[0.0, 0.0], [10.0, 0.0]], arc])
    sides = [0, 1] + [2] * 40 + [3]
    V, T, labels = _prism(outline, sides)
    if held:
        ends = {2, 42, 2 + len(outline), 42 + len(outline)}
        monkeypatch.setattr(build, "held_corners", lambda *_a: ends)
    solid, info = analytic_solid(V, T, labels, _planes(outline, sides), sew_tolerance_mm=0.01,
                                 moved=_exact())  # fmt: skip
    assert solid is not None, info
    end = 60.0 + held * 2.0 / 3.0 * 0.04 * 10.0
    assert area(solid) == pytest.approx(2.0 * end + 32.0 * HEIGHT, abs=0.02)


def _bar(flat: float, r: float, n: int):
    """A bar whose section is two straight sides and two half circles of ``n`` chords each, its
    side one closed B-spline: ``(V, T, labels, fits)``."""
    whole = 2.0 * (flat + np.pi * r)

    def at(s: np.ndarray) -> np.ndarray:
        s = np.mod(s, whole)
        half = s >= 0.5 * whole
        s = s - 0.5 * whole * half
        a = np.maximum(s - flat, 0.0) / r
        q = np.c_[np.minimum(s, flat) - 0.5 * flat + r * np.sin(a), -r * np.cos(a)]
        return np.where(half[:, None], -q, q)

    arc = np.pi * r * np.linspace(0.0, 1.0, 41)
    s = np.unique(np.r_[np.linspace(0.0, flat, 41), flat + arc].round(12))[:-1]
    s = np.r_[s, 0.5 * whole + s]
    ring = make_interp_spline(np.r_[s, whole] / whole, at(np.r_[s, 0.0]), k=3, bc_type="periodic")
    poles = np.stack([np.c_[ring.c, np.full(len(ring.c), h)]
                      for h in np.linspace(-1.0, HEIGHT + 1.0, 4)], axis=1)  # fmt: skip
    ends = np.r_[np.zeros(4), np.ones(4)]
    uv = np.array([[u, v] for u in np.arange(192) / 192 for v in (0.0, 0.3, 0.6, 1.0)])
    bare = FreeformSurface(poles, ring.t, ends, np.zeros((1, 3)), np.zeros((1, 2)), "tube",
                           closure=PERIODIC)  # fmt: skip
    side = FreeformSurface(poles, ring.t, ends, bare.evaluate(*uv.T), uv, "tube", closure=PERIODIC)
    s = np.r_[0.0, flat + np.pi * r * np.arange(n) / n]
    q = at(np.r_[s, 0.5 * whole + s])
    m, i = len(q), np.arange(len(q))
    j = (i + 1) % m
    V = np.r_[np.c_[q, np.zeros(m)], np.c_[q, np.full(m, HEIGHT)], [[0, 0, 0], [0, 0, HEIGHT]]]
    T = np.r_[np.c_[i, j, j + m], np.c_[i, j + m, i + m],
              np.c_[np.full(m, 2 * m), j, i], np.c_[np.full(m, 2 * m + 1), i + m, j + m]]
    fits = {0: ("bspline", {"surface": side}),
            1: ("plane", {"n": np.array([0.0, 0.0, -1.0]), "d": 0.0}),
            2: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": HEIGHT})}  # fmt: skip
    return V, T, np.repeat([0, 1, 2], [2 * m, m, m]), fits


@pytest.mark.parametrize("n", [4, 8])
@pytest.mark.parametrize("many", [False, True])
def test_a_plain_edge_beside_a_long_flat_does_not_swing_out(monkeypatch, many, n):
    """A cubic through the vertices alone, from a side of 20 mm into an arc, is 0.6 mm off. In an
    ordinary network the edge follows both surfaces, in a large one the chords of the mesh."""
    monkeypatch.setattr(build, "MANY", 0 if many else 10**9)
    V, T, labels, fits = _bar(20.0, 2.0, n)
    chord = 2.0 * (1.0 - np.cos(0.5 * np.pi / n))
    moved = _exact(chord)
    moved.network(fits)
    moved.make_plain([2])
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    assert not moved.plain([0, 1])
    assert edge_gap(solid) < (1.1 if many else 0.3) * chord
    assert volume(solid) == pytest.approx((np.pi * 4.0 + 80.0) * HEIGHT, rel=2e-3)
