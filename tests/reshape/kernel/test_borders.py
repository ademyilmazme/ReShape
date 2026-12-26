"""Borders of mesh regions: one pass over the mesh, whatever its number of regions."""

import numpy as np
import pytest

from reshape.kernel.borders import (
    border_segments,
    held_corners,
    needed,
    region_borders,
    region_triangles,
    sharp_corners,
)


def _grid(n: int):
    q = np.arange(n * n).reshape(n, n)
    a, b, c, d = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()
    return np.stack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 1).reshape(-1, 3)


def test_two_halves_of_a_grid_share_their_middle_line():
    n = 5
    T = _grid(n)
    labels = (np.arange(len(T)) >= len(T) // 2).astype(int)
    borders, twice = region_borders(T, labels)
    assert sorted(borders) == [0, 1]
    assert not twice
    for r in (0, 1):
        (loop,) = borders[r]
        assert len(loop) == 2 * (n - 1) + (n - 1)  # both long sides, the two half sides
        inner = [chain for chain, nb in border_segments(loop) if nb == 1 - r]
        assert [sorted(c) for c in inner] == [list(range(10, 15))]
        assert {nb for _, nb in border_segments(loop)} == {-1, 1 - r}


def test_a_closed_surface_with_one_label_has_no_border():
    T = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    assert region_borders(T, np.zeros(4, int)) == ({}, set())
    assert region_borders(np.zeros((0, 3), int), np.zeros(0, int)) == ({}, set())


def test_a_patch_inside_another_region_leaves_a_hole_in_it():
    n = 6
    T = _grid(n)
    labels = np.zeros(len(T), int)
    k = 2 * (2 * (n - 1) + 2)  # one square of the middle
    labels[k : k + 2] = 1
    borders, twice = region_borders(T, labels)
    assert not twice
    assert sorted(len(x) for x in borders[0]) == [4, 4 * (n - 1)]
    (hole,) = borders[1]
    ((chain, nb),) = border_segments(hole)
    assert nb == 0
    assert chain[0] == chain[-1]
    assert len(chain) == 5


def _square(n: int, i: int, j: int) -> list[int]:
    k = 2 * (i * (n - 1) + j)
    return [k, k + 1]


def test_a_hole_that_touches_the_outer_border_in_one_vertex_keeps_both():
    """Half-edges, not vertices, are followed: the vertex on both borders is left by two of them,
    and the second must not take the place of the first."""
    n = 6
    T = _grid(n)
    labels = np.zeros(len(T), int)
    k = _square(n, 0, 2)  # of a square on the side, the triangle with one corner there
    side = [t for t in k if (T[t] < n).sum() == 1]
    labels[side] = 1
    borders, twice = region_borders(T, labels)
    assert len(twice) == 1
    (v,) = twice
    assert v < n
    assert sorted(len(x) for x in borders[0]) == [3, 4 * (n - 1)]
    assert [len(x) for x in borders[1]] == [3]
    # both loops are cut at the vertex they share: the edges round it end there
    for loop in borders[0]:
        chains = [chain for chain, _ in border_segments(loop, twice)]
        assert any(v in (c[0], c[-1]) for c in chains)
        assert not any(v in c[1:-1] for c in chains)


def test_two_squares_that_meet_in_a_vertex_have_two_loops():
    n = 6
    T = _grid(n)
    labels = np.zeros(len(T), int)
    labels[_square(n, 1, 1) + _square(n, 2, 2)] = 1
    borders, twice = region_borders(T, labels)
    assert [len(x) for x in borders[1]] == [4, 4]
    assert len(twice) == 1


@pytest.mark.parametrize("seed", range(12))
def test_every_border_half_edge_is_in_one_simple_loop(seed):
    rng = np.random.default_rng(seed)
    T = _grid(9)
    labels = rng.integers(0, 2 + seed % 5, len(T))
    borders, twice = region_borders(T, labels)
    want: dict[tuple[int, int], int] = {}
    for t, r in zip(T.tolist(), labels.tolist(), strict=True):
        for a, b in zip(t, t[1:] + t[:1], strict=True):
            want[a, b] = r
    border = {e for e, r in want.items() if want.get(e[::-1]) != r}
    seen = []
    for r, loops in borders.items():
        for loop in loops:
            at = [h[0] for h in loop]
            assert len(set(at)) == len(at)  # no vertex twice
            for (a, b, nb), after in zip(loop, loop[1:] + loop[:1], strict=True):
                assert want[a, b] == r
                assert nb == want.get((b, a), -1)
                assert after[0] == b  # closed, along the mesh
                seen.append((a, b))
    assert len(seen) == len(set(seen)) == len(border)
    count = {r: [h[0] for loop in loops for h in loop] for r, loops in borders.items()}
    assert twice == {v for at in count.values() for v in at if at.count(v) > 1}


def _loop(xy, neighbour):
    """The border of region 0 along the points ``xy``, and the vertices."""
    n = len(xy)
    V = np.c_[np.asarray(xy, float), np.zeros(n)]
    nb = np.broadcast_to(neighbour, n)
    return V, {0: [[(i, (i + 1) % n, int(nb[i])) for i in range(n)]]}


def _arc(n: int, turn: float, r: float = 5.0) -> list:
    a = np.radians(turn) * np.arange(n + 1) / n
    return np.c_[r * np.sin(a), r - r * np.cos(a)].tolist()


def test_a_border_is_cut_where_it_turns_a_corner():
    """Along the rim of a fillet and round its end, beside one region (Fusion 116576)."""
    line = [[x, 0.0] for x in np.arange(0.0, 9.0)]
    V, loops = _loop([*line, [8.0, 0.2], [8.0, 5.0], [0.0, 5.0]], [1] * 9 + [2] * 3)
    assert sharp_corners(V, loops) == {8}
    ((chain, nb), *_rest) = border_segments(loops[0][0], sharp_corners(V, loops))
    assert chain[-1] == 8 or chain[0] == 8
    assert {len(c) for c, _ in border_segments(loops[0][0], {8})} == {9, 2, 4}
    assert nb in (1, 2)


@pytest.mark.parametrize("n", [3, 4, 6, 9, 24])
def test_a_coarse_curve_has_no_corners(n):
    """It turns at every vertex, by up to 60 degrees, and the same way."""
    arc = _arc(n, min(60.0 * n, 180.0))
    V, loops = _loop([*arc, [-9.0, 10.0], [-9.0, 0.0]], [1] * n + [2] * 3)
    assert sharp_corners(V, loops) == set()
    assert sharp_corners(V, loops, free={1}) == set()


def test_a_step_is_a_corner_only_beside_a_spline():
    """Two analytic surfaces meet in a smooth curve: a step there is one of the labels."""
    xy = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [4.0, 5.0],
          [0.0, 5.0]]  # fmt: skip
    V, loops = _loop(xy, [1] * 5 + [2] * 3)
    assert sharp_corners(V, loops) == set()
    assert sharp_corners(V, loops, free={1}) == {2, 3}
    assert sharp_corners(V, loops, free={0}) == {2, 3, 6, 7}  # (2 and 3 beside region 2)


def test_the_end_of_a_closed_side_stays_one_edge():
    V, loops = _loop([[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]], 1)
    assert sharp_corners(V, loops, free={1}) == {0, 1, 2, 3}
    assert sharp_corners(V, loops, free={1}, sides={1}) == set()


def test_the_triangles_of_each_region_in_order():
    labels = np.array([4, 2, 4, 9, 2, 4])
    got = region_triangles(labels, [4, 9, 7])
    assert {r: t.tolist() for r, t in got.items()} == {4: [0, 2, 5], 9: [3], 7: []}


def _length(X):
    return np.linalg.norm(np.diff(X, axis=0), axis=1).sum()


def test_a_long_edge_keeps_the_points_its_shape_needs():
    a = np.radians(np.linspace(0.0, 90.0, 901))
    arc = np.c_[10.0 * np.cos(a), 10.0 * np.sin(a), np.zeros(901)]
    line = np.c_[np.zeros(200), np.linspace(10.0, 30.0, 201)[1:], np.zeros(200)]
    X = np.r_[arc, line]
    got = X[needed(X, 1e-3)]
    assert np.array_equal(got[[0, -1]], X[[0, -1]])
    assert 57 <= len(got) < 100  # (90 degrees within 0.001 mm: 56 chords of 1.6 degrees at least)
    step = got[1:] - got[:-1]
    s = np.clip(((X[:, None] - got[:-1]) * step).sum(2) / (step * step).sum(1), 0.0, 1.0)
    assert np.linalg.norm(X[:, None] - got[:-1] - s[..., None] * step, axis=2).min(1).max() <= 1e-3
    assert needed(X, 0.0).all()  # nothing is left out where nothing is allowed


@pytest.mark.parametrize("radius", [1.0, 0.001])
def test_a_closed_edge_keeps_its_shape_round_its_whole_way(radius):
    """Also where it is as small as what is allowed."""
    a = np.linspace(0.0, 2.0 * np.pi, 721)
    X = radius * np.c_[np.cos(a), np.sin(a), np.zeros(721)]
    X[-1] = X[0]
    got = X[needed(X, 1e-3)]
    assert np.array_equal(got[0], got[-1])
    assert 6 <= len(got) < 200
    assert _length(got) == pytest.approx(2.0 * np.pi * radius, rel=2e-3 / radius**0.5)


def test_a_corner_that_would_turn_a_short_border_round_stays_on_the_mesh():
    """Three corners 10 mm and 0.01 mm apart, each moved by some 0.05 mm by its surfaces."""
    V = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.01, 0.0, 0.0], [20.0, 0.0, 0.0]])
    move = np.array([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.02, 0.0, 0.0], [0.0, 0.05, 0.0]])
    placed = {v: V[v] + move[v] for v in range(4)}
    loops = {0: [[([0, 1], 1), ([1, 2], 2), ([2, 3], 3)]], 1: [[([1, 0], 0)]]}
    assert held_corners(V, loops, placed) == {1, 2}
    assert held_corners(V, loops, placed, {2}) == {1}  # (where a corner is given, the other one)
    placed[2] = V[2] + move[1]  # both ends the same way: the border between them is as it was
    assert held_corners(V, loops, placed) == set()
    assert held_corners(V, {0: []}, placed) == set()


def test_a_short_border_whose_ends_move_across_it_is_not_torn():
    """It is 0.02 mm long, and keeps three quarters of that."""
    V = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]])
    loops = {0: [[([0, 1], 1), ([1, 0], 2)]]}
    placed = {0: V[0] + [0.0025, 0.0045, 0.0], 1: V[1] + [-0.0025, -0.0045, 0.0]}
    assert np.linalg.norm((placed[1] - V[1]) - (placed[0] - V[0])) > 0.01
    assert held_corners(V, loops, placed) == set()
    placed[1] = V[1] - [0.009, 0.0, 0.0]
    assert held_corners(V, loops, placed) == {0, 1}


def test_a_corner_that_goes_back_may_hold_the_next_one():
    V = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [5.0, 0.0, 0.0]])
    placed = {0: V[0] - [0.05, 0.0, 0.0], 1: V[1] + [0.04, 0.0, 0.0], 2: V[2] + [0.04, 0.0, 0.0],
              3: V[3]}  # fmt: skip
    loops = {0: [[([0, 1], 1), ([1, 2], 2), ([2, 3], 3)]]}
    assert held_corners(V, loops, placed) == {0, 1, 2}
