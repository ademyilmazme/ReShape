"""Borders of mesh regions: one pass over the mesh, whatever its number of regions."""

import numpy as np

from reshape.kernel.borders import border_loops, border_segments, region_borders


def _grid(n: int):
    q = np.arange(n * n).reshape(n, n)
    a, b, c, d = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()
    return np.stack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 1).reshape(-1, 3)


def test_two_halves_of_a_grid_share_their_middle_line():
    n = 5
    T = _grid(n)
    labels = (np.arange(len(T)) >= len(T) // 2).astype(int)
    borders = region_borders(T, labels)
    assert sorted(borders) == [0, 1]
    for r in (0, 1):
        (loop,) = border_loops(borders[r])
        assert len(loop) == 2 * (n - 1) + (n - 1)  # both long sides, the two half sides
        inner = [chain for chain, nb in border_segments(loop) if nb == 1 - r]
        assert [sorted(c) for c in inner] == [list(range(10, 15))]
        assert {nb for _, nb in border_segments(loop)} == {-1, 1 - r}


def test_a_closed_surface_with_one_label_has_no_border():
    T = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    assert region_borders(T, np.zeros(4, int)) == {}
    assert border_loops({}) == []


def test_a_patch_inside_another_region_leaves_a_hole_in_it():
    n = 6
    T = _grid(n)
    labels = np.zeros(len(T), int)
    k = 2 * (2 * (n - 1) + 2)  # one square of the middle
    labels[k : k + 2] = 1
    borders = region_borders(T, labels)
    assert sorted(len(x) for x in border_loops(borders[0])) == [4, 4 * (n - 1)]
    (hole,) = border_loops(borders[1])
    ((chain, nb),) = border_segments(hole)
    assert nb == 0
    assert chain[0] == chain[-1]
    assert len(chain) == 5
