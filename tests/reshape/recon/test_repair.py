"""Coordinated network changes (report 36, priorities 2 and 7): a sliver across two faces goes
to the faces that hold it; a face of its own does not."""

from __future__ import annotations

import numpy as np

from reshape.recon.meshgraph import build_edge_table
from reshape.recon.reconstruct import failure_class
from reshape.recon.repair import dissolve

FLOOR = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0})
WALL = ("plane", {"n": np.array([1.0, 0, 0]), "d": 0.0})
TAU = 0.05


def _corner(chamfer: float):
    """A floor and a wall meeting along y, 8 x 6 cells, with a chamfer between them."""
    x = np.r_[np.linspace(8.0, 2.0, 4), chamfer, 0.0, np.zeros(4)]
    z = np.r_[np.zeros(4), 0.0, chamfer, np.linspace(2.0, 8.0, 4)]
    ys = np.linspace(0.0, 6.0, 7)
    V = np.array([(a, y, b) for a, b in zip(x, z, strict=True) for y in ys])
    T, n = [], len(ys)
    for i in range(len(x) - 1):
        for j in range(n - 1):
            a, b = i * n + j, (i + 1) * n + j
            T += [(a, b, b + 1), (a, b + 1, a + 1)]
    T = np.array(T)
    return V, T, np.arange(len(T)) // (2 * (n - 1)), build_edge_table(V, T).tri


def test_a_sliver_across_an_edge_goes_to_the_two_faces_that_hold_it():
    V, T, row, pairs = _corner(0.02)  # floor rows 0-3, the 0.02 mm chamfer row 4, wall rows 5-8
    labels = np.where(row < 3, 0, np.where(row > 5, 1, 2))  # region 2: rows 3 to 5
    out = dissolve(V, T, pairs, labels, {0: FLOOR, 1: WALL}, 2, TAU, 0.01)
    assert out is not None
    assert set(np.unique(out)) == {0, 1}
    assert (out[row == 3] == 0).all()
    assert (out[row == 5] == 1).all()


def test_a_face_its_neighbours_do_not_hold_stays_whole():
    V, T, row, pairs = _corner(0.5)  # a genuine 0.5 mm chamfer
    labels = np.where(row < 4, 0, np.where(row > 4, 1, 2))
    assert dissolve(V, T, pairs, labels, {0: FLOOR, 1: WALL}, 2, TAU, 0.01) is None
    # nor into a region that may not grow
    labels = np.where(row < 3, 0, np.where(row > 4, 1, 2))
    assert dissolve(V, T, pairs, labels, {1: WALL}, 2, TAU, 0.01) is None


def test_a_failure_is_incompatible_only_when_proven():
    assert failure_class("KernelError: Standard_Failure") == "numerical"
    assert failure_class("face of region 3: area is not the region's") == "unresolved"
    assert failure_class("KernelError: Standard_Failure", proven=True) == "incompatible"
