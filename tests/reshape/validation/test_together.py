"""``validation.together``: many pairs of faces subdivided at once say what each one says alone."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf

from reshape.kernel import ShapeHandle
from reshape.kernel.checks import face_vertices
from reshape.validation.hullcells import _Cells
from reshape.validation.hullsep import CLEAR, HullSeparation
from reshape.validation.together import told_apart

CM = 1e-3


def _sheet(z, *, bend=0.0, u=(0.0, 1.0), degree=2):
    """One cell ``x, y`` in ``u`` x ``u`` at the height ``z + bend x^2``."""
    n = degree + 1
    t = np.linspace(0.0, 1.0, n)
    x = u[0] + (u[1] - u[0]) * t
    P = np.ones((1, n, n, 4))
    P[0, ..., 0], P[0, ..., 1] = np.meshgrid(x, x, indexing="ij")
    square = u[0] ** 2 + 2 * u[0] * (u[1] - u[0]) * t
    square[-1] = u[1] ** 2
    P[0, ..., 2] = z + bend * square[:, None]
    return _Cells.of(P, np.array([[0.0, 1.0, 0.0, 1.0]]), np.zeros((1, 2)))


def test_pairs_of_nets_of_several_sizes_each_get_their_own_answer():
    cells = {
        0: _sheet(0.0),
        1: _sheet(0.01, degree=4),
        2: _sheet(5e-4),  # closer than the margin to 0
        3: _sheet(-0.02, bend=0.05),  # through 0 at x = 0.63
        4: _sheet(0.0, u=(3.0, 4.0), degree=4),  # beside all others
    }
    pairs = [(0, 1), (1, 0), (0, 2), (0, 3), (1, 3), (3, 4), (1, 4)]
    got = told_apart(cells, pairs, CM, 5_000)
    assert got.clear.tolist() == [True, True, False, False, False, True, True]
    assert (got.work[~got.clear] > 1_000).all()  # given up within their share ...
    assert (got.work <= 5_000 + 4 * 5_000).all()
    assert (got.work[[0, 5, 6]] < 1_000).all()  # ... the others need a little of it
    # what a pair may spend does not depend on what the others need
    alone = [told_apart(cells, [ij], CM, 5_000) for ij in pairs]
    assert [a.clear[0] for a in alone] == got.clear.tolist()
    assert [a.work[0] for a in alone] == got.work.tolist()


@pytest.fixture(scope="module")
def plate():
    """A plate with a slot of 0.02 mm and a round hole, turned so that the boxes of its faces
    overlap: the walls of the slot are near each other, and so are the unbounded surfaces of faces
    that lie far apart."""
    box = BRepPrimAPI_MakeBox(20.0, 10.0, 2.0).Shape()
    slot = BRepPrimAPI_MakeBox(gp_Pnt(5.0, 2.0, -1.0), 0.02, 6.0, 4.0).Shape()
    ax = gp_Ax2(gp_Pnt(12.0, 5.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    hole = BRepPrimAPI_MakeCylinder(ax, 1.5, 4.0).Shape()
    cut = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(box, slot).Shape(), hole).Shape()
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 2.0, 3.0)), 0.7)
    turned = BRepBuilderAPI_Transform(cut, turn, True).Shape()
    return HullSeparation(ShapeHandle.from_shape(turned, "plate"))


def test_trimmed_faces_of_a_solid_together_and_one_by_one(plate):
    ends = [set(face_vertices(plate.result, k)) for k in range(len(plate.result.index.faces))]
    pairs = [(i, j) for i, j in combinations(range(len(ends)), 2) if not ends[i] & ends[j]]
    assert len(pairs) > 8
    asked, got = plate.told_apart(pairs, CM)
    apart, work = {ij for ij, clear in zip(asked, got.clear, strict=True) if clear}, got.work.sum()
    alone = {p for p in pairs if plate.pair(*p, CM)[0] == CLEAR}
    assert apart == alone == set(pairs)
    assert 0 < work < 8_000 * len(pairs)
    # with a margin wider than the slot its two walls are the only pair left
    asked, got = plate.told_apart(pairs, 0.03)
    left = set(pairs) - {ij for ij, clear in zip(asked, got.clear, strict=True) if clear}
    assert len(left) == 1
    assert {p for p in pairs if plate.pair(*p, 0.03, work_cap=50_000)[0] != CLEAR} == left
