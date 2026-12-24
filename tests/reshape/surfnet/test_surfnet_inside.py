"""A face is looked at also between its edges and its nodes (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bspline import Patch, greville
from reshape.surfnet import Data, Trace, conform
from reshape.surfnet.inside import cell_centres

T = np.linspace(0.0, 1.0, 21)
NO_DATA = Data(np.zeros((0, 2)), np.zeros((0, 3)), 0.05)
SIDES = [np.c_[T, 0 * T], np.c_[0 * T + 1, T], np.c_[T, 0 * T + 1], np.c_[0 * T, T]]


def _sheet(n: int = 9) -> Patch:
    """A flat cubic sheet of 20 x 20 mm with ``n x n`` poles, (n - 3)^2 cells."""
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    x, y = np.meshgrid(20 * greville(k, 3), 20 * greville(k, 3), indexing="ij")
    return Patch(np.stack([x, y, 0 * x], axis=-1), np.ones((n, n)), k, k, 3, 3)


def _square(lo: float, hi: float) -> np.ndarray:
    return np.array([(lo, lo), (hi, lo), (hi, hi), (lo, hi), (lo, lo)])


@pytest.mark.parametrize("turn", [1, -1])
def test_there_is_one_place_per_cell_and_none_in_a_hole(turn):
    """Cells of a sixth: those with their middle in the hole from 0.3 to 0.7 are left out, whichever
    way its edge runs."""
    p = _sheet()
    assert len(cell_centres(p, SIDES)) == 36
    uv = cell_centres(p, [*SIDES, _square(0.3, 0.7)[::turn]])
    hole = np.all((uv > 0.3) & (uv < 0.7), axis=1)
    assert len(uv) == 32
    assert not hole.any()
    assert np.array_equal(np.unique(uv[:, 0]), np.unique(uv[:, 1]))


@pytest.mark.parametrize("n", [4, 9])
def test_a_row_through_the_gap_between_two_curves_is_left_out(n):
    """The edge of a hole begins and ends at the height of a row of cells, 2e-9 apart: the row gets
    into the hole without crossing it, and its cells in the hole counted as inside, those behind it
    as outside."""
    p = _sheet(n)
    rows = np.unique(cell_centres(p, SIDES)[:, 1])
    h = rows[(rows > 0.3) & (rows < 0.7)][0]
    hole = np.vstack([(0.3, h - 1e-9), _square(0.3, 0.7)[[0, 1, 2, 3]], (0.3, h + 1e-9)])
    uv = cell_centres(p, [*SIDES, hole])
    assert uv.shape[1] == 2
    assert not np.all((uv > 0.3) & (uv < 0.7), axis=1).any()
    assert np.array_equal(np.unique(uv[:, 1]), rows[rows != h])


def test_nothing_is_said_about_a_face_whose_curves_do_not_close():
    """A cylinder without its seam: the two circles do not tell which side of them is inside."""
    assert cell_centres(_sheet(), [SIDES[0], SIDES[2]]).shape == (0, 2)


def test_a_curve_that_jumps_over_a_seam_does_not_close():
    """A tube with wavy ends whose edges begin off its seam, as Mode 1 gives it: every place between
    the crests of a wave counted as inside, all of them off the face, and none between the ends."""
    u = (0.3 + np.linspace(0.0, 1.0, 129)) % 1.0
    ends = [np.c_[u, v + 0.12 * np.sin(2 * np.pi * u)] for v in (0.2, 0.8)]
    assert np.allclose(ends[0][0], ends[0][-1])
    assert len(cell_centres(_sheet(), ends)) == 0


def test_a_face_that_turns_over_between_its_edges_is_seen():
    """Two rows of poles change places in the middle of a sheet without nodes. All its edges stay
    where they are, and it was called within its budgets and unfolded."""
    p = _sheet()
    P = p.poles.copy()
    P[[4, 5], 3:6] = P[[5, 4], 3:6]
    edges = [Trace(e, uv, p.evaluate(*uv.T), np.full(21, 0.0125), np.arange(21) % 2 == 1)
             for e, uv in enumerate(SIDES)]  # fmt: skip
    assert conform(p, p, edges, NO_DATA).info["folded_before"] == 0.0
    c = conform(p, p.with_poles(P), edges, NO_DATA)
    assert c.info["violation_before"] < 1.0
    assert c.info["turn_before_deg"] == pytest.approx(180.0)
    assert c.info["folded_before"] > 0.0
