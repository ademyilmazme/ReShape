"""Short edges in a chain: holding one end back must not distort the next edge (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.bcurve import Curve
from reshape.surfnet import Clearance, EdgeInput, Skeleton, build_skeleton
from reshape.surfnet.skeleton import FEATURE_SHARE


def _chain(lengths, shifts) -> tuple[np.ndarray, Skeleton]:
    """Edges in a row along x on one face. At every vertex another face, a plane across the row,
    lies ``shift`` mm beside it. Returns the predicted x of the vertices and the skeleton."""
    x = np.r_[0.0, np.cumsum(lengths)]
    X = np.c_[x, 0 * x, 0 * x]
    n = len(lengths)
    edges = {}
    for e in range(n):
        line = Curve(X[e : e + 2], np.ones(2), np.array([0.0, 0.0, 1.0, 1.0]), 1)
        edges[e] = EdgeInput(e, (100, 200 + e), 0.0, 1.0, e, e + 1, line, line)
    across = {v: ("plane", {"O": np.array([x[v] + s, 0.0, 0.0]), "z": np.array([1.0, 0.0, 0.0]),
                            "x": np.array([0.0, 1.0, 0.0])})
              for v, s in enumerate(shifts)}  # fmt: skip
    faces = {v: {v, 100} | {200 + e for e in (v - 1, v) if 0 <= e < n} for v in range(n + 1)}
    sk = build_skeleton(edges, X, faces, across, Clearance(edges, X), budget_mm=0.0125,
                        cap_mm=0.025, fit_tol_mm=1e-4)  # fmt: skip
    return x, sk


def _stretch(x: np.ndarray, sk: Skeleton) -> np.ndarray:
    """Per edge: how far its ends moved apart, as a share of its length."""
    return np.abs(np.diff(sk.vertices[:, 0]) / np.diff(x) - 1.0)


@pytest.mark.parametrize("lengths", [(0.05, 0.02), (0.05, 0.05), (0.05, 0.02, 0.03, 0.2)])
def test_a_vertex_held_back_for_one_edge_does_not_distort_the_next(lengths):
    """All vertices but the first are asked to move by -0.022 mm, which leaves the later edges as
    they are. The second vertex is held back for the first edge, the third moved all the same: the
    edge of 0.02 mm between them ended reversed (0.0020 mm long the other way), the one of 0.05 mm
    44 % shorter. The rule is applied until it holds, and no edge changes. A vertex that is held
    back still goes as far as the shortest edge allows, and what remains is reported."""
    x, sk = _chain(lengths, [0.0] + [-0.022] * len(lengths))
    assert np.diff(sk.vertices[:, 0]).min() > 0.0
    assert _stretch(x, sk).max() < 0.05
    left = 0.022 - 0.5 * FEATURE_SHARE * min(lengths)
    assert max(sk.discrepancy().values()) == pytest.approx(left)


def test_no_edge_of_a_random_chain_stretches_by_more_than_the_share_of_both_its_ends():
    """100 chains of 2 to 5 edges, 0.02 to 2 mm long. The guard went over the edges once, and in 19
    chains an edge changed by more than two shares (4 %), the worst by 30 %. Now 3 % at most."""
    rng = np.random.default_rng(0)
    worst = []
    for _ in range(100):
        n = int(rng.integers(3, 7))
        lengths = 10 ** rng.uniform(-1.7, 0.3, n - 1)
        x, sk = _chain(lengths, np.clip(np.cumsum(rng.normal(0, 0.006, n)), -0.024, 0.024))
        worst.append(_stretch(x, sk).max())
    assert max(worst) <= 2 * FEATURE_SHARE * (1 + 1e-6)
