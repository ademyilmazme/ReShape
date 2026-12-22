"""A pole or a closed seam stays the end of its surface when a trimming curve just passes it."""

from types import SimpleNamespace

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.morph.solve import pole_ties
from reshape.morph.transfer import TIED_OVERSHOOT, _covering


def _tip(closed: bool = False) -> Patch:
    """A bicubic sheet whose side v = 0 is one point (or a tube closed in u)."""
    u, v = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4), indexing="ij")
    P = np.stack([5 * v, 2 * v * u, v * u * u], axis=2)
    if closed:
        P = np.stack([5 * v, np.sin(2 * np.pi * u), np.cos(2 * np.pi * u)], axis=2)
        P[-1] = P[0]
    k = np.r_[np.zeros(4), np.ones(4)]
    return Patch(P, np.ones(P.shape[:2]), k, k, 3, 3)


def _cover(patch, *extent):
    model = SimpleNamespace(patches=[patch], periods=[(False, False)])
    return _covering(model, 0, SimpleNamespace(extent=lambda k: np.array(extent)))


@pytest.mark.parametrize(("closed", "extent"), [
    (False, (0.0, 1.0, -1e-6, 1.0)),  # below the pole at v = 0
    (True, (-1e-6, 1.0 + 1e-6, 0.0, 1.0)),  # past the seam on both sides
])  # fmt: skip
def test_a_rounding_error_past_a_tied_end_keeps_its_points_together(closed, extent):
    patch = _tip(closed)
    n = pole_ties(patch).max()
    assert n < patch.n_poles - 1
    out = _cover(patch, *extent)
    assert pole_ties(out).max() == n
    assert out.u_range == patch.u_range
    assert out.v_range == patch.v_range


def test_other_ends_and_longer_overshoots_are_still_covered():
    patch = _tip()
    assert _cover(patch, -1e-6, 1.0, 0.0, 1.0).u_range[0] == -1e-6  # no pole there
    assert _cover(patch, 0.0, 1.0, 0.0, 1.0 + 1e-6).v_range[1] == 1.0 + 1e-6
    far = -2.0 * TIED_OVERSHOOT
    assert _cover(patch, 0.0, 1.0, far, 1.0).v_range[0] == far
