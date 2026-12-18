"""Pcurve repair on periodic faces (report 29, SimJEB 9): projected (u, v) samples of one edge
are unwrapped along the edge and shifted by whole periods into the parameter box."""

from __future__ import annotations

import numpy as np

from reshape.kernel.pcurves import _into_box

PER = 2.0 * np.pi
BOX = (0.0, PER, 0.0, 1.0)


def test_samples_two_periods_away_are_shifted_into_the_box():
    uv = np.c_[np.linspace(1.0, 1.3, 5) + 2 * PER, np.linspace(0.1, 0.5, 5)]
    out = _into_box(uv, BOX, (PER, None))
    assert np.allclose(out[:, 0], np.linspace(1.0, 1.3, 5)) and np.allclose(out[:, 1], uv[:, 1])


def test_a_projection_that_wraps_mid_edge_is_unwrapped():
    """Near the end of the period a projection may return u + 2 pi for part of the samples."""
    u = np.array([6.20, 6.22, 6.24 - PER, 6.26 - PER, 6.27])  # true pcurve 6.20..6.27
    out = _into_box(np.c_[u, np.full(5, 0.5)], BOX, (PER, None))
    assert np.allclose(out[:, 0], [6.20, 6.22, 6.24, 6.26, 6.27])


def test_a_non_periodic_direction_is_clipped():
    uv = np.array([[-0.1, 0.5], [0.5, 1.2]])
    out = _into_box(uv, BOX, (None, None))
    assert np.allclose(out, [[0.0, 0.5], [0.5, 1.0]])
