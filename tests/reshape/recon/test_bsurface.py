"""Closest points and distances of a freeform surface (``recon.bsurface``)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon.bsurface import FreeformSurface


def _plane(size: float = 10.0) -> FreeformSurface:
    """The square ``[0, size]^2`` in z = 0 as a clamped bicubic B-spline (4 x 4 poles)."""
    knots = np.r_[np.zeros(4), np.ones(4)]
    g = np.linspace(0.0, size, 4)
    poles = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((4, 4))], axis=-1)
    s = np.linspace(0.0, 1.0, 11)
    uv = np.stack(np.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2)
    return FreeformSurface(poles, knots, knots, np.c_[uv * size, np.zeros(len(uv))], uv, "pca")


def test_a_point_beside_the_edge_is_at_its_distance_from_the_edge_not_from_the_plane():
    surf = _plane()
    X = np.array([[5.0, 5.0, 2.0], [12.0, 5.0, 3.0], [12.0, 5.0, -3.0], [-4.0, -3.0, 0.0]])
    uv, d = surf.closest(X)
    # inside: the normal distance; beside the edge: the distance to the nearest edge point
    # (the foot is held on the domain boundary), signed by the side of the surface's normal
    assert d[0] == pytest.approx(2.0, abs=1e-9)
    assert d[1] == pytest.approx(np.hypot(2.0, 3.0), abs=1e-9)
    assert d[2] == pytest.approx(-np.hypot(2.0, 3.0), abs=1e-9)
    assert abs(d[3]) == pytest.approx(5.0, abs=1e-9)  # beside the corner, in the plane
    assert uv[1, 0] == pytest.approx(1.0)
    assert np.abs(surf.distance(X)) == pytest.approx(np.abs(d))
