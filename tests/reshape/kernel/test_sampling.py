"""Points on a tessellation: no denser than asked for, whatever the shape of its triangles."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reshape.kernel import sampling


@pytest.mark.parametrize(("tri", "most"), [
    ([[0, 0, 0], [50, 0.02, 0], [50, -0.02, 0]], 110),  # a needle (a full grid: 1326 points)
    ([[50, -0.02, 0], [0, 0, 0], [50, 0.02, 0]], 110),  # its corners in another order
    ([[0, 0, 0], [20, 0, 0], [20, 4, 0]], 120),
    ([[0, 0, 0], [10, 0, 0], [5, 8, 0]], 70),
])  # fmt: skip
def test_a_needle_gets_points_along_it_only(monkeypatch, tri, most):
    tri = np.array(tri, float)
    mesh = SimpleNamespace(vertices=tri, triangles=np.array([[0, 1, 2]]), face_index=np.array([0]))
    monkeypatch.setattr(sampling, "tessellate", lambda *_a: mesh)
    P, faces = sampling.tessellation_points(None, 1.0, 0.1)
    assert len(P) <= most
    assert set(faces.tolist()) == {0}
    inside = np.random.default_rng(1).dirichlet(np.ones(3), 5000) @ tri
    assert cKDTree(P).query(inside)[0].max() < 0.75  # of the spacing 1.0
