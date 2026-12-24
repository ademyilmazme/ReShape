"""Flat walls beside a coarse round edge (``meshctx.wall_sag``): two triangles hold a freeform
surface at their vertices only, so a wall is asked over its whole area and by its own folds."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.reconstruct import chord_cap, reconstruct

# a block of 40 x 25 x 10 mm with one edge rounded by an ellipse of 12 x 6 mm, as a kernel meshes it
# at an angle of 0.4: vertex 2 i lies on the profile's point i, vertex 2 i + 1 is 10 mm above it
PROFILE = [
    (0.0, 0.0), (40.0, 0.0), (40.0, 19.0), (39.937862, 19.60981), (39.752087, 20.213305),
    (39.259575, 21.07497), (38.587372, 21.824337), (37.42543, 22.713531), (35.396458, 23.724733),
    (33.733032, 24.270966), (31.91193, 24.67223), (28.0, 25.0), (0.0, 25.0),
]  # fmt: skip
TRIANGLES = """
    2-1-0 2-3-1 4-3-2 4-5-3 6-5-4 6-7-5 8-9-7 8-7-6 10-11-9 10-9-8 12-13-11 12-15-13 12-11-10
    14-15-12 16-17-15 16-15-14 18-19-17 18-17-16 20-21-19 20-23-21 20-19-18 22-23-20 24-23-22
    24-25-23 0-25-24 0-1-25 22-2-0 22-0-24 4-20-18 4-22-20 4-2-22 16-4-18 8-6-4 14-4-16 10-8-4
    12-4-14 12-10-4 23-1-3 23-25-1 5-19-21 5-21-23 5-23-3 17-19-5 9-5-7 15-17-5 11-5-9 13-15-5
    13-5-11"""
SAGITTA = 0.10932  # of its longest strip


@pytest.fixture(scope="module")
def block():
    V = np.array([(*p, z) for p in PROFILE for z in (0.0, 10.0)])
    return V, np.array([[int(i) for i in t.split("-")] for t in TRIANGLES.split()])


def test_the_two_sides_beside_the_round_are_walls(block):
    V, T = block
    sag = MeshCtx(build_edge_table(V, T), chord_cap(SAGITTA)).wall_sag()
    for axis, at, own in ((0, 40.0, 0.0207), (1, 25.0, 0.1094)):
        side = np.isclose(V[T][:, :, axis], at).all(axis=1)
        assert side.sum() == 2
        assert sag[side] == pytest.approx(own, abs=1e-3)  # by the strip beside it
        sag[side] = np.inf
    assert np.isinf(sag).all()  # and nothing else


def test_no_surface_bulges_out_of_a_flat_wall(block):
    """One B-spline took the round and both walls, 0.02 mm off the centroids and the middles of
    the edges and 0.33 mm out of the longer wall between them."""
    V, T = block
    _handle, info, _ = reconstruct(V, T, fit_tol_mm=0.05, sew_tol_mm=0.01,
                                   facet_cap_mm=chord_cap(SAGITTA))  # fmt: skip
    built = info["analytic_build"]
    off = max(built["mesh_distance_mm"], built["distance_of_mesh_mm"])
    assert off < SAGITTA + 0.05  # the facets' own error and the fit's
