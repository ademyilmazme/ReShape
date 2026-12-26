"""Wires of edges much shorter than the tolerance of their vertices."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.gp import gp_Pnt

from reshape.kernel.facets import Facets
from reshape.kernel.wires import closed_wire

SMALL = 0.004 * np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
LOOSE = 0.06  # mm: the distance of a surface beside these corners


def _loose(vertex):
    BRep_Builder().UpdateVertex(vertex, LOOSE)
    return vertex


def _ring():
    """The four edges of ``SMALL``, whose vertices all have the tolerance ``LOOSE``."""
    v = [_loose(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex()) for p in SMALL.tolist()]
    return v, [BRepBuilderAPI_MakeEdge(v[i], v[(i + 1) % 4]).Edge() for i in range(4)]


def _places(vertices) -> np.ndarray:
    return np.array([BRep_Tool.Pnt(v).Coord() for v in vertices])


def test_edges_that_share_their_vertices_make_a_wire_and_move_nothing():
    v, edges = _ring()
    wire = closed_wire(edges)
    assert wire is not None
    assert wire.Closed()
    assert wire.NbChildren() == 4
    assert np.array_equal(_places(v), SMALL)


def test_the_kernels_own_way_moves_vertices_that_are_closer_than_their_tolerance():
    """Why this module is there; when this fails, the kernel has changed."""
    v, edges = _ring()
    maker = BRepBuilderAPI_MakeWire()
    for e in edges:
        maker.Add(e)
    assert np.abs(_places(v) - SMALL).max() > 1e-3


def test_edges_that_do_not_follow_one_another_are_no_wire():
    _v, edges = _ring()
    assert closed_wire([]) is None
    assert closed_wire(edges[:3]) is None  # open
    assert closed_wire([edges[0], edges[2], edges[1], edges[3]]) is None
    assert closed_wire([e.Reversed() for e in edges]) is None
    assert closed_wire([e.Reversed() for e in reversed(edges)]) is not None


@pytest.mark.parametrize("corners", [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (0, 1, 2, 3)])
def test_facets_beside_loose_corners_keep_their_edges(corners):
    """Both triangles of a square of 0.004 mm: the surface beside it made some vertices loose."""
    facets = Facets(SMALL)
    for v in corners:
        _loose(facets.vertex(v))
    faces = facets.faces(0, 1, 2) + facets.faces(0, 2, 3)
    assert len(faces) == 2
    assert np.array_equal(_places(facets.vtx[i] for i in range(4)), SMALL)
    assert len(facets.edges) == 5
