"""How far the trimming curves of two shapes with the same faces are apart (report 37, S4-G)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Vec2d

from reshape.kernel import ShapeHandle
from reshape.kernel.facegeom import surface_deviation, trim_deviation


def test_a_moved_trimming_curve_is_seen_where_the_surfaces_agree():
    a = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "box")
    b = ShapeHandle.from_shape(BRepBuilderAPI_Copy(a.shape).Shape(), "copy")
    assert not trim_deviation(a, b).any()
    ix = b.index
    f = sorted(set(ix.edge_faces[3]))[0]
    edge, face = ix.edge(ix.edges[3]), ix.face(ix.faces[f])
    curve, _, _ = BRep_Tool.CurveOnSurface(edge, face)
    curve.Translate(gp_Vec2d(3e-3, 4e-3))
    BRep_Builder().UpdateEdge(edge, curve, face, 0.01)
    dev = trim_deviation(a, b)
    assert dev[f] == pytest.approx(5e-3)
    assert np.count_nonzero(dev) == 1
    assert max(d for d, _ in surface_deviation(a, b)) == 0.0


def test_edges_are_compared_through_the_edge_map():
    a = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "box")
    same = tuple(range(len(a.index.edges)))
    assert not trim_deviation(a, a, same).any()
