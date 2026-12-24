"""Doubled edges are shared only within what they state themselves, whatever another edge states."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shell

from reshape.kernel import ShapeHandle, analyzer_report
from reshape.kernel.preflight import join_open_edges, open_edges

STATED = 0.051  # mm, at the doubled edges
FLOOR = 12.0  # height of the pocket's floor


def _ends(edge) -> tuple:
    return topexp.FirstVertex(edge), topexp.LastVertex(edge)


def _heights(handle: ShapeHandle, e: int) -> np.ndarray:
    edge = handle.index.edge(handle.index.edges[e])
    return np.array([BRep_Tool.Pnt(v).Z() for v in _ends(edge)])


def _state(handle: ShapeHandle, e: int, tol: float) -> None:
    edge = handle.index.edge(handle.index.edges[e])
    BRep_Builder().UpdateEdge(edge, tol)
    for v in _ends(edge):
        BRep_Builder().UpdateVertex(v, tol)


def _block_with_a_loose_floor(gap: float) -> ShapeHandle:
    """A block whose pocket has its floor stored as a face of its own, ``gap`` above its walls.
    The doubled edges state ``STATED``; one edge at the bottom of the block states 0.1 mm."""
    pocket = BRepPrimAPI_MakeBox(gp_Pnt(10, 8, FLOOR), 20.0, 14.0, 20.0).Shape()
    block = BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape(), pocket).Shape()
    solid = ShapeHandle.from_shape(BRepBuilderAPI_Copy(block).Shape(), "block")
    up = gp_Trsf()
    up.SetTranslation(gp_Vec(0.0, 0.0, gap))
    shell = TopoDS_Shell()
    BRep_Builder().MakeShell(shell)
    for k, name in enumerate(solid.index.faces):
        face = solid.index.face(name)
        z = [_heights(solid, e) for e, faces in enumerate(solid.index.edge_faces) if k in faces]
        if np.allclose(z, FLOOR):
            own = BRepBuilderAPI_Copy(face).Shape()
            face = BRepBuilderAPI_Transform(own, up, True).Shape()
        BRep_Builder().Add(shell, face)
    handle = ShapeHandle.from_shape(shell, "loose floor")
    for e in open_edges(handle):
        _state(handle, e, STATED)
    bottom = [e for e in range(len(handle.index.edges)) if np.allclose(_heights(handle, e), 0.0)]
    _state(handle, bottom[0], 0.1)
    return handle


def _stated_at_the_floor(handle: ShapeHandle) -> float:
    """Largest tolerance of an edge round the floor, or of its ends."""
    edges = [handle.index.edge(name) for e, name in enumerate(handle.index.edges)
             if np.allclose(_heights(handle, e), FLOOR, atol=0.1)]  # fmt: skip
    return max(BRep_Tool.Tolerance(x) for edge in edges for x in (edge, *_ends(edge)))


def test_a_loose_edge_elsewhere_does_not_hide_a_raised_joint():
    """0.05 mm apart: sharing the edges takes their ends from 0.051 to 0.076 mm. It was done
    without a word, because the largest tolerance of the whole part (0.1 mm) stayed the same.
    With the floor in its place nothing is raised, and the edges are still shared."""
    given = _block_with_a_loose_floor(0.05)
    assert len(open_edges(given)) == 8
    joined, report = join_open_edges(given)
    assert _stated_at_the_floor(joined) <= STATED * (1 + 1e-9)
    assert joined is given
    assert report["joined"] == []
    assert report["note"]

    joined, report = join_open_edges(_block_with_a_loose_floor(0.0))
    assert len(report["joined"]) == 4
    assert open_edges(joined) == []
    assert analyzer_report(joined).valid
    assert _stated_at_the_floor(joined) <= STATED * (1 + 1e-9)
