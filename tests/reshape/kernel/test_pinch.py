"""Corners that touch at a point only, and the fillets that must not reach them."""

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods

from reshape.kernel.arrangement_blends import _edge_points as points
from reshape.kernel.arrangement_blends import _fillet
from reshape.kernel.pinch import fillet_meets_pinch, pinched_vertices


def _touching_pockets():
    """A block with a pocket from above and one from below that meet in the point (10, 10, 5)."""
    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 20, 10).Shape()
    s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeBox(gp_Pnt(4, 4, 5), gp_Pnt(10, 10, 12)).Shape()).Shape()
    return BRepAlgoAPI_Cut(
        s, BRepPrimAPI_MakeBox(gp_Pnt(10, 10, -2), gp_Pnt(16, 16, 5)).Shape()
    ).Shape()


def _vertical_edge(shape, x: float, y: float, z: float):
    """The edge along z through (x, y, z)."""
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        p = points(e, 3)
        if abs(p[:, 0] - x).max() < 1e-6 and abs(p[:, 1] - y).max() < 1e-6 and (
            p[:, 2].min() <= z <= p[:, 2].max()
        ):
            return e
        ex.Next()
    raise AssertionError("no such edge")


def _reaches(shape, edge) -> bool:
    mk = BRepFilletAPI_MakeFillet(shape)
    mk.Add(1.0, edge)
    return fillet_meets_pinch(mk, shape)


def test_two_corners_that_touch_are_found_though_the_solid_is_valid():
    s = _touching_pockets()
    assert BRepCheck_Analyzer(s).IsValid()
    bad = pinched_vertices(s)
    assert bad.Size() == 1
    v = topexp.FirstVertex(_vertical_edge(s, 10, 10, 7)), topexp.LastVertex(
        _vertical_edge(s, 10, 10, 7))  # fmt: skip
    assert sum(bad.Contains(x) for x in v) == 1


def test_a_fillet_that_would_reach_the_point_is_not_tried():
    # without the check this call ends the whole process, not only the test
    s = _touching_pockets()
    e = _vertical_edge(s, 10, 10, 7)
    assert _reaches(s, e)
    assert _fillet(s, [(1.0, e)]) is None
    other = _vertical_edge(s, 4, 4, 7)  # another corner of the same pocket
    assert not _reaches(s, other)
    assert _fillet(s, [(1.0, other)]) is not None


@pytest.mark.parametrize("make", [
    lambda: BRepPrimAPI_MakeBox(10, 10, 10).Shape(),
    lambda: BRepPrimAPI_MakeCylinder(5, 10).Shape(),
    lambda: BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(20, 20, 10).Shape(),
                            BRepPrimAPI_MakeBox(gp_Pnt(4, 4, 5), 6, 6, 7).Shape()).Shape(),
])  # fmt: skip
def test_ordinary_solids_have_none(make):
    assert pinched_vertices(make()).Size() == 0
