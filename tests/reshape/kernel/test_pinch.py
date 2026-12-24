"""Corners that touch at a point only, and the fillets that must not reach them."""

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeHalfSpace,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.GeomAbs import GeomAbs_Ellipse
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, analyzer_report
from reshape.kernel.arrangement_blends import _edge_points as points
from reshape.kernel.arrangement_blends import _fillet
from reshape.kernel.guard import LOST, watched
from reshape.kernel.pinch import (
    LOOSE_MM,
    _loosest,
    fillet_ends_process,
    filleted,
    pinched_ids,
    pinched_vertices,
)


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


def _reaches(shape, edge) -> str:
    mk = BRepFilletAPI_MakeFillet(shape)
    mk.Add(1.0, edge)
    return fillet_ends_process(mk, shape)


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


def _block_with_a_short_edge(length: float):
    """A block 10 x 10 x 5 whose front edges are in three parts, the middle one ``length`` long."""
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in [(0, 0), (5, 0), (5 + length, 0), (10, 0), (10, 10), (0, 10)]:
        poly.Add(gp_Pnt(x, y, 0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5)).Shape()


def _front_edge(shape):
    """The first part of the front edge on top."""
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        p = points(e, 3)
        if abs(p[:, 1:] - [0.0, 5.0]).max() < 1e-9 and p[:, 0].max() < 5.0 + 1e-9:
            return e
        ex.Next()
    raise AssertionError("no such edge")


def test_a_fillet_along_an_edge_without_length_is_not_tried():
    # ABC 2238: a Boolean left 1.2e-7 mm between two parts of one line; this ends the process too
    s = _block_with_a_short_edge(1.2e-7)
    assert _reaches(s, _front_edge(s))
    assert _fillet(s, [(1.0, _front_edge(s))]) is None
    longer = _block_with_a_short_edge(0.5)
    assert not _reaches(longer, _front_edge(longer))
    assert _fillet(longer, [(1.0, _front_edge(longer))]) is not None


# -- one vertex, one face, two corners (report 39) ------------------------------------------------


def _pipe(axis: tuple, seam: tuple, start: float, length: float):
    at = gp_Pnt(*(start * x for x in axis))
    return BRepPrimAPI_MakeCylinder(gp_Ax2(at, gp_Dir(*axis), gp_Dir(*seam)), 5.0, length).Shape()


def _branch():
    """Two pipes of the same radius that meet in a T: the outline of the branch touches the seam
    of the main pipe."""
    main = _pipe((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), -20.0, 40.0)
    return BRepAlgoAPI_Fuse(main, _pipe((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.0, 20.0)).Shape()


def _two_pits():
    """A block with two conical pits whose rims touch at the point (10, 10, 10)."""
    s = BRepPrimAPI_MakeBox(20, 20, 10).Shape()
    for x in (6.0, 14.0):
        ax = gp_Ax2(gp_Pnt(x, 10.0, 10.0), gp_Dir(0.0, 0.0, -1.0))
        s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeCone(ax, 4.0, 1.0, 5.0).Shape()).Shape()
    return s


@pytest.mark.parametrize("make", [_branch, _two_pits])
def test_a_face_that_comes_twice_to_a_vertex_is_no_pinch(make):
    """The wires of the face touch there; the faces round the vertex form one ring all the same."""
    s = make()
    assert BRepCheck_Analyzer(s).IsValid()
    assert pinched_vertices(s).Size() >= 1  # by its wires
    assert pinched_ids(ShapeHandle.from_shape(s, "part")) == ()


def test_corners_that_touch_are_found_by_directions_too():
    assert len(pinched_ids(ShapeHandle.from_shape(_touching_pockets(), "part"))) == 1


# -- fillets and tangent faces (report 39) --------------------------------------------------------


def _ellipses(shape) -> list:
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve

    out, ex = [], TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        if BRepAdaptor_Curve(e).GetType() == GeomAbs_Ellipse and not any(e.IsSame(x) for x in out):
            out.append(e)
        ex.Next()
    return out


def _elbow():
    """Two pipes of the same radius that meet in a mitre: one ellipse, whose two sides are tangent
    above and below."""
    mitre = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(1, -1, 0)), -99, 99, -99, 99)
    halves = []
    for axis, side in (((1.0, 0.0, 0.0), -5.0), ((0.0, 1.0, 0.0), 5.0)):
        part = BRepPrimAPI_MakeHalfSpace(mitre.Face(), gp_Pnt(side, -side, 0.0)).Solid()
        halves.append(BRepAlgoAPI_Common(_pipe(axis, (0.0, 0.0, 1.0), -20.0, 40.0), part).Shape())
    return BRepAlgoAPI_Fuse(*halves).Shape()


def test_a_fillet_that_passes_a_tangent_point_is_not_tried():
    """ABC 2556: such a contour ended the process, others came back with a hole of 3 mm."""
    s = _elbow()
    e = _ellipses(s)[0]
    assert "tangent" in _reaches(s, e)
    assert _fillet(s, [(1.0, e)]) is None


def test_a_fillet_may_end_at_a_tangent_point():
    """Two pipes that cross: every ellipse runs from one tangent point to the next."""
    s = BRepAlgoAPI_Fuse(_pipe((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), -20.0, 40.0),
                         _pipe((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), -20.0, 40.0)).Shape()  # fmt: skip
    e = _ellipses(s)[0]
    mk = BRepFilletAPI_MakeFillet(s)
    mk.Add(1.0, e)
    assert fillet_ends_process(mk, s) == ""
    out, why = filleted(mk, s)
    assert why == ""
    assert analyzer_report(ShapeHandle.from_shape(out, "part")).valid


def test_a_fillet_is_announced_and_not_built_when_that_is_refused():
    """A process that ended on one is begun anew without it (``pipeline.history``)."""

    def maker(r):
        s = BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape()
        mk = BRepFilletAPI_MakeFillet(s)
        mk.Add(r, _vertical_edge(s, 0.0, 0.0, 2.0))
        return mk, s

    heard: list[str] = []
    with watched(lambda name: heard.append(name) or True):
        assert filleted(*maker(1.0))[1] == ""
        assert filleted(*maker(1.0))[1] == ""
        assert filleted(*maker(1.5))[1] == ""
    assert heard[1::2] == ["", "", ""]  # it has come back
    assert heard[0] == heard[2] != heard[4]  # the same for the same fillet
    with watched(lambda name: name not in heard[:1]):
        assert filleted(*maker(1.0)) == (None, LOST)
        assert filleted(*maker(1.5))[1] == ""
    assert filleted(*maker(1.0))[1] == ""  # nobody listens


def _slab(half: float, r: float, along: str):
    """A plate with round ends, ``2 * half`` wide and ``2 r`` high, extruded along ``along``."""

    def p(a, z):
        return gp_Pnt(a, -30.0, z) if along == "y" else gp_Pnt(-30.0, a, z)

    w, wire = half - r, BRepBuilderAPI_MakeWire()
    for edge in (
        BRepBuilderAPI_MakeEdge(p(-w, -r), p(w, -r)),
        BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p(w, -r), p(half, 0.0), p(w, r)).Value()),
        BRepBuilderAPI_MakeEdge(p(w, r), p(-w, r)),
        BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p(-w, r), p(-half, 0.0), p(-w, -r)).Value()),
    ):
        wire.Add(edge.Edge())
    vec = gp_Vec(0.0, 60.0, 0.0) if along == "y" else gp_Vec(60.0, 0.0, 0.0)
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), vec).Shape()


def test_what_the_kernel_could_not_close_is_no_fillet():
    """Fusion 109857: a plate with round edges whose mitres are to be rounded by the same radius.
    The kernel calls it done and valid, and its corners are 0.4 mm open."""
    r = 2.0 / 7.0
    s = BRepAlgoAPI_Common(_slab(10.142857, r, "y"), _slab(3.0, r, "x")).Shape()
    edges = _ellipses(s)

    def maker():
        mk = BRepFilletAPI_MakeFillet(s)
        for e in edges:
            mk.Add(r, e)
        return mk

    raw = maker()
    raw.Build()
    assert raw.IsDone()
    assert BRepCheck_Analyzer(raw.Shape()).IsValid()
    assert _loosest(raw.Shape()) > 0.3 > 100.0 * max(LOOSE_MM, _loosest(s))
    out, why = filleted(maker(), s)
    assert out is None
    assert "apart" in why
    assert _fillet(s, [(r, e) for e in edges]) is None
