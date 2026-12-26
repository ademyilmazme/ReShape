"""Edges that cross beside their corner: found in the trimming curves, and cured there alone."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
)
from OCC.Core.Geom import Geom_ConicalSurface, Geom_Plane
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Sphere
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import build
from reshape.kernel.build import analytic_solid
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.crossing import crossings, past_apex, segment_crossings, whose
from reshape.kernel.lines import line_curve
from reshape.kernel.queries import volume
from reshape.kernel.tangency import Moved
from reshape.kernel.tessellate import triangulable
from reshape.kernel.wires import closed_wire

SEW_MM = 0.01


def test_the_crossings_of_segments_are_those_of_every_pair():
    S = np.random.default_rng(5).uniform(0.0, 1.0, (120, 1, 2))
    S = np.concatenate([S, S + np.random.default_rng(6).normal(0.0, 0.15, S.shape)], axis=1)
    S[1::2, 0] = S[::2, 1]  # (every other one goes on where the one before it ends)
    want = []
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            A = np.column_stack([S[i, 1] - S[i, 0], S[j, 0] - S[j, 1]])
            t, u = np.linalg.solve(A, S[j, 0] - S[i, 0])
            if 1e-9 < t < 1 - 1e-9 and 1e-9 < u < 1 - 1e-9:
                want.append((i, j, t))
    got = segment_crossings(S)
    assert len(want) > 50
    assert np.allclose(got[np.lexsort(got.T[1::-1])], want)
    assert len(segment_crossings(S[:1])) == 0


def _face(*borders):
    """A flat face within ``borders``, each the points of one edge from the end of the last on."""
    at = [np.array(b, float) for b in borders]
    v = [BRepBuilderAPI_MakeVertex(gp_Pnt(*b[0], 0.0)).Vertex() for b in at]
    curves = [line_curve(np.c_[b, np.zeros(len(b))]) for b in at]
    edges = [BRepBuilderAPI_MakeEdge(c, p, q, c.FirstParameter(), c.LastParameter()).Edge()
             for c, p, q in zip(curves, v, v[1:] + v[:1], strict=True)]  # fmt: skip
    plane = Geom_Plane(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    return BRepBuilderAPI_MakeFace(plane, closed_wire(edges)).Face(), edges


def _square(corner, low, bottom=()):
    """A square of side 10, one corner of it moved to ``corner``: the next points of its two edges
    are at (9.98, 0) and (10, ``low``)."""
    return _face([(0, 0), *bottom, (9.98, 0), corner], [corner, (10, low), (10, 1), (10, 10)],
                 [(10, 10), (0, 10), (0, 0)])  # fmt: skip


@pytest.mark.parametrize(
    ("corner", "low", "found"),
    [
        ((10, 0), 0.02, False),
        ((10.02, 0.15), 0.02, True),  # they cross 0.07 mm from it
        ((9.94, 0.05), 0.02, False),  # (a corner cut off: they do not cross)
        ((10.002, 0.008), 0.002, True),  # 0.002 mm: closer than the parts are sewn may be too far
        ((10.0002, 0.0008), 0.0002, False),
    ],
)
def test_two_edges_that_cross_beside_their_corner_are_found(corner, low, found):
    face, edges = _square(corner, low)
    pairs = crossings(face, SEW_MM)
    assert len(pairs) == int(found)
    if found:
        assert {next(i for i, x in enumerate(edges) if x.IsSame(e)) for e in pairs[0]} == {0, 1}
    assert bool(crossings(face, 0.0)) == (corner[0] > 10)


def test_a_crossing_at_the_corner_may_be_the_end_of_a_large_loop():
    """What counts is how far the outline gets between the crossing and the corner."""
    away = [(10, 0), (10.4, 0.4), (10.4, -0.4), (9.9995, -0.4), (9.9995, 1), (10, 10)]
    face, edges = _face([(0, 0), (9.98, 0), (10, 0)], away, [(10, 10), (0, 10), (0, 0)])
    (pair,) = crossings(face, SEW_MM)  # (0.0005 mm from the corner)
    assert [e.IsSame(x) for e, x in zip(pair, edges, strict=False)] == [True, True]


def test_an_edge_that_the_kernel_cut_is_known_by_its_curve():
    _f, (a, b, c) = _square((10, 0), 0.02)
    edges = {(1, 2): a, (2, 3): b, (3, 1): c}
    assert whose(b, [*edges], edges) == [(2, 3)]
    assert whose(b.Reversed(), [*edges], edges) == [(2, 3)]
    curve, first, last = BRep_Tool.Curve(b)
    for s, t in ((0.0, 0.3), (0.3, 1.0)):
        part = BRepBuilderAPI_MakeEdge(curve, *(first + x * (last - first) for x in (s, t))).Edge()
        assert whose(part, [*edges], edges) == [(2, 3)]
        assert whose(part, [(1, 2), (3, 1)], edges) == []
    ball = BRepBuilderAPI_MakeFace(gp_Sphere(gp_Ax3(), 1.0)).Face()
    at, found = TopExp_Explorer(ball, TopAbs_EDGE), []
    while at.More():
        found.append(whose(topods.Edge(at.Current()), [*edges], edges))
        at.Next()
    assert found == [[]] * 4  # (its poles are edges without a curve)


@pytest.mark.parametrize(("size", "found"), [(0.3, True), (0.0005, False)])
def test_a_loop_of_one_edge_is_found_by_its_size(size, found):
    loop = [(5 + size, 0), (5 + size, size), (5, size), (5, -size)]
    face, edges = _square((10, 0), 0.02, loop)
    pairs = crossings(face, SEW_MM)
    assert len(pairs) == int(found)
    assert all(e.IsSame(edges[0]) for pair in pairs for e in pair)


@pytest.mark.parametrize(("size", "found"), [(0.3, True), (0.0005, False)])
def test_the_loop_of_a_closed_edge_may_go_over_its_start(size, found):
    rest = [(size, 0), (10, 0), (10, 10), (-1, 10), (-1, -size), (size, -size)]
    face, _edges = _face([(0, -0.5 * size), *rest, (0, -0.5 * size)])
    assert crossings(face, 0.0) == []
    past = (1.5 * size, 0.5 * size)  # beyond the next point: the last piece crosses the second
    face, _edges = _face([past, *rest, past])
    assert len(crossings(face, 0.0)) == 1
    assert len(crossings(face, SEW_MM)) == int(found)


@pytest.mark.parametrize(("least", "past"), [(0.4, False), (0.0, False), (-0.4, True)])
def test_a_border_beyond_the_apex_of_a_cone_is_found(least, past):
    """``least``: the smallest radius of the face (0: it ends in the apex)."""
    flat = np.radians(85.0)
    cone = Geom_ConicalSurface(gp_Ax3(), flat, 3.0)
    v = [(r - 3.0) / np.sin(flat) for r in (least, 5.0)]
    assert past_apex(BRepBuilderAPI_MakeFace(cone, 0.3, 5.0, *v, 1e-7).Face()) == past
    assert not past_apex(BRepBuilderAPI_MakeFace(cone, 0.3, 5.0, 0.0, v[1], 1e-7).Face())


def test_such_a_face_is_not_taken(monkeypatch):
    """The region needs another surface. (A flat face has no apex: the box is made as before.)"""
    solid, _info, _moved, _of = _asked(monkeypatch, 0)
    assert solid is not None
    monkeypatch.setattr(build, "past_apex", lambda face: _side(face) == (0.0, 0.0, 1.0))
    solid, info, _moved, _of = _asked(monkeypatch, 0)
    assert solid is None
    (why,) = info["failed_regions"].values()
    assert why.endswith("its border goes past the apex of its cone")


def test_the_corner_stays_first_and_then_its_edges_are_lines():
    """And no more than that: with all of its edges changed, a wall changes a thousand faces."""
    moved = Moved()
    fits = {r: ("plane", {}) for r in range(3)}
    moved.network(fits)
    a, b, c = (1, 5, 2), (2, 6, 3), (3, 7, 7, 1)
    assert moved.uncross(0, [[a, b]], ())
    assert moved.make_plain([0])
    assert moved.stay == {2}
    assert not moved.lines
    assert not moved.plain((0,))  # not the other edges of the region
    assert moved.uncross(0, [[a, b]], ())
    assert moved.make_plain([0, 1])
    assert moved.lines == {a, b}
    assert not moved.plain((0,))
    assert moved.plain((1,))  # that one failed for something else
    assert not moved.uncross(0, [[a, b]], ())  # there is nothing left to change
    assert not moved.make_plain([])
    assert moved.uncross(0, [[c, c]], ())  # a loop of its own
    assert moved.make_plain([0])
    assert moved.lines == {a, b, c}
    assert moved.stay == {2}


def test_a_corner_that_has_to_be_where_it_is_is_not_moved():
    moved = Moved()
    moved.network({0: ("plane", {})})
    assert not moved.uncross(0, [[(1, 5, 2), (2, 6, 3)], [], [(4, 2)]], {2})
    assert not moved.make_plain([])


def test_a_face_has_triangles_or_not():
    good, _edges = _square((10, 0), 0.02)
    assert triangulable(good, SEW_MM, 0.2)
    eight, _edges = _face([(0, 0), (10, 10)], [(10, 10), (10, 0)], [(10, 0), (0, 10), (0, 0)])
    assert not triangulable(eight, SEW_MM, 0.2)


def _side(face) -> tuple[float, ...]:
    """The normal of the plane of a side of the cube."""
    n = Geom_Plane.DownCast(BRep_Tool.Surface(face)).Position().Direction().Coord()
    return tuple(np.round(n, 6) + 0.0)


def _asked(monkeypatch, times: int):
    """A cube as a large network. Of the first of its sides that is asked for its crossings, two
    edges cross so many ``times``."""
    m = trimesh.creation.box((10.0, 10.0, 10.0)).subdivide().subdivide()
    dirs, labels = np.unique(np.asarray(m.face_normals).round(6), axis=0, return_inverse=True)
    fits = {r: ("plane", {"n": d, "d": 5.0}) for r, d in enumerate(dirs)}
    asked = []

    def crossings_(face, near_mm):
        assert near_mm == SEW_MM
        asked.append(n := _side(face))
        if n != asked[0] or asked.count(n) > times:
            return []
        edges = TopExp_Explorer(face, TopAbs_EDGE)
        first = topods.Edge(edges.Current())
        edges.Next()
        return [(first, topods.Edge(edges.Current()))]

    monkeypatch.setattr(build, "MANY", 0)
    monkeypatch.setattr(build, "crossings", crossings_)
    moved = Moved()
    moved.sagitta_mm = 1e-3
    got = analytic_solid(np.asarray(m.vertices), np.asarray(m.faces), labels.reshape(-1), fits,
                         sew_tolerance_mm=SEW_MM, moved=moved)  # fmt: skip
    return *got, moved, asked


@pytest.mark.parametrize(("times", "lines"), [(0, 0), (1, 0), (2, 2), (9, 2)])
def test_what_crosses_is_made_again_alone_and_then_taken_as_it_is(monkeypatch, times, lines):
    solid, info, moved, asked = _asked(monkeypatch, times)
    assert solid is not None, info
    assert analyzer_report(solid).valid
    assert closure_report(solid).free_edges == ()
    assert volume(solid) == pytest.approx(1000.0)
    assert len(moved.stay) == min(times, 1)
    assert len(moved.lines) == lines
    assert not moved.plain(range(6))
    # a face that was made is not asked about again, unless its corner or its edges have changed
    assert len(asked) <= 6 + 3 * min(times, 1) + 3 * (lines > 0)


def test_a_region_whose_edges_cross_and_that_gets_no_triangles_is_given_back(monkeypatch):
    """It needs another surface: what makes no triangles can neither be measured nor shown."""
    seen = []
    monkeypatch.setattr(build, "triangulable", lambda *x: seen.append(x[1:]))
    solid, info, moved, asked = _asked(monkeypatch, 9)
    assert solid is None
    (r,) = info["failed_regions"]
    assert info["failed_regions"][r] == (
        f"face of region {r}: two of its edges cross, it has no triangles")  # fmt: skip
    # its corner, the two edges, then all of its edges as they are made for any region that fails
    assert len(moved.stay) == 1
    assert len(moved.lines) == 4
    assert seen == [(SEW_MM, build.ANGLE_RAD)] * (asked.count(asked[0]) - 2)
