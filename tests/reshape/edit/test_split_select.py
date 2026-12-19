# ruff: noqa: PT018
"""Split Face at a point, along an iso line or through two points; Select Similar (report 31,
section 4b)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

import reshape.api as api
from reshape.edit import similar_edges, similar_faces, split_face
from reshape.kernel import ShapeHandle
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.edit_graph import face_graph

TOL = 0.1


def _h(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test")


def _valid_solid(h: ShapeHandle) -> bool:
    return analyzer_report(h).valid and not closure_report(h).free_edges


def _top(h: ShapeHandle) -> int:
    return int(np.argmax(face_graph(h).centre[:, 2]))


@pytest.mark.parametrize(("mode", "areas"), [("iso_u", (30.0, 70.0)), ("iso_v", (40.0, 60.0))])
def test_split_a_bspline_face_along_the_iso_line_through_a_point(mode, areas):
    box = _h(BRepBuilderAPI_NurbsConvert(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), True).Shape())
    out, o = split_face(box, _top(box), (3.0, 4.0, 10.0), None, TOL, mode=mode)
    assert o.ok and o.faces_after == 7 and _valid_solid(out)
    g = face_graph(out)
    got = sorted(float(g.area[k]) for k in o.changed_faces)
    assert got == pytest.approx(sorted(areas), abs=1e-6)
    assert o.change_mm == pytest.approx(0.0, abs=1e-6)


def test_iso_lines_split_a_cylinder_into_bands_or_at_its_seam():
    cyl = _h(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5, 10).Shape())
    side = face_graph(cyl).face_type.index("cylinder")
    out, o = split_face(cyl, side, (5.0, 0.0, 4.0), None, TOL, mode="iso_v")
    assert o.ok and o.faces_after == 4 and _valid_solid(out)
    g = face_graph(out)
    bands = sorted(float(g.area[k]) for k in o.changed_faces)
    assert bands == pytest.approx([2 * np.pi * 5 * 4, 2 * np.pi * 5 * 6], rel=1e-6)
    # a ruling (u constant) and the seam bound two pieces of the side: half-way round, halves
    out, o = split_face(cyl, side, (-5.0, 0.0, 4.0), None, TOL, mode="iso_u")
    assert o.ok and o.faces_after == 4 and _valid_solid(out)
    g = face_graph(out)
    halves = sorted(float(g.area[k]) for k in o.changed_faces)
    assert halves == pytest.approx([np.pi * 5 * 10] * 2, rel=1e-6)


def test_split_through_two_points_cuts_a_face_along_its_diagonal():
    box = _h(BRepPrimAPI_MakeBox(10, 10, 10).Shape())
    top = _top(box)
    out, o = split_face(box, top, (0.0, 0.0, 10.0), None, TOL, mode="two_points",
                        point2=(10.0, 10.0, 10.0))  # fmt: skip
    assert o.ok and o.faces_after == 7 and _valid_solid(out)
    g = face_graph(out)
    assert sorted(float(g.area[k]) for k in o.changed_faces) == pytest.approx([50.0, 50.0])
    out, o = split_face(box, top, (2.0, 2.0, 10.0), None, TOL, mode="two_points",
                        point2=(2.0, 2.0, 10.0))  # fmt: skip
    assert out is None and "two different points" in o.message


def test_select_similar_finds_every_hole_of_one_size_and_every_edge_of_one_kind():
    block = BRepPrimAPI_MakeBox(40, 20, 10).Shape()
    for x, r in ((5, 2), (15, 2), (25, 2), (35, 3)):  # three holes of radius 2, one of 3
        cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 10, -1), gp_Dir(0, 0, 1)), r, 12).Shape()
        block = BRepAlgoAPI_Cut(block, cyl).Shape()
    g = face_graph(_h(block))
    holes = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"]
    small = [k for k in holes if g.area[k] < 2 * np.pi * 2.5 * 10]
    assert len(holes) == 4 and len(small) == 3
    assert similar_faces(g, [small[0]]) == sorted(small)
    assert api.select_similar(g.to_dict(), "face", [small[0]]) == sorted(small)
    # the four 20 mm box edges between two planes (the long edges are 40 mm, the short 10 mm)
    e20 = [j for j in range(g.n_edges) if abs(g.edge_length[j] - 20.0) < 1e-9]
    assert len(e20) == 4
    assert similar_edges(g, [e20[0]]) == sorted(e20)


def test_a_click_ray_picks_the_visible_point_of_the_face():
    from reshape.kernel.edit_split import face_ray_point

    cyl = _h(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5, 10).Shape())
    side = face_graph(cyl).face_type.index("cylinder")
    # looking along -x from far away: the line crosses the side at x = 5 (seen) and x = -5
    hit = face_ray_point(cyl, side, (0.0, 0.0, 4.0, -1.0, 0.0, 0.0))
    assert hit == pytest.approx([5.0, 0.0, 4.0], abs=1e-6)
    assert face_ray_point(cyl, side, (0.0, 9.0, 4.0, -1.0, 0.0, 0.0)) is None  # misses
    out, o = split_face(cyl, side, hit, None, TOL, mode="iso_v")
    assert o.ok and o.faces_after == 4
