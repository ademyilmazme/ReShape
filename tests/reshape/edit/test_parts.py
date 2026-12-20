# ruff: noqa: PT018
"""Merge Faces in parts: a tube-like selection merged as its two sides (report 31, section 4c)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Pnt, gp_Vec

from reshape.edit import merge_faces
from reshape.edit.parts import blade_sides
from reshape.edit.seamfit import seam_paths
from reshape.kernel import ShapeHandle
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.edit_graph import face_graph
from reshape.kernel.edit_split import face_normals

TOL = 0.1


@pytest.fixture(scope="module")
def faceted_ellipse() -> ShapeHandle:
    """A 96-sided prism round an ellipse with axes 20 and 6 along x and y, 15 high."""
    poly = BRepBuilderAPI_MakePolygon()
    for k in range(96):
        t = 2 * math.pi * k / 96
        poly.Add(gp_Pnt(10 * math.cos(t), 3 * math.sin(t), 0.0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 15)).Shape(), "test")


def _sides(h: ShapeHandle) -> list[int]:
    g = face_graph(h)
    return [k for k in range(g.n_faces) if 1e-6 < g.centre[k][2] < 15 - 1e-6]


def test_a_tube_parts_into_its_two_sides_at_the_ends_of_its_chord(faceted_ellipse):
    g = face_graph(faceted_ellipse)
    sel = _sides(faceted_ellipse)
    parts = blade_sides(g, sel, face_normals(faceted_ellipse, sel))
    assert parts is not None and sorted(parts[0] + parts[1]) == sel
    ys = [np.sign(g.centre[p][:, 1]) for p in parts]  # one side above y = 0, one below
    assert {float(np.median(y)) for y in ys} == {-1.0, 1.0}
    assert all(abs(len(p) - 48) <= 2 for p in parts)


@pytest.fixture(scope="module")
def merged_in_parts(faceted_ellipse):
    return merge_faces(faceted_ellipse, _sides(faceted_ellipse), TOL, "parts")


def test_merge_in_parts_gives_two_patches_meeting_along_curves(merged_in_parts):
    out, o = merged_in_parts
    assert o.ok and o.faces_after == 4, o.message  # two sides, two caps
    assert analyzer_report(out).valid and not closure_report(out).free_edges
    assert o.change_mm <= TOL
    assert o.detail["parts"] == [48, 48] or sum(o.detail["parts"]) == 96


def test_the_two_sides_share_one_seam_curve_per_edge(merged_in_parts):
    out, o = merged_in_parts
    assert o.detail["route"] == "shared seam", o.message
    g = face_graph(out)
    sides = [k for k in range(g.n_faces) if g.face_type[k] == "bspline"]
    assert len(sides) == 2
    seam = [j for j, fs in enumerate(g.edge_faces) if sorted(fs) == sorted(sides)]
    assert len(seam) == 2  # one curve at each end of the long axis
    assert o.detail["seam_gap_mm"] <= 0.1 * TOL  # both surfaces through the curves
    assert o.max_tolerance_mm <= TOL


def test_seam_paths_run_from_corner_to_corner():
    # two zigzag paths between faces 0 and 1 (edges 0-2 and 3-4), one edge to a third face
    edge_faces = [(0, 1), (1, 0), (0, 1), (0, 1), (1, 0), (0, 2)]
    edge_vertices = [(0, 1), (2, 1), (2, 3), (10, 11), (11, 12), (3, 20)]
    paths = seam_paths(edge_faces, edge_vertices, [0], [1])
    assert sorted((p.start, p.end, len(p.edges)) for p in paths) == [(0, 3, 3), (10, 12, 2)]
    a = next(p for p in paths if p.start == 0)
    assert a.vertices == [0, 1, 2, 3] and a.forward == [True, False, True]
    # a branch (three seam edges at vertex 1) is no simple path
    assert seam_paths([*edge_faces, (0, 1)], [*edge_vertices, (1, 30)], [0], [1]) is None
