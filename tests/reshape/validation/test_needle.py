"""S4 at a corner where a third face comes to a point between two others (``validation.needle``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Vec

from reshape.kernel import ShapeHandle, entity_tolerances, vertex_positions
from reshape.kernel.checks import corners
from reshape.validation.needle import LEAST, Needles, one_line
from reshape.validation.planar_si import absolute_s4

R = 5.0


def _pnt(*x) -> gp_Pnt:
    return gp_Pnt(*map(float, x))


def _wall_and_drum(out: float) -> ShapeHandle:
    """A wall ``y = 0`` below ``z = 10`` and a drum of radius 5 standing on it. The drum is
    ``out`` farther out than where it would touch the plane of the wall: it leaves that plane at
    the corner V = (10, 0, 10), which both have, and is back in it ``2 h`` farther along the edge.
    Between the two, from V on, lies the needle of the third face, ``z = 10``."""
    h = math.sqrt(2.0 * R * out - out * out)
    centre = np.array([10.0 + h, math.sqrt(R * R - h * h)])
    end = np.array([14.0, centre[1] - math.sqrt(R * R - (14.0 - centre[0]) ** 2)])
    left = centre + R * np.array([-0.8, -0.6])
    V, E = _pnt(10, 0, 10), _pnt(14, 0, 10)
    wall = BRepBuilderAPI_MakePolygon()
    for p in (_pnt(0, 0, 0), _pnt(14, 0, 0), E, V, _pnt(0, 0, 10)):
        wall.Add(p)
    wall.Close()
    ring = gp_Circ(gp_Ax2(_pnt(*centre, 10), gp_Dir(0, 0, 1)), R)
    arc = BRepBuilderAPI_MakeEdge(ring, V, _pnt(*end, 10)).Edge()
    tip = BRepBuilderAPI_MakeWire(
        BRepBuilderAPI_MakeEdge(V, E).Edge(),
        BRepBuilderAPI_MakeEdge(E, _pnt(*end, 10)).Edge(),
        arc,
    ).Wire()
    sew = BRepBuilderAPI_Sewing(1e-6)
    sew.Add(BRepBuilderAPI_MakeFace(gp_Pln(_pnt(0, 0, 0), gp_Dir(0, 1, 0)), wall.Wire()).Face())
    sew.Add(BRepBuilderAPI_MakeFace(gp_Pln(_pnt(0, 0, 10), gp_Dir(0, 0, 1)), tip).Face())
    for e in (arc, BRepBuilderAPI_MakeEdge(ring, _pnt(*left, 10), V).Edge()):
        sew.Add(BRepPrimAPI_MakePrism(e, gp_Vec(0, 0, 5)).Shape())
    sew.Perform()
    return ShapeHandle.from_shape(sew.SewedShape(), "drum")


def _open_pair(h: ShapeHandle) -> tuple[int, int, int]:
    """The wall and the drum beside the needle, and the corner they share."""
    X = vertex_positions(h)
    (v,) = np.flatnonzero(np.linalg.norm(X - [10, 0, 10], axis=1) < 1e-9)
    drums = [k for k, t in enumerate(h.index.surface_types) if t == "cylinder"]
    tip = [k for k in range(len(h.index.faces)) if h.index.surface_types[k] == "plane"
           and any(set(fs) == {k, d} for fs in h.index.edge_faces for d in drums)]  # fmt: skip
    (wall,) = [k for k in range(len(h.index.faces)) if k not in (*drums, *tip)]
    (drum,) = [d for d in drums if any(set(fs) == {tip[0], d} for fs in h.index.edge_faces)]
    return wall, drum, int(v)


@pytest.mark.parametrize("out", [0.0, 1e-7])
def test_two_faces_with_a_needle_between_them_are_told_apart(out, monkeypatch):
    """Moved out by 1e-7 mm the drum crosses the wall's edge again 0.002 mm from the corner, by
    no more than what the file leaves open."""
    h = _wall_and_drum(out)
    wall, drum, v = _open_pair(h)
    tol = entity_tolerances(h)
    (needle,) = Needles(h, tol).between(wall, drum, {v: vertex_positions(h)[v]}, 1.0)
    assert needle.corner == v
    assert needle.face not in (wall, drum)
    # the sides part like s^2 / 2R (and by the slope at the corner): 1e-5 mm at 0.01 mm
    assert 0.008 < needle.length < 0.014
    assert needle.length >= LEAST * needle.band
    got = absolute_s4(h)
    assert got["verdict"] == "clear", got["reasons"]
    if out:
        hull = got["exact_stages"]["hull"]
        assert hull["n_needles"] >= 1
        assert hull["needles"]
        monkeypatch.setattr(Needles, "between", lambda *_a: [])
        assert absolute_s4(h)["verdict"] != "clear"


@pytest.mark.parametrize("out", [3e-5, 1e-3])
def test_what_is_more_than_the_tolerances_is_no_needle(out):
    """The drum hangs over the wall by three contact distances or a hundred, for 0.03 or 0.2 mm
    along the edge."""
    got = absolute_s4(_wall_and_drum(out))
    assert got["verdict"] != "clear"


def test_two_lines_are_one_as_far_as_they_are_that_close():
    s = np.linspace(0.0, 2.0, 41)[:, None]
    P, Q = s * [1.0, 0.0, 0.0], s * [1.0, 1e-3, 0.0]
    line, length = one_line(P, Q, 1e-4, 1.0)
    assert length == pytest.approx(0.1, rel=0.25)  # looked at in steps of a quarter
    assert length <= 0.1 + 1e-9
    assert np.array_equal(line[0], P[0])
    assert np.allclose(np.linalg.norm(line[-1]), length)
    # two points tell a straight side as well as many
    assert one_line(P[[0, -1]], Q[[0, -1]], 1e-4, 1.0)[1] == pytest.approx(length, rel=0.3)
    # no farther than asked for, and not at all where they are apart at once
    assert one_line(P, Q, 1.0, 0.7)[1] == pytest.approx(0.7)
    assert one_line(P, Q + [0, 0.1, 0], 1e-2, 1.0)[1] == 0.0


def test_the_third_face_must_have_both_sides(monkeypatch):
    h = _wall_and_drum(1e-7)
    wall, drum, v = _open_pair(h)
    needles = Needles(h, entity_tolerances(h))
    at = {v: vertex_positions(h)[v]}
    assert needles.between(wall, drum, at, 1.0)
    faces = [tuple(k for k in fs if k in (wall, drum)) for fs in h.index.edge_faces]
    monkeypatch.setattr(type(h.index), "edge_faces", property(lambda _s: faces), raising=False)
    assert not Needles(h, entity_tolerances(h)).between(wall, drum, at, 1.0)


def test_corners_are_the_vertices_nothing_can_tell_apart():
    def ring(*short):
        """A plate one of whose corners is a chain of edges of the lengths ``short``."""
        make = BRepBuilderAPI_MakePolygon()
        x = 0.0
        for p in ((0, 5), (0, 0)):
            make.Add(_pnt(*p, 0))
        for s in short:
            x += s
            make.Add(_pnt(x, 0, 0))
        make.Add(_pnt(5, 1, 0))
        make.Add(_pnt(5, 5, 0))
        make.Close()
        return ShapeHandle.from_shape(BRepBuilderAPI_MakeFace(make.Wire()).Face(), "ring")

    for short, together in (((6e-6,), 2), ((4e-6, 4e-6), 3), ((6e-6, 6e-6), 1), ((2e-5,), 1)):
        h = ring(*short)
        got = corners(h)
        assert len(got.of) == 4 + len(short)
        assert np.bincount(got.of).max() == together, short
        assert len(got.points) == together - 1
