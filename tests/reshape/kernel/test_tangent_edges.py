"""Edges between tangent surfaces (1.2): the contact curve of a plane and a fillet torus, edge
points that zigzag along it, and a torus band made from its parameter range."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.Geom import Geom_Plane, Geom_ToroidalSurface
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_HArray1OfPnt

from reshape.kernel.build import on_surfaces
from reshape.kernel.buildface import band_face, face_area
from reshape.kernel.tangency import ordered_points

R, r, ZC = 11.064, 4.0, 14.984  # the shaft_001 fillet: contact with the plane z = 18.984


def _torus():
    return Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, ZC), gp_Dir(0, 0, 1)), R, r)


@pytest.mark.parametrize("dz", [0.0, -3e-4, 3e-4])  # touching, crossing, missing by 0.3 um
def test_the_edge_of_a_plane_and_a_fillet_is_their_contact_circle(dz):
    # fitted within tolerance the plane misses the torus top by a hair or cuts it in two circles
    # 0.1 mm apart; Gauss-Newton points scattered over 11.052-11.076 (shaft_001 region 0)
    plane = Geom_Plane(gp_Pnt(0, 0, ZC + r + dz), gp_Dir(0, 0, -1))
    radii = []
    for x0 in np.linspace(10.85, 11.25, 9):
        for surfs in ([plane, _torus()], [_torus(), plane]):
            p = on_surfaces(surfs, np.array([x0, 0.3, ZC + r]))
            radii.append(math.hypot(p[0], p[1]))
    assert max(abs(x - R) for x in radii) < 1e-4


def test_edge_points_that_step_back_are_dropped():
    t = np.array([0.0, 1.0, 0.98, 2.0, 2.0 + 1e-9, 3.0, 4.0])
    pts = np.c_[t, np.zeros(len(t)), np.zeros(len(t))]
    out = ordered_points(pts, closed=False)
    assert np.all(np.diff(out[:, 0]) > 1e-6)
    assert out[0, 0] == 0.0
    assert out[-1, 0] == 4.0


def _circle_wire(radius: float, z: float, reverse: bool):
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    t = t[::-1] if reverse else t
    arr = TColgp_HArray1OfPnt(1, len(t))
    for i, a in enumerate(t, start=1):
        arr.SetValue(i, gp_Pnt(radius * math.cos(a), radius * math.sin(a), z))
    itp = GeomAPI_Interpolate(arr, True, 1e-9)
    itp.Perform()
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(radius * math.cos(t[0]), radius * math.sin(t[0]), z))
    edge = BRepBuilderAPI_MakeEdge(itp.Curve(), v.Vertex(), v.Vertex()).Edge()
    return BRepBuilderAPI_MakeWire(edge).Wire()


@pytest.mark.parametrize("rev", [(False, True), (True, False), (False, False)])
def test_a_torus_band_between_two_circles_is_the_band_whichever_way_they_run(rev):
    # ShapeFix gives the complement (1411 mm2) for most orientations of these wires
    wires = [_circle_wire(R, ZC + r, rev[0]), _circle_wire(R - r, ZC, rev[1])]
    inside = np.array([(R - r * math.sin(0.8)), 0.0, ZC + r * math.cos(0.8)])
    face = band_face(_torus(), wires, inside, inward=False)
    band = 2 * math.pi * r * (R * math.pi / 2 - r)  # v from pi / 2 to pi
    assert face is not None
    assert face_area(face) == pytest.approx(band, rel=1e-6)
