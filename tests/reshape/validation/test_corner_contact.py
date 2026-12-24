"""S4 at the tip of a narrow face: the two faces beside it share only a corner (report 39)."""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.kernel.curvehull import chords
from reshape.kernel.outline import TRIM_LEAST_MM, TRIM_OPENS, TRIM_SAG_MM
from reshape.validation.hullsep import CLEAR, HullSeparation

R1, R2 = 20.0, 5.0  # mm: the edges on both sides of the tip
BAND = 0.005  # mm: what a vertex tolerance of 0.0019 mm explains


def _arc(r: float, turn: float, angle: float) -> tuple[gp_Circ, np.ndarray]:
    """The circle that leaves the origin at ``turn`` rad below the x axis and bends upwards, and
    its point at ``angle``."""
    c = r * np.array([math.sin(turn), math.cos(turn)])
    ax = gp_Ax2(gp_Pnt(*c, 0.0), gp_Dir(0, 0, 1), gp_Dir(-c[0], -c[1], 0.0))
    a = math.atan2(-c[1], -c[0]) + angle
    return gp_Circ(ax, r), c + r * np.array([math.cos(a), math.sin(a)])


def _beside_a_tip(turn: float) -> ShapeHandle:
    """Two flat faces on one plane that meet at the origin only. The narrow face between their
    arcs opens with 0.075 x^2; its upper edge is turned down by ``turn`` rad, so for more than
    zero the two faces overlap up to ``turn`` / 0.075 mm from the corner."""
    tip = BRepBuilderAPI_MakeVertex(gp_Pnt(0, 0, 0)).Vertex()
    out, build = TopoDS_Compound(), BRep_Builder()
    build.MakeCompound(out)
    for r, by, angle, far in ((R1, 0.0, 0.15, -2.0), (R2, turn, 0.55, 4.0)):
        circle, end = _arc(r, by, angle)
        V = [tip, *(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p), 0.0)).Vertex()
                    for p in (end, (end[0], far), (0.0, far)))]  # fmt: skip
        wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circle, V[0], V[1]).Edge())
        for a, b in ((1, 2), (2, 3), (3, 0)):
            wire.Add(BRepBuilderAPI_MakeEdge(V[a], V[b]).Edge())
        plane = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
        build.Add(out, BRepBuilderAPI_MakeFace(plane, wire.Wire()).Face())
    return ShapeHandle.from_shape(out, "tip")


def _pair(turn: float, work: float):
    hs = HullSeparation(_beside_a_tip(turn))
    corner = list(hs.corners(0, 1).values())
    assert len(corner) == 1
    return hs.pair(0, 1, 1e-3, edges=[], vertices=corner, band=BAND, near=1.0, work_cap=work,
                   time_cap_s=30)  # fmt: skip


def test_two_faces_that_part_slowly_from_a_corner_are_told_apart():
    """Where the band of the corner ends they are 2e-6 mm apart. With outlines of one accuracy
    (5e-5 mm) the pair stayed undecided up to 0.025 mm from the corner, whatever the work."""
    state, info = _pair(0.0, 400_000)
    assert state == CLEAR, info


def test_two_faces_that_overlap_beside_their_corner_are_not_passed():
    """Up to 0.0133 mm from the corner, by 3e-6 mm at most."""
    state, info = _pair(1e-3, 100_000)
    assert state != CLEAR
    assert info["open_distance_to_boundary_mm"][0] < 0.0134


def test_an_outline_gets_finer_towards_the_corners_of_its_face():
    """The bound of every chord holds, is at most 0.002 r^2 at the distance r from the end of the
    edge, and the outline needs only a few chords more than one of constant accuracy."""
    a = 1.3
    w = math.cos(a / 2)
    P = np.array([[R2, 0.0], [R2, R2 * math.tan(a / 2)], [R2 * math.cos(a), R2 * math.sin(a)]])
    arc = np.c_[P, np.ones(3)] * np.array([[1.0], [w], [1.0]])
    tol = np.full(2, TRIM_SAG_MM)
    ((plain, _),) = chords([arc[None]], tol)
    ((X, sag),) = chords([arc[None]], tol, TRIM_OPENS * TRIM_SAG_MM, TRIM_LEAST_MM / TRIM_SAG_MM)
    assert np.abs(np.hypot(*X.T) - R2).max() < 1e-12  # its corners lie on the edge
    half = 0.5 * np.linalg.norm(np.diff(X, axis=0), axis=1)
    true = R2 - np.sqrt(R2**2 - half**2)
    assert np.all(true <= sag * (1 + 1e-9) + 1e-15)
    r = np.min([np.linalg.norm(X - e, axis=1) for e in (P[0], P[-1])], axis=0)
    r = np.maximum(np.maximum(r[1:], r[:-1]), TRIM_LEAST_MM)
    assert np.all(sag <= np.minimum(TRIM_OPENS * r**2, TRIM_SAG_MM) * (1 + 1e-9))
    assert sag[0] < 1e-9
    assert len(plain) < len(X) < 1.5 * len(plain)


def test_the_outlines_of_a_face_are_used_that_way():
    h = _beside_a_tip(0.0)
    f = face_patches(h, 1)
    at = np.linalg.norm(f.trim, axis=2).max(axis=1)  # parameters of the plane: mm from the corner
    near = at < 0.01
    assert near.any()
    assert np.all(f.tsag[near] <= TRIM_OPENS * np.maximum(at[near], TRIM_LEAST_MM) ** 2 * 1.001)
    assert f.tsag.max() <= TRIM_SAG_MM * 1.001
