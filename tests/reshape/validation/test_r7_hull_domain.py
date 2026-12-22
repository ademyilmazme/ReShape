"""R7: the trimmed domain of the exact S4 stages and their deterministic work budgets.

- the sampled trimming boundary is closed wire by wire (a gap between consecutive pcurves left
  the even-odd rule undefined: inside points came out outside and vice versa);
- the binned even-odd test gives the brute-force result;
- a sphere face reaching its pole gets a bounded parametrisation error (the pole's undefined u
  grew every rectangle over the whole face);
- the hull subdivision stops at a work cap, the same way on every run.
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.Geom import Geom_SphericalSurface
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.gp import gp_Ax3, gp_Pnt, gp_Vec2d
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.validation.hullsep import (
    CLEAR,
    UNDECIDED,
    HullSeparation,
    _crossings,
    _inside,
)


def _handle(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test", prefix="res")


def test_binned_even_odd_rule_equals_the_brute_force_rule():
    rng = np.random.default_rng(7)
    for trial in range(40):
        n = int(rng.integers(3, 800))
        ang = np.sort(rng.uniform(0.0, 2.0 * math.pi, n))
        r = 1.0 + 0.5 * rng.uniform(-1.0, 1.0, n)
        poly = np.c_[r * np.cos(ang), r * np.sin(ang)]
        if trial % 2:
            poly = np.round(poly, 2)  # repeated v values and horizontal segments
        segs = np.stack([poly, np.roll(poly, -1, axis=0)], axis=1)
        pts = rng.uniform(-2.0, 2.0, (2000, 2))
        pts[:500, 1] = poly[rng.integers(0, n, 500), 1]  # exactly at vertex heights
        brute = _crossings(pts, segs[:, 0], segs[:, 1]) % 2 == 1
        assert np.array_equal(_inside(pts, segs), brute)


def _square_with_gap(gap: float):
    """A 10 x 10 planar face whose right edge's pcurve starts ``gap`` above the bottom edge's
    end (and ends ``gap`` above the top edge's start), as a STEP re-import leaves it."""
    poly = BRepBuilderAPI_MakePolygon(gp_Pnt(0, 0, 0), gp_Pnt(10, 0, 0), gp_Pnt(10, 10, 0),
                                      gp_Pnt(0, 10, 0), True)  # fmt: skip
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        c, a, b = BRep_Tool.Curve(edge)
        p0, p1 = c.Value(a), c.Value(b)
        if abs(p0.X() - 10) < 1e-9 and abs(p1.X() - 10) < 1e-9:  # the right edge
            pc = BRep_Tool.CurveOnSurface(edge, face)[0]
            moved = Geom2d_Curve.DownCast(pc.Copy())
            moved.Translate(gp_Vec2d(0.0, gap))  # the plane's v runs along y
            BRep_Builder().UpdateEdge(edge, moved, face, BRep_Tool.Tolerance(edge))
    return face


def test_a_wire_with_a_gap_between_pcurves_is_closed():
    face = _square_with_gap(0.002)
    fp = face_patches(_handle(face), 0)
    assert len(fp.trim)
    (u0, u1, v0, _v1) = fp.bounds  # the plane's (u, v): x and y about the face's centre
    mid = 0.5 * (u0 + u1)
    # inside the face, at the height of the gap: the open polygon counted no crossing here
    assert bool(_inside(np.array([[mid, v0 + 0.001]]), fp.trim)[0])
    assert not bool(_inside(np.array([[u1 + 1.0, v0 + 0.001]]), fp.trim)[0])


def test_a_sphere_face_at_its_pole_has_a_small_parameter_error():
    surf = Geom_SphericalSurface(gp_Ax3(), 10.0)
    face = BRepBuilderAPI_MakeFace(surf, 0.0, 0.5 * math.pi, 0.2, 0.5 * math.pi, 1e-7).Face()
    fp = face_patches(_handle(face), 0)
    assert fp.perr.max(axis=0)[0] < 1e-2, fp.perr.max(axis=0)
    assert fp.perr.max(axis=0)[1] < 1e-2, fp.perr.max(axis=0)


def test_the_hull_subdivision_stops_at_its_work_cap_deterministically():
    # two coincident 10 x 10 squares: never separable, every round opens more pairs
    a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 1).Shape()
    h = _handle(a)
    hs = HullSeparation(h)
    cap = {"time_cap_s": 600.0, "work_cap": 20_000}
    runs = [hs.pair(0, 0, 1e-3, meet=False, **cap) for _ in range(2)]
    assert all(st == UNDECIDED for st, _ in runs)
    assert runs[0][1]["why"] == "work cap"
    assert runs[0][1] == runs[1][1]
    assert runs[0][1]["work"] <= 20_000
    # by default a common point ends it sooner, with the same verdict (report 37, S4-H)
    status, info = hs.pair(0, 0, 1e-3, **cap)
    assert status == UNDECIDED
    assert info["meeting"]["distance_mm"] < 1e-7
    assert info["work"] < runs[0][1]["work"]
    # with no work cap the separable pair of two opposite faces still clears
    i, j = 4, 5  # the box's z = 0 and z = 1 faces
    status, info = hs.pair(i, j, 1e-3, work_cap=1_000_000)
    assert status == CLEAR, info
