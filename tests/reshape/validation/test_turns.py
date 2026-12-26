"""Faces longer than a turn: which of them go round their surface once (``kernel.seams``), and
which cover a place of it twice (S4, ``validation.turns``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
from OCC.Core.BRepLib import breplib
from OCC.Core.Geom import (
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_RectangularTrimmedSurface,
)
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_Line
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Dir2d, gp_Pln, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array1OfPnt2d
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Edge, TopoDS_Face, TopoDS_Vertex, TopoDS_Wire, topods

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.validation.exact import settle
from reshape.validation.selfint import SIParams
from reshape.validation.selfint_rel import RelativeS4, relative_check

TURN = 2.0 * math.pi
HIGH, LOW, UP = 6.0, 2.0, 4.0  # of the wall and of its window
B = BRep_Builder()


def _surface(spline: bool = False):
    """A cylinder, or a periodic spline of the same shape."""
    out = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 3.0)
    if spline:
        out = geomconvert.SurfaceToBSplineSurface(
            Geom_RectangularTrimmedSurface(out, 0.0, TURN, -1.0, HIGH + 1.0))  # fmt: skip
        assert out.IsUPeriodic()
    return out


def _wall(surface, seam, outline) -> TopoDS_Face:
    """A face within straight trimming curves: ``seam``: stretches ``(a, b)`` that are used a turn
    further on as well, upwards; ``outline``: the other stretches, in the order of the wire, with
    the numbers of the seam's where it goes up (``n``) or down (``~n``)."""
    face = BRepBuilderAPI_MakeFace(surface, 1e-7).Face().EmptyCopied()
    corners: dict[tuple, TopoDS_Vertex] = {}

    def vertex(p) -> TopoDS_Vertex:
        at = tuple(np.round(surface.Value(*map(float, p)).Coord(), 9) + 0.0)
        if at not in corners:
            corners[at] = TopoDS_Vertex()
            B.MakeVertex(corners[at], gp_Pnt(*at), 1e-7)
        return corners[at]

    def line(p, q) -> Geom2d_Line:
        return Geom2d_Line(gp_Pnt2d(*map(float, p)), gp_Dir2d(*map(float, np.subtract(q, p))))

    def edge(p, q) -> TopoDS_Edge:
        e = BRepBuilderAPI_MakeEdge(line(p, q), surface, vertex(p), vertex(q), 0.0,
                                    math.dist(p, q)).Edge()  # fmt: skip
        breplib.BuildCurves3d(e)
        return e

    seams = []
    for p, q in seam:
        e = edge(p, q)
        up = [(p[0] + TURN, p[1]), (q[0] + TURN, q[1])]
        B.UpdateEdge(e, line(*up), line(p, q), face, 1e-7)
        B.Range(e, 0.0, math.dist(p, q))
        seams.append(e)
    wire = TopoDS_Wire()
    B.MakeWire(wire)
    for part in outline:
        if isinstance(part, int):
            e = seams[part] if part >= 0 else seams[~part]
            B.Add(wire, e.Oriented(TopAbs_FORWARD if part >= 0 else TopAbs_REVERSED))
        else:
            B.Add(wire, edge(*part))
    B.Add(face, wire)
    return face


def closed_wall(lean: float, surface=None) -> TopoDS_Face:
    """All round; the seam ends ``lean`` further on than it begins."""
    a, b = (0.0, 0.0), (lean, HIGH)
    return _wall(surface or _surface(), [(a, b)], [
        (a, (TURN, 0.0)), 0, ((TURN + lean, HIGH), b), ~0])  # fmt: skip


def window(half: float, lean: float = 0.0, surface=None) -> TopoDS_Face:
    """... with a window at the seam, open by ``half`` to either side (negative: its two sides have
    passed each other)."""
    at = lambda v: lean * v / HIGH  # noqa: E731
    p = [(at(v), v) for v in (0.0, LOW, UP, HIGH)]
    r = [(u + TURN, v) for u, v in p]
    right = [r[1], (r[1][0] - half, LOW), (r[2][0] - half, UP), r[2]]
    left = [p[2], (p[2][0] + half, UP), (p[1][0] + half, LOW), p[1]]
    return _wall(surface or _surface(), [(p[0], p[1]), (p[2], p[3])], [
        (p[0], r[0]), 0, *zip(right[:-1], right[1:], strict=True), 1, (r[3], p[3]), ~1,
        *zip(left[:-1], left[1:], strict=True), ~0])  # fmt: skip


def swinging(face: TopoDS_Face, n: int = 11, size: float = 5e-3) -> TopoDS_Face:
    """The same face; the straight curve of its upper border as one of degree ``n`` with the same
    ends that sways by twice ``size`` along itself (a Chebyshev polynomial), its poles by 1 400
    times that."""
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        curve, first, last = BRep_Tool.CurveOnSurface(edge, face)
        (a, v), (b, w) = curve.Value(first).Coord(), curve.Value(last).Coord()
        if v == w == HIGH:
            break
    poles, knots, mults = (TColgp_Array1OfPnt2d(1, n + 1), TColStd_Array1OfReal(1, 2),
                           TColStd_Array1OfInteger(1, 2))  # fmt: skip
    for i in range(n + 1):
        wave = (-1) ** (n - i) * math.comb(2 * n, 2 * i) / math.comb(n, i) - (2.0 * i / n - 1.0)
        poles.SetValue(i + 1, gp_Pnt2d(a + (b - a) * i / n + size * wave, HIGH))
    for i, t in enumerate((first, last)):
        knots.SetValue(i + 1, t)
        mults.SetValue(i + 1, n + 1)
    B.UpdateEdge(edge, Geom2d_BSplineCurve(poles, knots, mults, n), face, 6.0 * size)
    return face


def strip(long: float) -> TopoDS_Face:
    """A strip round the cylinder that rises by more than its width in a turn: no seam."""
    c = [(0.0, 0.0), (long, 5.0), (long, 6.0), (0.0, 1.0)]
    return _wall(_surface(), [], list(zip(c, c[1:] + c[:1], strict=True)))


def _surplus(face) -> tuple[float, float]:
    return face_patches(_handle(face), 0).surplus


@pytest.mark.parametrize("lean", [0.0, 1e-9, 0.3, -0.3, 7.0])
def test_a_wall_whose_seam_goes_all_across_goes_round_once(lean):
    u, v = _surplus(closed_wall(lean))
    assert u == pytest.approx(abs(lean), abs=2e-8)
    assert math.isnan(v)


@pytest.mark.parametrize("lean", [0.0, 0.05, -0.05])
def test_a_window_at_the_seam_that_is_open_leaves_it_so(lean):
    assert _surplus(window(0.3, lean))[0] == pytest.approx(abs(lean), abs=2e-8)


@pytest.mark.parametrize("lean", [0.0, 0.05])
@pytest.mark.parametrize("over", [1e-3, 0.02, 0.5])
def test_a_window_whose_sides_have_passed_each_other_does_not(over, lean):
    """The kernel finds nothing wrong with the face, and by its type it was embedded."""
    assert math.isnan(_surplus(window(-over, lean))[0])


def test_nothing_is_said_of_a_long_face_without_a_seam():
    assert math.isnan(_surplus(strip(1.2 * TURN))[0])
    assert math.isnan(_surplus(strip(0.8 * TURN))[0])  # shorter than a turn: no surplus


def _handle(face) -> ShapeHandle:
    return ShapeHandle.from_shape(face, "wall")


def _alone(face) -> dict:
    return settle(_handle(face), [0], [], SIParams(), lambda: None)


@pytest.mark.parametrize("spline", [False, True])
@pytest.mark.parametrize("lean", [0.0, 0.05])
def test_a_border_with_poles_far_out_does_not_make_a_wall_longer(lean, spline):
    """The range of a face by the kernel holds the poles of its borders: a hole of a turbine blade,
    once round, seemed to go round three times, and stayed undecided."""
    face = swinging(closed_wall(lean, _surface(spline)))
    first, last = BRepAdaptor_Surface(face, True).FirstUParameter(), TURN + lean
    assert first < -1.0
    patches = face_patches(_handle(face), 0)
    assert patches.bounds[:2] == pytest.approx((0.0, last), abs=1e-3)
    assert patches.surplus[0] == pytest.approx(lean, abs=1e-3)
    assert _alone(face)["verdict"] == "clear"


@pytest.mark.parametrize("spline", [False, True])
@pytest.mark.parametrize("lean", [0.0, 0.05])
def test_a_place_that_a_wall_covers_twice_is_a_contact(lean, spline):
    """A pipe whose window had closed and gone on by 0.1 mm was free of contact: by its type on the
    cylinder, and by the tangent cones across the seam on the spline."""
    out = _alone(window(-0.02, lean, _surface(spline)))
    assert out["verdict"] == "intersecting"
    (w,) = out["witnesses"]
    assert "covers this place twice" in w["how"]
    x, y, z = w["witness"]
    assert LOW < z < UP
    assert abs(math.remainder(math.atan2(y, x) - lean * z / HIGH, TURN)) < 0.02
    # wide enough that its sides do not reach into the part of the range that comes twice
    assert _alone(window(0.2, lean, _surface(spline)))["verdict"] == "clear"


def test_a_window_narrower_than_the_lean_of_its_seam_is_left_open():
    """Nothing is wrong with it, but the two rules of ``kernel.seams`` do not show that."""
    out = _alone(window(0.02, 0.05))
    assert out["verdict"] == "inconclusive"
    assert not out["witnesses"]


@pytest.mark.parametrize("lean", [3e-4, 0.05, 1.0])
def test_a_wall_that_is_longer_than_a_turn_is_free_of_contact(lean):
    """The wall of a twisted pipe: its seam ends a little further round than it begins. The part of
    the range that comes twice counted as a patch of its own, and the way round it as the longer
    one: undecided after 31 s."""
    out = _alone(closed_wall(lean, _surface(spline=True)))
    assert out["verdict"] == "clear"
    assert out["basis_counts"]["exact_cones"] == 1


def test_a_wall_that_covers_a_place_twice_on_the_reference_too_is_not_the_morph_s():
    shut, wide = _handle(window(-3e-4)), _handle(window(3e-4))
    for base, verdict in ((shut, "clear"), (wide, "intersecting")):
        out = relative_check(shut, RelativeS4("morph", base, base))
        assert out["verdict"] == verdict, out["reasons"]
        assert out["reference"]["n_contacts"] == (verdict == "clear")


def test_a_surface_that_does_not_come_round_has_none():
    plane = Geom_Plane(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    c = [(0.0, 0.0), (9.0, 0.0), (9.0, 1.0), (0.0, 1.0)]
    assert np.isnan(_surplus(_wall(plane, [], list(zip(c, c[1:] + c[:1], strict=True))))).all()
