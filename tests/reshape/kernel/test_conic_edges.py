"""Edges where a plane cuts a cone, hyperbolas and parabolas, are bounded like any other edge."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
)
from OCC.Core.Geom import Geom_Hyperbola, Geom_Parabola, Geom_Plane
from OCC.Core.Geom2d import Geom2d_Hyperbola, Geom2d_Parabola
from OCC.Core.gp import (
    gp_Ax1,
    gp_Ax2,
    gp_Ax2d,
    gp_Ax3,
    gp_Dir,
    gp_Dir2d,
    gp_Hypr,
    gp_Hypr2d,
    gp_Parab,
    gp_Parab2d,
    gp_Pnt,
    gp_Pnt2d,
    gp_Vec,
)
from scipy.interpolate import make_interp_spline

from reshape.kernel import ShapeHandle
from reshape.kernel.certify import (
    boundary_spans,
    curve_form,
    pcurve_form,
    span_summary,
    span_verdict,
    surface_form,
)
from reshape.kernel.extent import boxes
from reshape.kernel.facegeom import face_boxes
from reshape.surfnet.span import CurveForm, SpanStatus, SurfaceForm, span_bound


def _slab(turned: float):
    """20 mm wide across y, 12 mm high, turned about z."""
    c, s = math.cos(turned), math.sin(turned)
    at = gp_Ax2(gp_Pnt(-30 * c + 10 * s, -30 * s - 10 * c, 0), gp_Dir(0, 0, 1), gp_Dir(c, s, 0))
    return BRepPrimAPI_MakeBox(at, 60.0, 20.0, 12.0).Shape()


def _nut():
    """A hexagonal nut: its turned chamfer meets the six sides in hyperbolas."""
    shape = BRepPrimAPI_MakeCone(22.0, 10.0, 12.0).Shape()
    for k in range(3):
        shape = BRepAlgoAPI_Common(shape, _slab(k * math.pi / 3)).Shape()
    return BRepAlgoAPI_Cut(shape, BRepPrimAPI_MakeCylinder(5.0, 12.0).Shape()).Shape()


def _sliced_cone():
    """A cone of 45 degrees cut parallel to one of its lines: a parabola."""
    at = gp_Ax2(gp_Pnt(0, -40, 2), gp_Dir(1, 0, 1), gp_Dir(0, 1, 0))
    half = BRepPrimAPI_MakeBox(at, 80.0, 80.0, 80.0).Shape()
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeCone(22.0, 10.0, 12.0).Shape(), half).Shape()


XY = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))


def _point(conic, t: float) -> gp_Pnt:
    return (Geom_Parabola if isinstance(conic, gp_Parab) else Geom_Hyperbola)(conic).Value(t)


def _prism(conic, a: float, b: float):
    """The area between a conic and its chord, 8 mm high."""
    arc = BRepBuilderAPI_MakeEdge(conic, a, b).Edge()
    chord = BRepBuilderAPI_MakeEdge(_point(conic, b), _point(conic, a)).Edge()
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(arc, chord).Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 8)).Shape()


def _dish():
    """A paraboloid with a flat lid."""
    conic = gp_Parab(XY, 4.0)
    end = _point(conic, 10.0)
    axis = gp_Pnt(end.X(), 0, 0)
    sides = [
        BRepBuilderAPI_MakeEdge(conic, 0.0, 10.0).Edge(),
        BRepBuilderAPI_MakeEdge(end, axis).Edge(),
        BRepBuilderAPI_MakeEdge(axis, _point(conic, 0.0)).Edge(),
    ]
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(*sides).Wire(), True).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0))).Shape()


SWEPT = {
    "parabolic prism": lambda: _prism(gp_Parab(XY, 4.0), -10.0, 10.0),
    "hyperbolic prism": lambda: _prism(gp_Hypr(XY, 5.0, 3.0), -1.2, 1.2),
    "paraboloid": _dish,
}


@pytest.mark.parametrize("name", SWEPT)
def test_a_face_swept_from_a_parabola_or_a_hyperbola_is_proven(name):
    """An exact part of this kind ended as 'success with warnings': 4 of its 12 (of 5) edge uses
    were only sampled, because the bound did not cover the profile of the swept face."""
    section = span_summary(*boundary_spans(ShapeHandle.from_shape(SWEPT[name](), "swept")))
    assert section["estimated"] == 0
    assert section["max_deviation_mm"]["at_most"] < 1e-8


@pytest.mark.parametrize("kind", ["parabola", "hyperbola"])
@pytest.mark.parametrize("sweep", ["extrusion", "revolution"])
def test_the_bound_of_a_swept_conic_holds_between_samples(kind, sweep):
    """An edge that leaves such a face by a wave: never less than sampled, and more by at most the
    factor of the inequality for three samples per degree, 1 / cos(30 degrees)."""
    profile = CurveForm(kind, np.array([5.0, 0, 0]), np.array([0.3, 0, 0]), np.array([0, 2.0, 0]))
    turned = sweep == "revolution"
    axis = np.array([0.0, 1.0, 0.0] if turned else [0.0, 0.0, 1.0])
    face = SurfaceForm(sweep, o=np.zeros(3), z=axis, curve=profile)
    q = CurveForm("line", np.zeros(2), np.array([0.2, 1.0] if turned else [1.0, 0.2]))
    t = np.linspace(-1.5, 1.5, 24)
    wave = face.at(q.at(t)[0])[0] + 0.02 * np.sin(3 * t)[:, None] * [0.0, 0.6, 0.8]
    spline = make_interp_spline(t, wave, k=3)
    edge = CurveForm("bspline", poles=spline.c, weights=np.ones(24), knots=spline.t, p=3)
    fine = np.linspace(-1.5, 1.5, 20001)
    seen = np.linalg.norm(face.at(q.at(fine)[0])[0] - edge.at(fine)[0], axis=1).max()
    b = span_bound(face, q, edge, -1.5, 1.5, 0.1)
    assert b.status is SpanStatus.WITHIN
    assert seen <= b.upper_mm < 1.16 * seen


def test_a_straight_edge_on_a_flat_face_is_farthest_at_an_end():
    """Linear in the parameter: two points prove it (a faceted solid has thousands of these)."""
    face = SurfaceForm("plane", np.zeros(3), *np.eye(3))
    edge = CurveForm("line", np.array([0.0, 0.0, -0.01]), np.array([1.0, 0.0, 0.02]))
    q = CurveForm("line", np.zeros(2), np.array([1.0, 0.0]))
    b = span_bound(face, q, edge, 0.0, 2.0, 0.025)
    assert b.status is SpanStatus.EXCEEDS
    assert b.lower_mm == pytest.approx(0.03, abs=1e-15)
    assert b.lower_mm <= b.upper_mm < 0.03 + 1e-12


@pytest.mark.parametrize("make", [_nut, _sliced_cone])
def test_every_edge_of_a_cut_cone_is_proven(make):
    """24 of the 72 edge uses of the nut and 8 of the 14 of the sliced cone were only sampled,
    which leaves the certificate undecided. Proven now: at most 4.4e-7 mm."""
    section = span_summary(*boundary_spans(ShapeHandle.from_shape(make(), "cut")))
    assert section["estimated"] == 0
    assert section["max_deviation_mm"]["at_most"] < 1e-5
    assert span_verdict(section, 1e-5) == "pass"


def _conics(kind: str, moved: float, wider: float):
    """A conic in a plane as pcurve, and as an edge that is ``moved`` along its axis and opens
    differently: 0.01 mm off at its vertex (t = 0), less at both ends of [-1.4, 1.1] times the
    parameter's scale."""
    flat = gp_Ax2d(gp_Pnt2d(1.0, 2.0), gp_Dir2d(1.0, 0.0))
    space = gp_Ax2(gp_Pnt(1.0 + moved, 2.0, 0.0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))
    if kind == "hyperbola":
        on = Geom2d_Hyperbola(gp_Hypr2d(flat, 3.0, 2.0))
        return on, Geom_Hyperbola(gp_Hypr(space, 3.0 + wider, 2.0)), 1.0
    on = Geom2d_Parabola(gp_Parab2d(flat, 4.0))
    return on, Geom_Parabola(gp_Parab(space, 4.0 - wider)), 5.0


@pytest.mark.parametrize(("kind", "moved"), [("hyperbola", -0.02), ("parabola", -0.01)])
def test_a_conic_edge_is_bounded_over_its_whole_length(kind, moved):
    """Against the largest distance at 20001 points as the kernel evaluates them. Only a sample
    of it was known, with no upper bound."""
    plane = Geom_Plane(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)))
    on, off, scale = _conics(kind, moved, 0.01)
    t0, t1 = -1.4 * scale, 1.1 * scale

    def image(t):
        p = on.Value(t)
        return plane.Value(p.X(), p.Y())

    gaps = [image(t).Distance(off.Value(t)) for t in np.linspace(t0, t1, 20001).tolist()]
    true = max(gaps)
    assert true == pytest.approx(0.01, rel=1e-6)
    assert max(gaps[0], gaps[-1]) < 0.8 * true

    S, q, C = surface_form(plane), pcurve_form(on), curve_form(off)
    assert q is not None
    assert C is not None
    close = span_bound(S, q, C, t0, t1, 1.03 * true)
    assert close.status is SpanStatus.WITHIN
    assert close.lower_mm <= true * (1 + 1e-9)
    assert close.upper_mm >= true * (1 - 1e-9)
    assert span_bound(S, q, C, t0, t1, 0.97 * true).status is SpanStatus.EXCEEDS

    same = curve_form(_conics(kind, 0.0, 0.0)[1])
    assert span_bound(S, q, same, t0, t1, 1e-9).status is SpanStatus.WITHIN


def test_the_box_of_a_flat_face_holds_the_parabola_it_is_bounded_by():
    """Two faces whose boxes are apart are not compared, and of a parabola the kernel's boxes know
    no extreme but the apex."""
    axes = gp_Ax2(gp_Pnt(1.0, 2.0, 3.0), gp_Dir(1.0, 2.0, 2.0), gp_Dir(2.0, 1.0, -2.0))
    arc = BRepBuilderAPI_MakeEdge(gp_Parab(axes, 2.0), -9.0, 9.0).Edge()
    curve = BRepAdaptor_Curve(arc)
    P = np.array([curve.Value(float(t)).Coord() for t in np.linspace(-9.0, 9.0, 721)])
    chord = BRepBuilderAPI_MakeEdge(curve.Value(9.0), curve.Value(-9.0)).Edge()
    flat = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(arc, chord).Wire(), True).Face()
    known = Bnd_Box()
    brepbndlib.Add(flat, known, False)
    lo, hi = np.array(known.Get()).reshape(2, 3)
    assert max((lo - P.min(0)).max(), (P.max(0) - hi).max()) > 0.1
    h = ShapeHandle.from_shape(flat, "flat")
    for lo, hi in (face_boxes(h)[0], boxes([flat], [arc, chord], 0.0)[0][0]):
        assert (lo <= P.min(0)).all()
        assert (hi >= P.max(0)).all()
        assert np.abs([lo - P.min(0), hi - P.max(0)]).max() < 0.05
