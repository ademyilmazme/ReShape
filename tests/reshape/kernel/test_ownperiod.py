"""Volume and area of spline faces that reach over the end of their surface's period (report 40):
there the kernel's adaptive integrals are wrong without telling."""

from __future__ import annotations

import math

import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_RectangularTrimmedSurface, Geom_SurfaceOfLinearExtrusion
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Dir, gp_Pnt
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TColgp import TColgp_HArray1OfPnt

from reshape.kernel import area, area_precision, volume, volume_precision
from reshape.kernel.ownperiod import begun_at_face, measurable

A, B, HEIGHT, POINTS = 20.0, 2.0, 40.0, 120
#: the cone between the wall and the origin, which lies in the middle of its lower end
WITHIN = 2.0 / 3.0 * math.pi * A * B * HEIGHT


def _wall(start: float, end: float | None = None):
    """The wall of an elliptic bar from ``start`` to ``end`` (one round on) periods of its
    surface."""
    pts = TColgp_HArray1OfPnt(1, POINTS)
    for i in range(POINTS):
        t = 2.0 * math.pi * i / POINTS
        pts.SetValue(i + 1, gp_Pnt(A * math.cos(t), B * math.sin(t), 0.0))
    curve = GeomAPI_Interpolate(pts, True, 1e-9)
    curve.Perform()
    swept = Geom_SurfaceOfLinearExtrusion(curve.Curve(), gp_Dir(0, 0, 1))
    s = geomconvert.SurfaceToBSplineSurface(
        Geom_RectangularTrimmedSurface(swept, 0.0, HEIGHT, False, True)
    )
    s.SetUPeriodic()
    u0, u1, v0, v1 = s.Bounds()
    ends = (u0 + x * (u1 - u0) for x in (start, start + 1.0 if end is None else end))
    return BRepBuilderAPI_MakeFace(s, *ends, v0, v1, 1e-9).Face()


@pytest.mark.parametrize("trimmed", [False, True])
@pytest.mark.parametrize("start", [0.0, 0.1, 0.5, 0.9, 1.3, -0.7])
@pytest.mark.parametrize("eps", [1e-6, 1e-9])
def test_a_wall_may_begin_anywhere(start, eps, trimmed):
    wall, h = _wall(start), ((A - B) / (A + B)) ** 2
    if trimmed:  # as many STEP files have it
        box = breptools.UVBounds(wall)
        s = Geom_RectangularTrimmedSurface(BRep_Tool.Surface(wall), *box)
        wall = BRepBuilderAPI_MakeFace(s, *box, 1e-9).Face()
    before = breptools.WriteToString(wall)
    # the spline follows the ellipse to 1e-6 of what it encloses
    assert abs(volume(wall, eps)) == pytest.approx(WITHIN, rel=2e-6)
    assert volume_precision(wall, eps).value == volume(wall, eps)
    # Ramanujan's perimeter of an ellipse
    around = math.pi * (A + B) * (1.0 + 3.0 * h / (10.0 + math.sqrt(4.0 - 3.0 * h)))
    assert area(wall, eps) == pytest.approx(around * HEIGHT, rel=1e-3)
    assert area(wall, eps) == pytest.approx(area(_wall(0.0), 1e-9), rel=1e-6)
    assert area_precision(wall, eps).value == area(wall, eps)
    assert breptools.WriteToString(wall) == before  # measuring changes nothing


def test_a_part_of_the_wall_across_the_end():
    """The ellipse is the same after half a round; no edge of these faces is a seam."""
    assert abs(volume(_wall(0.8, 1.3))) == pytest.approx(0.5 * WITHIN, rel=2e-6)
    assert abs(volume(_wall(-0.3, 0.3))) == pytest.approx(abs(volume(_wall(0.2, 0.8))), rel=2e-6)


def test_the_face_stays_where_it_is():
    face = _wall(0.8, 1.3)
    moved = begun_at_face(face)
    u0, u1, v0, v1 = breptools.UVBounds(face)
    assert breptools.UVBounds(moved) == pytest.approx((u0, u1, v0, v1))
    a, b = BRep_Tool.Surface(face), BRep_Tool.Surface(moved)
    assert b.Bounds()[0] == pytest.approx(u0)
    for i in range(9):
        u, v = u0 + i / 8 * (u1 - u0), v0 + (i % 3) / 2 * (v1 - v0)
        assert a.Value(u, v).Distance(b.Value(u, v)) < 1e-9


def test_other_shapes_are_measured_as_they_are():
    face = _wall(0.2, 0.7)
    assert begun_at_face(face) is face
    assert measurable(face) is face


def test_the_kernels_own_integral_is_still_wrong():
    """When this fails, OpenCascade has been mended and ``ownperiod`` can go."""
    props = GProp_GProps()
    brepgprop.VolumeProperties(_wall(0.9), props, 1e-6, False, False)
    assert abs(abs(props.Mass()) - WITHIN) > 0.1 * WITHIN
