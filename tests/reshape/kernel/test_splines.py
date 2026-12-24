"""``kernel.splines``: a B-spline read in one call is what the kernel gives one by one."""

from __future__ import annotations

import numpy as np
from OCC.Core.Geom import (
    Geom_BezierSurface,
    Geom_CylindricalSurface,
    Geom_RectangularTrimmedSurface,
)
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_Circle
from OCC.Core.Geom2dConvert import geom2dconvert
from OCC.Core.GeomConvert import GeomConvert_BSplineSurfaceToBezierSurface, geomconvert
from OCC.Core.gp import gp_Ax2d, gp_Ax3, gp_Dir2d, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array1OfPnt2d, TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.kernel import splines


def test_a_rational_surface_and_its_patches():
    tube = Geom_RectangularTrimmedSurface(
        Geom_CylindricalSurface(gp_Ax3(), 2.0), 0.3, 4.0, 1.0, 5.0
    )
    s = geomconvert.SurfaceToBSplineSurface(tube)
    P, W = splines.poles(s), splines.weights(s)
    assert P.shape == (s.NbUPoles(), s.NbVPoles(), 3)
    assert W.shape == P.shape[:2]
    assert W.min() < 1.0
    for i in range(s.NbUPoles()):
        for j in range(s.NbVPoles()):
            assert list(s.Pole(i + 1, j + 1).Coord()) == list(P[i, j])
            assert s.Weight(i + 1, j + 1) == W[i, j]
    assert list(splines.knots(s, "U")) == [
        s.UKnot(i) for i in range(1, s.NbUKnots() + 1) for _ in range(s.UMultiplicity(i))
    ]
    assert len(splines.knots(s, "V")) == s.NbVPoles() + s.VDegree() + 1
    patch = GeomConvert_BSplineSurfaceToBezierSurface(s).Patch(1, 1)
    assert list(patch.Pole(2, 1).Coord()) == list(splines.poles(patch)[1, 0])
    assert patch.Weight(2, 1) == splines.weights(patch)[1, 0]


def test_a_polynomial_patch_has_weights_of_one():
    net = TColgp_Array2OfPnt(1, 2, 1, 3)
    for i in range(2):
        for j in range(3):
            net.SetValue(i + 1, j + 1, gp_Pnt(i, j, i * j))
    s = Geom_BezierSurface(net)
    assert np.array_equal(splines.weights(s), np.ones((2, 3)))
    assert np.array_equal(splines.poles(s)[1], [[1, 0, 0], [1, 1, 1], [1, 2, 2]])


def test_curves_in_the_parameter_plane():
    circle = geom2dconvert.CurveToBSplineCurve(
        Geom2d_Circle(gp_Ax2d(gp_Pnt2d(1, 2), gp_Dir2d(1, 0)), 3.0)
    )
    assert circle.IsPeriodic()  # its knots come as they are stored, each as often as it counts
    P, W, t = splines.poles(circle), splines.weights(circle), splines.knots(circle)
    assert [list(circle.Pole(i + 1).Coord()) for i in range(len(P))] == P.tolist()
    assert [circle.Weight(i + 1) for i in range(len(P))] == list(W)
    assert len(t) == sum(circle.Multiplicity(i) for i in range(1, circle.NbKnots() + 1))
    pts, knots, often = (
        TColgp_Array1OfPnt2d(1, 4),
        TColStd_Array1OfReal(1, 2),
        TColStd_Array1OfInteger(1, 2),
    )
    for i, p in enumerate([(0, 0), (1, 2), (2, -1), (4, 0)]):
        pts.SetValue(i + 1, gp_Pnt2d(*p))
    for i in range(2):
        knots.SetValue(i + 1, 0.5 + i)
        often.SetValue(i + 1, 4)
    c = Geom2d_BSplineCurve(pts, knots, often, 3)
    assert np.array_equal(splines.poles(c), [(0, 0), (1, 2), (2, -1), (4, 0)])
    assert np.array_equal(splines.weights(c), np.ones(4))
    assert np.array_equal(splines.knots(c), [0.5] * 4 + [1.5] * 4)
