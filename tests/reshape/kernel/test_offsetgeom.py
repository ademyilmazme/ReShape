"""A bound for the distance of two offset surfaces that should be the same (report 39)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import (
    Geom_BezierCurve,
    Geom_BezierSurface,
    Geom_OffsetSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array2OfReal

from reshape.kernel import ShapeHandle
from reshape.kernel.facegeom import surface_deviation


def _sheet(moved: float, apex: bool = False):
    """A rational wavy sheet of 5 by 4 poles, one ``moved``; ``apex``: one side is a point."""
    poles, weights = TColgp_Array2OfPnt(1, 5, 1, 4), TColStd_Array2OfReal(1, 5, 1, 4)
    for i in range(5):
        for j in range(4):
            y = 0.0 if apex and i == 0 else 5.0 * j
            z = 1.5 * np.sin(1.3 * i + j) * (i > 0) + moved * ((i, j) == (2, 1))
            poles.SetValue(i + 1, j + 1, gp_Pnt(4.0 * i, y, float(z)))
            weights.SetValue(i + 1, j + 1, 1.0 + 0.3 * ((i + j) % 2))
    return geomconvert.SurfaceToBSplineSurface(Geom_BezierSurface(poles, weights))


def _arc(moved: float):
    poles = TColgp_Array1OfPnt(1, 4)
    for i, (x, y) in enumerate(((0, 9), (4, 12 + moved), (8, 8), (13, 10))):
        poles.SetValue(i + 1, gp_Pnt(float(x), float(y), 0.0))
    return geomconvert.CurveToBSplineCurve(Geom_BezierCurve(poles))


KINDS = {
    "sheet": (_sheet, (0.0, 1.0, 0.0, 1.0)),
    "extrusion": (lambda m: Geom_SurfaceOfLinearExtrusion(_arc(m), gp_Dir(0.2, 0, 1)),
                  (0.0, 1.0, -3.0, 5.0)),
    "revolution": (lambda m: Geom_SurfaceOfRevolution(
        _arc(m), gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0))), (0.3, 5.0, 0.0, 1.0)),
}  # fmt: skip


def _face(surface, window) -> ShapeHandle:
    return ShapeHandle.from_shape(BRepBuilderAPI_MakeFace(surface, *window, 1e-7).Face(), "f")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("moved", "wider"), [(0.0, 0.0), (1e-9, 0.0), (1e-3, 0.0), (0.0, 1e-3)])
def test_the_bound_covers_every_point_of_an_offset(kind, moved, wider):
    make, window = KINDS[kind]
    a = Geom_OffsetSurface(make(0.0), -0.6)
    b = Geom_OffsetSurface(make(moved), -0.6 - wider)
    ((bound, basis),) = surface_deviation(_face(a, window), _face(b, window))
    grid = [(u, v) for u in np.linspace(*window[:2], 41) for v in np.linspace(*window[2:], 41)]
    far = max(a.Value(u, v).Distance(b.Value(u, v)) for u, v in grid)
    assert basis == "exact"
    assert far <= bound + 1e-13
    assert bound <= 12.0 * far + 1e-12


def test_without_a_direction_of_the_normal_there_is_no_bound():
    """At the point the sheet runs into the normal is none, and nothing is stated there."""
    window = (0.0, 1.0, 0.0, 1.0)
    a, b = (_face(Geom_OffsetSurface(_sheet(0.0, apex=True), 0.5), window) for _ in range(2))
    assert surface_deviation(a, b) == [(0.0, "sampled")]
