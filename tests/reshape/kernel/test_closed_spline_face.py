"""A face on a spline surface that closes round (``buildface.region_face``): the kernel's repair
adds the seam, and of its edges only that needs a trimming curve made to match
(docs/architecture/42_large_exact_meshes.md)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.Geom import Geom_CylindricalSurface, Geom_RectangularTrimmedSurface
from OCC.Core.Geom2dAPI import Geom2dAPI_Interpolate
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax3, gp_Pnt, gp_Pnt2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.TColgp import TColgp_HArray1OfPnt, TColgp_HArray1OfPnt2d
from OCC.Core.TColStd import TColStd_HArray1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from reshape.kernel.buildface import ORIENTATION_FAULTS, region_face
from reshape.kernel.checks import face_status
from reshape.kernel.facearea import ADAPTIVE, integral

R, LOW, HIGH = 5.0, 2.0, 18.0
OFF = 0.05  # mm: how far the edges of an opening are off the wall it is in, as those of a mesh are


def _wall():
    """A cylinder as a spline surface, periodic in u."""
    c = Geom_RectangularTrimmedSurface(Geom_CylindricalSurface(gp_Ax3(), R), 0.0, 20.0, False)
    s = geomconvert.SurfaceToBSplineSurface(c)
    assert s.IsUPeriodic()
    return s


def _loop(surface, uv: np.ndarray, off: float, said: float):
    """The wire of two edges round the points ``uv`` (the first again at the end); between their
    ends its edges are up to ``off`` mm off the surface, to and fro, and state ``said`` mm."""
    n = len(uv) // 2
    X = np.array([surface.Value(*p).Coord() for p in uv.tolist()])
    vertex = [BRepBuilderAPI_MakeVertex(gp_Pnt(*X[k].tolist())).Vertex() for k in (0, n)]
    make, build = BRepBuilderAPI_MakeWire(), BRep_Builder()
    for part, ends in ((slice(0, n + 1), vertex), (slice(n, 2 * n + 1), vertex[::-1])):
        at, q = X[part].copy(), uv[part]
        t = np.linspace(0.0, 1.0, len(at))
        at[:, :2] *= 1.0 + off / R * np.sin(6.0 * np.pi * t)[:, None]
        space, flat = TColgp_HArray1OfPnt(1, len(at)), TColgp_HArray1OfPnt2d(1, len(at))
        when = TColStd_HArray1OfReal(1, len(at))
        for i in range(len(at)):
            space.SetValue(i + 1, gp_Pnt(*at[i].tolist()))
            flat.SetValue(i + 1, gp_Pnt2d(*q[i].tolist()))
            when.SetValue(i + 1, float(t[i]))
        c3, c2 = (GeomAPI_Interpolate(space, when, False, 1e-9),
                  Geom2dAPI_Interpolate(flat, when, False, 1e-9))  # fmt: skip
        c3.Perform()
        c2.Perform()
        edge = BRepBuilderAPI_MakeEdge(c3.Curve(), *ends).Edge()
        build.UpdateEdge(edge, c2.Curve(), surface, TopLoc_Location(), said)
        make.Add(edge)
    return make.Wire()


def _tube_with_an_opening(surface, said: float = 1.1 * OFF) -> list:
    turn = np.linspace(0.0, 1.0, 41)
    low = np.column_stack([2.0 * np.pi * turn, np.full(41, LOW)])
    high = np.column_stack([2.0 * np.pi * (1.0 - turn), np.full(41, HIGH)])
    a = -2.0 * np.pi * turn
    opening = np.column_stack([3.0 + 0.3 * np.cos(a), 10.0 + 1.5 * np.sin(a)])
    return [_loop(surface, low, 0.0, 1e-6), _loop(surface, high, 0.0, 1e-6),
            _loop(surface, opening, OFF, said)]  # fmt: skip


def _trims(face) -> list[np.ndarray]:
    """Points of the trimming curves of those edges of the face that are off its surface."""
    out, ex = [], TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        edge = topods.Edge(ex.Current())
        ex.Next()
        if BRep_Tool.Tolerance(edge) > 0.5 * OFF:
            c, a, b = BRep_Tool.CurveOnSurface(edge, face)
            out.append(np.array([c.Value(t).Coord() for t in np.linspace(a, b, 300).tolist()]))
    return sorted(out, key=lambda uv: uv[:, 1].mean())


def test_only_the_seam_of_a_closed_wall_is_made_to_match():
    surface = _wall()
    wires = _tube_with_an_opening(surface)
    make = BRepBuilderAPI_MakeFace(surface, wires[0], True)
    for w in wires[1:]:
        make.Add(w)
    before, after = _trims(make.Face()), _trims(region_face(surface, wires, False))
    assert len(before) == len(after) == 2
    for p, q in zip(before, after, strict=True):
        turns = np.round((q - p)[:, 0] / (2.0 * np.pi))  # the repair may move a loop by whole turns
        assert np.ptp(turns) == 0.0
        assert np.abs(q - p - np.outer(turns, [2.0 * np.pi, 0.0])).max() < 1e-9


def test_its_edges_state_how_far_they_are_off():
    surface = _wall()
    face = region_face(surface, _tube_with_an_opening(surface, 0.7 * OFF), False)
    ex, stated = TopExp_Explorer(face, TopAbs_EDGE), []
    while ex.More():
        edge = topods.Edge(ex.Current())
        ex.Next()
        stated.append(BRep_Tool.Tolerance(edge))
        assert ShapeAnalysis_Edge().CheckSameParameter(edge, face, 23)[1] <= stated[-1]
    assert 0.98 * OFF < max(stated) < 1.02 * OFF


def test_the_wall_has_its_seam_and_its_area():
    surface = _wall()
    face = region_face(surface, _tube_with_an_opening(surface), False)
    assert "InvalidSameRangeFlag" not in face_status(face)
    assert not ORIENTATION_FAULTS.intersection(face_status(face))
    want = 2.0 * np.pi * R * (HIGH - LOW) - R * np.pi * 0.3 * 1.5
    for eps in (None, ADAPTIVE):
        assert abs(integral(face, eps)) == pytest.approx(want, rel=2e-3)
