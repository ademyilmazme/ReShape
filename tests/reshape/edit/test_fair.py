"""Fair Face (``kernel.edit_fair``): least change plus an exact bending energy, edges held."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.edit import fair
from reshape.kernel import ShapeHandle
from reshape.kernel.checks import analyzer_report
from reshape.kernel.edit_graph import face_graph
from reshape.kernel.edit_heal import replace_face_surfaces

TOL = 0.1


def _bumpy_top(amplitude: float) -> ShapeHandle:
    """A 20 x 20 x 10 box whose top face lies on a bicubic B-spline with its interior poles
    raised at random by up to ``amplitude`` (its boundary rows in the plane, so the box's edges
    stay on it)."""
    n = 8
    knots = TColStd_Array1OfReal(1, n - 2)
    mults = TColStd_Array1OfInteger(1, n - 2)
    for i in range(n - 2):
        knots.SetValue(i + 1, i / (n - 3))
        mults.SetValue(i + 1, 4 if i in (0, n - 3) else 1)
    rng = np.random.default_rng(1)
    poles = TColgp_Array2OfPnt(1, n, 1, n)
    for i in range(n):
        for j in range(n):
            z = 10.0 + (amplitude * rng.uniform(-1, 1) if 0 < i < n - 1 and 0 < j < n - 1 else 0)
            poles.SetValue(i + 1, j + 1, gp_Pnt(20.0 * i / (n - 1), 20.0 * j / (n - 1), z))
    surf = Geom_BSplineSurface(poles, knots, knots, mults, mults, 3, 3)
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(20, 20, 10).Shape(), "box")
    g = face_graph(box)
    top = max(range(g.n_faces), key=lambda k: g.centre[k][2])
    out, why, _ = replace_face_surfaces(box, {top: surf}, TOL)
    assert out is not None, why
    return out


def test_a_bumpy_face_is_faired_within_the_tolerance_its_edges_held():
    h = _bumpy_top(0.04)
    out, o = fair(h, None, TOL)
    assert o.ok, o.message
    assert analyzer_report(out).valid
    assert o.change_mm <= 0.9 * TOL + 1e-9
    info = next(iter(o.detail["faired"].values()))
    assert info["boundary_mm"] <= 1e-3 * TOL
    assert info["energy_after"] < info["energy_before"]
    # the bumps: the top's height deviation from its plane, before and after
    from OCC.Core.BRep import BRep_Tool

    def bumps(hh):
        g = face_graph(hh)
        top = max(range(g.n_faces), key=lambda k: g.centre[k][2])
        s = BRep_Tool.Surface(hh.index.face(hh.index.faces[top]))
        z = [s.Value(float(u), float(v)).Z() for u in np.linspace(0, 1, 41)
             for v in np.linspace(0, 1, 41)]  # fmt: skip
        return float(np.abs(np.array(z) - 10.0).max())

    assert bumps(out) < 0.5 * bumps(h)  # most of the bumps gone


def test_a_face_without_bumps_changes_by_nothing_measurable():
    h = _bumpy_top(0.0)
    out, o = fair(h, None, TOL)
    if out is not None:  # a plane-like B-spline has no energy to take away
        assert o.change_mm == pytest.approx(0.0, abs=1e-6)
