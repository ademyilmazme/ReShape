"""Realization of a solved network: built as solved, read back, nothing changed silently."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.gp import gp_Pnt

import reshape.kernel.realize as realize_module
from reshape.core.errors import KernelError
from reshape.geometry.bcurve import Curve
from reshape.kernel import ShapeHandle, vertex_positions
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.kernel.realize import curve_to_geom, realize, working_copy

SHIFT = np.array([0.5, -0.25, 1.0])


@pytest.fixture
def moved_box():
    """A box and the network of the same box moved by a constant: patches, vertices, curves."""
    ref = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Shape(), "box")
    model = nurbs_convert(ref)
    patches = tuple(p.with_poles(p.poles + SHIFT) for p in model.patches)
    lines = {e: c.curve for e, c in edge_curves(model).items()}
    curves = {e: curve_to_geom(Curve(c.poles + SHIFT, c.weights, c.knots, c.p))
              for e, c in lines.items()}  # fmt: skip
    work = working_copy(model, patches, lambda e, a, b: np.linspace(a, b, 33))
    return model, work, patches, vertex_positions(model.handle) + SHIFT, curves


def test_the_shape_holds_exactly_the_requested_geometry(moved_box):
    model, work, patches, V, curves = moved_box
    edge_tol, v_tol, back = realize(work, patches, {}, V, curves, 1e-5)
    assert back == {"surfaces": 6, "vertices": 8, "curves": 12, "changed": 0}
    assert np.array_equal(vertex_positions(work.handle), V)
    assert max(edge_tol.values()) < 1.1e-7
    assert v_tol.max() < 1.1e-7
    assert np.array_equal(vertex_positions(model.handle), V - SHIFT)  # the reference is untouched


def test_an_edge_that_misses_its_faces_gets_the_measured_tolerance(moved_box):
    """The deviation is measured and stored; the edge is not moved back onto the faces."""
    _, work, patches, V, curves = moved_box
    c = curves[0]
    n = c.NbPoles()
    bent = Geom_BSplineCurve.DownCast(c.Copy())
    bent.IncreaseDegree(3)
    n = bent.NbPoles()
    off = np.array([0.003, 0.003, 0.003])
    for i in range(2, n):
        p = bent.Pole(i)
        bent.SetPole(i, gp_Pnt(*(np.array(p.Coord()) + off)))
    edge_tol, _, back = realize(work, patches, {}, V, {**curves, 0: bent}, 1e-5)
    assert back["changed"] == 0
    assert 0.002 < edge_tol[0] < 0.008
    assert max(t for e, t in edge_tol.items() if e != 0) < 1.1e-7


def test_geometry_changed_while_storing_is_an_error(moved_box, monkeypatch):
    """A kernel call that alters what it is given must not pass: here every vertex is stored
    1e-5 mm off."""
    _, work, patches, V, curves = moved_box

    class Shifting(BRep_Builder):
        def UpdateVertex(self, v, p, tol):
            super().UpdateVertex(v, gp_Pnt(p.X() + 1e-5, p.Y(), p.Z()), tol)

    monkeypatch.setattr(realize_module, "BRep_Builder", Shifting)
    with pytest.raises(KernelError, match="changed the geometry of 8 entities"):
        realize(work, patches, {}, V, curves, 1e-5)
