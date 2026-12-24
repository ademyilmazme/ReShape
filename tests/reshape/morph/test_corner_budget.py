"""The gap budget of an edge at its vertices: a corner is no cusp, a cusp is narrow to its tip."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from reshape.core.config import Mode3Options
from reshape.geometry.bcurve import Curve
from reshape.kernel import ShapeHandle, vertex_positions
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.morph.associate import associate
from reshape.morph.plan import kept, plan_faces
from reshape.morph.transfer import run_transfer
from reshape.surfnet import Clearance, EdgeInput

TARGET = 0.1  # mm
LIMIT = 0.0125  # mm: an eighth of the target, the budget of an edge that has no close neighbour
AT = np.array([0.0, 1e-6, 1e-3, 0.5])  # shares of a 10 mm edge from the common vertex


def _line(p: np.ndarray, q: np.ndarray) -> Curve:
    return Curve(np.array([p, q]), np.ones(2), np.array([0.0, 0.0, 1.0, 1.0]), 1)


def _circle(r: float, phi: float) -> Curve:
    """A circle of radius ``r`` that leaves the origin along +x, up to the angle ``phi``."""
    P = [[0.0, 0, 0], [r * np.tan(phi / 2), 0, 0], [r * np.sin(phi), r * (1 - np.cos(phi)), 0]]
    w = np.array([1.0, np.cos(phi / 2), 1.0])
    return Curve(np.array(P), w, np.array([0.0, 0, 0, 1, 1, 1]), 2)


def _two_edges(a: Curve, b: Curve, off: np.ndarray) -> Clearance:
    """Two edges from one vertex, which is stated ``off`` the common end of their curves."""
    X = np.array([a.poles[0] + off, a.poles[-1], b.poles[-1]])
    edges = {e: EdgeInput(e, (0, e + 1), 0.0, 1.0, 0, e + 1, c, c) for e, c in enumerate((a, b))}
    return Clearance(edges, X)


def test_a_perpendicular_corner_has_the_full_budget_at_its_vertex():
    """The vertex lies 1e-12 mm off the ends of its edges, as in every converted part: both
    distances that tell a cusp are rounding errors there. Budget at the vertex 5e-5 -> 0.0125."""
    p = np.array([31.7, -4.3, 12.9])
    a = _line(p, p + [6.0, 8.0, 0.0])
    b = _line(p, p + [-8.0, 6.0, 0.0])
    near = _two_edges(a, b, np.array([0.0, 0.0, 1e-12]))
    assert near.budget(0, AT, LIMIT) == pytest.approx(LIMIT)
    assert near.budget(1, AT, LIMIT) == pytest.approx(LIMIT)


def test_a_cusp_has_the_narrow_budget_at_its_vertex_too():
    """Circles of 10 and 20 mm with a common tangent: 0.01 mm from the vertex they lie 2.5e-6 mm
    apart. Budget at the vertex itself 0.0125 -> 5e-5 mm, as beside it."""
    near = _two_edges(_circle(10.0, 1.0), _circle(20.0, 1.0), np.zeros(3))
    for e in (0, 1):
        at = near.budget(e, AT, LIMIT)
        assert at[:3].max() < 1e-4
        assert at[3] == pytest.approx(LIMIT)


@pytest.fixture(scope="module")
def rounded_box():
    """A box of 20x16x10 mm with all 12 edges rounded at 3 mm: 6 planes, 12 cylinders, 8 spheres."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Shape()
    edges = TopTools_IndexedMapOfShape()
    topexp.MapShapes(box, TopAbs_EDGE, edges)
    mk = BRepFilletAPI_MakeFillet(box)
    for i in range(1, edges.Size() + 1):
        mk.Add(3.0, topods.Edge(edges.FindKey(i)))
    ref = ShapeHandle.from_shape(mk.Shape(), "rounded")
    return ref, nurbs_convert(ref)


def test_no_edge_end_of_a_rounded_box_is_taken_for_a_cusp(rounded_box):
    """All edges meet at 90 or 180 degrees; ends with the floor of 5e-5 mm: 22 of 96 -> none."""
    _, model = rounded_box
    around = model.handle.index.edge_faces
    edges = {e: EdgeInput(e, tuple(around[e]), c.a, c.b, c.v0, c.v1, c.curve, c.curve)
             for e, c in edge_curves(model).items() if c.curve is not None}  # fmt: skip
    near = Clearance(edges, vertex_positions(model.handle))
    ends = [near.budget(e, np.array([x.a, x.b]), LIMIT) for e, x in edges.items()]
    assert len(ends) == 48
    assert np.min(ends) == pytest.approx(LIMIT)


def test_a_rounded_box_keeps_its_analytic_faces(rounded_box):
    """A smooth field of up to 1 mm that every face can follow as what it is. Faces given up in
    the network because they missed an edge 'by 165 times what a cusp there leaves': of 26 faces
    15 -> 26 stay analytic."""
    ref, model = rounded_box
    P = []
    for p in model.patches:
        u, v = np.meshgrid(np.linspace(*p.u_range, 5), np.linspace(*p.v_range, 5))
        P.append(p.evaluate(u.ravel(), v.ravel()))
    X = np.unique(np.round(np.vstack(P), 9), axis=0)
    U = _smooth(X)
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    opts = Mode3Options()
    plans = plan_faces(model, ref, assoc, X, U, opts, TARGET)
    assert len(kept(plans)) == 26
    tr = run_transfer(model, assoc, U, opts, target_mm=TARGET, plans=plans)
    assert len(kept(tr.plans)) == 26


def _smooth(X: np.ndarray) -> np.ndarray:
    """Long waves in all three directions, at most 1 mm in all."""
    rng = np.random.default_rng(13)
    K, phase = rng.normal(size=(3, 3, 3)) / 40.0, rng.uniform(0, 2 * np.pi, (3, 3))
    A = rng.normal(size=(3, 3)) * np.array([[0.2], [0.2], [1.0]])
    A /= np.abs(A).sum()
    return np.einsum("ij,nij->ni", A, np.sin(np.einsum("nk,ijk->nij", X, K) + phase))
