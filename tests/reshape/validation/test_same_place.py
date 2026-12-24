"""``validation.sameplace``: a place beside the outline of a face is compared with the place that
lies the same way beside the same point of the outline of the reference's (report 39)."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.GCE2d import GCE2d_MakeSegment
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopoDS import TopoDS_Compound
from scipy.spatial import cKDTree

from reshape.geometry.bernstein import between, restricted
from reshape.geometry.primitives import AnalyticFace, eval_primitive
from reshape.kernel import ShapeHandle
from reshape.kernel.analytic import to_geom
from reshape.kernel.bezier import face_patches
from reshape.validation.facenet import FaceNet
from reshape.validation.hullstage import hull_stage
from reshape.validation.sameplace import POINTS, Place, cells_there
from reshape.validation.selfint import SIParams

FRAME = {"O": np.array([0.5, -0.3, 1.0]), "z": np.array([0.0, 0.6, 0.8]),
         "x": np.array([1.0, 0.0, 0.0])}  # fmt: skip
KINDS = {
    "plane": ({}, (-1.0, 2.0, 0.5, 1.5)),
    "cylinder": ({"R": 3.0}, (0.3, 2.9, -1.0, 4.0)),
    "cone": ({"R": 2.0, "alpha": 0.4}, (0.3, 2.9, 0.0, 3.0)),
    "sphere": ({"R": 3.0}, (0.3, 2.9, -0.7, 1.2)),
    "torus": ({"R": 5.0, "r": 1.0}, (0.3, 2.9, 4.0, 7.0)),
}


def test_a_net_between_any_two_parameters_is_the_same_polynomials():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(5, 4, 3, 4))
    a, b = np.array([0.0, 0.2, 0.5, 0.0, 0.3]), np.array([1.0, 0.7, 1.0, 0.4, 0.9])
    for axis in (1, 2):
        assert np.allclose(between(P, axis, a, b), restricted(P, axis, a, b), atol=1e-13)
    # beyond the ends, and from there back to the whole
    lo, hi = np.full(5, -0.4), np.full(5, 1.3)
    wide = between(P, 1, lo, hi)
    assert np.allclose(between(wide, 1, (0.0 - lo) / (hi - lo), (1.0 - lo) / (hi - lo)), P)


@pytest.mark.parametrize("kind", KINDS)
def test_cells_of_an_elementary_surface_also_beyond_its_patches(kind):
    sizes, box = KINDS[kind]
    prm = {**FRAME, **sizes}
    face = AnalyticFace(kind, prm, prm, None)
    made = BRepBuilderAPI_MakeFace(to_geom(face), *box, 1e-7).Face()
    fp = face_patches(ShapeHandle.from_shape(made, kind), 0)
    net = FaceNet.of(fp)
    u0, u1, v0, v1 = box
    rng = np.random.default_rng(5)
    at = np.column_stack([rng.uniform(u0 - 0.05, u1 + 0.05, 60),
                          rng.uniform(v0 - 0.05, v1 + 0.05, 60)])  # fmt: skip
    rect = np.repeat(at, 2, axis=1) + [-0.01, 0.02, -0.01, 0.02]
    c = cells_there(net, rect, beyond=True)
    for i, j in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
        got = c.P[:, i, j, :3] / c.P[:, i, j, 3:]
        want = eval_primitive(kind, prm, rect[:, 1 if i else 0], rect[:, 3 if j else 2])
        assert np.abs(got - want).max() < 1e-9
    # rectangles as the subdivision counts them, each on one patch, and back
    x = np.sort(rng.uniform(0.0, 1.0, (50, 2, 2)), axis=2).reshape(50, 4)
    r = fp.rect[rng.integers(0, len(fp.rect), 50)]
    one = r[:, [0, 0, 2, 2]] + x * (r[:, [1, 1, 3, 3]] - r[:, [0, 0, 2, 2]])
    assert np.allclose(fp.linear(fp.native(one)), one, atol=1e-12)
    assert kind == "plane" or np.abs(fp.native(one) - one).max() > 1e-4


def test_where_a_surface_ends_its_cells_are_cut_off():
    fp = face_patches(ShapeHandle.from_shape(_wall(0.0, lambda s: 0.0), "wall"), 0)
    c = cells_there(FaceNet.of(fp), np.array([[-0.1, 0.1, 1.0, 1.1]]), beyond=False)
    x = c.X[0][:, 0]
    assert x.min() == pytest.approx(0.0, abs=1e-12)
    assert x.max() == pytest.approx(0.1, abs=1e-12)


def test_the_shift_is_that_of_the_nearest_point_of_the_outline():
    # a long edge along x and a short one that leaves its beginning at 30 degrees
    t = np.linspace(0.0, 1.0, POINTS)[:, None]
    long, short = t * [100.0, 0.0, 0.0], t * [0.5 * math.cos(math.pi / 6), 0.25, 0.0]
    P = np.stack([long, short])
    shift = np.stack(
        [np.hstack([1.0 + 0.01 * long[:, :1], 0.0 * t]), np.hstack([0.0 * t, 5.0 + t])]
    )
    place = Place(P, shift, cKDTree(P.reshape(-1, 3)), False)
    # 0.3 along the long edge, whose next point is at 0.78, between it and the short one's points
    at = np.array([[0.3, 0.01, 0.0], [0.3, 0.16, 0.0], [50.3, -2.0, 1.0], [200.0, 0.0, 0.0]])
    got = place(at)
    assert np.allclose(got[0], [1.003, 0.0])
    s = (0.3 * math.cos(math.pi / 6) + 0.16 * 0.5) / 0.5
    assert np.allclose(got[1], [0.0, 5.0 + s])
    assert np.allclose(got[2], [1.503, 0.0])
    assert np.allclose(got[3], [2.0, 0.0])
    assert place(np.zeros((0, 3))).shape == (0, 2)


# --- a sliver between a plane that stays one and a free face -------------------------------------
LENGTH, SLOPE, CM = 10.0, 2.6e-4, 1e-3
ASIDE = 0.0015  # what the outline of the plane is moved by in its surface


def _spline(P, u, v):
    """A bilinear B-spline surface with the ranges ``u``, ``v``."""
    A = TColgp_Array2OfPnt(1, 2, 1, 2)
    for i in (0, 1):
        for j in (0, 1):
            A.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[i][j])))
    knots = []
    for r in (u, v):
        k, m = TColStd_Array1OfReal(1, 2), TColStd_Array1OfInteger(1, 2)
        for n in (0, 1):
            k.SetValue(n + 1, float(r[n]))
            m.SetValue(n + 1, 2)
        knots.append((k, m))
    return Geom_BSplineSurface(A, knots[0][0], knots[1][0], knots[0][1], knots[1][1], 1, 1)


def _trimmed(surface, corners, first=0):
    """The face of ``surface`` within the polygon ``corners`` of its parameters, whose edges are
    built from the corner ``first`` on, each with its length as range."""
    wire, n = BRepBuilderAPI_MakeWire(), len(corners)
    for k in range(first, first + n):
        a, b = (gp_Pnt2d(*map(float, corners[i % n])) for i in (k, k + 1))
        wire.Add(BRepBuilderAPI_MakeEdge(GCE2d_MakeSegment(a, b).Value(), surface).Edge())
    face = BRepBuilderAPI_MakeFace(surface, wire.Wire(), True).Face()
    breplib.BuildCurves3d(face)
    return face


def _wall(y, width):
    """A slanted face over the parameters (s, h), its lower edge ``width(s)`` beside ``y``."""
    c, s = math.cos(1.35), math.sin(1.35)
    foot = [np.array([x, y + width(x), 0.0]) for x in (0.0, LENGTH)]
    P = [[f, f + np.array([0.0, 4.0 * c, 4.0 * s])] for f in foot]
    return BRepBuilderAPI_MakeFace(_spline(P, (0.0, LENGTH), (0.0, 4.0)), 1e-7).Face()


def _sliver(floor, y, width, first=0):
    corners = [(0.0, y), (0.0, -5.0), (LENGTH, -5.0), (LENGTH, y)]
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for f in (_trimmed(floor, corners, first), _wall(y, width)):
        b.Add(c, f)
    return ShapeHandle.from_shape(c, "sliver")


def _verdict(res, base, face, **kw):
    rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base, refits={0: face}, **kw)
    return hull_stage(res, rel, 1.0, [(0, 1)], [], SIParams(clear_margin=CM), lambda: None, {})


def _opens(s):
    return SLOPE * s


@pytest.fixture(scope="module")
def floor():
    prm = {"O": np.zeros(3), "z": np.array([0.0, 0.0, 1.0]), "x": np.array([1.0, 0.0, 0.0])}
    face = AnalyticFace("plane", prm, prm, None)
    P = [[(0.0, -5.0, 0.0), (0.0, 1.0, 0.0)], [(LENGTH, -5.0, 0.0), (LENGTH, 1.0, 0.0)]]
    return face, _sliver(_spline(P, (0.0, LENGTH), (-5.0, 1.0)), 0.0, _opens)


@pytest.mark.parametrize("wider", [1.002, 0.998])
def test_a_sliver_of_the_reference_is_found_beside_an_outline_that_moved(floor, wider):
    face, base = floor
    res = _sliver(to_geom(face), ASIDE, lambda s: wider * SLOPE * s)
    out = _verdict(res, base, face)
    assert not out["open"]
    (rec,) = out["reference_contacts"]
    assert rec["cells"] > 0
    lo, hi = rec["box_mm"]
    assert lo[0] < 0.01
    assert CM / SLOPE - 0.1 < hi[0] < 0.6 * LENGTH  # and no farther than cells that small reach


def test_a_sliver_that_closes_where_the_reference_is_open_stays_open(floor):
    face, base = floor
    res = _sliver(to_geom(face), ASIDE, lambda s: SLOPE * (LENGTH - s))
    out = _verdict(res, base, face)
    assert out["open"]
    assert not out["reference_contacts"]


def test_the_edges_may_be_numbered_otherwise(floor):
    face, base = floor
    res = _sliver(to_geom(face), ASIDE, _opens, first=1)
    ends = [[_ends(h, e) for e in range(4)] for h in (base, res)]
    order = tuple(min(range(4), key=lambda k, a=a: np.abs(ends[1][k] - a).max()) for a in ends[0])
    assert order != (0, 1, 2, 3)
    m = order + tuple(range(4, len(base.index.edges)))
    assert _verdict(res, base, face, edge_map=m)["reference_contacts"]
    wrong = tuple((k + 1) % 4 for k in order) + m[4:]
    assert _verdict(res, base, replace(face), edge_map=wrong)["open"]


def _ends(handle, e):
    from reshape.kernel.curvehull import edge_polyline

    P = edge_polyline(handle, e, 1e-3).points[[0, -1]]
    return P[np.lexsort(np.round(P, 2).T)]
