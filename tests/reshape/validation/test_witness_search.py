# ruff: noqa: PT018
"""The search for a common point of two faces that the exact check left open (S4, 1.5;
``validation.witness``): what it finds, a near-contact it can only state, and how far a point is
from an edge."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, topods

from reshape.kernel import ShapeHandle
from reshape.kernel.selfint import SIGeometry
from reshape.validation.hullsep import UNDECIDED, HullSeparation
from reshape.validation.selfint import SIParams
from reshape.validation.witness import Edges, pair_witnesses, polyline_distance


def _faces(shape):
    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(topods.Face(exp.Current()))
        exp.Next()
    return out


def _compound(*faces):
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    for f in faces:
        b.Add(comp, f)
    return ShapeHandle.from_shape(comp, "test", prefix="res")


def _top_bottom(h: ShapeHandle, z_top: float, z_bot: float) -> tuple[int, int]:
    geo = SIGeometry(h)
    zs = []
    for k in range(len(h.index.faces)):
        u0, u1, v0, v1 = geo.bounds(k)
        zs.append(geo.evaluate(k, np.array([[0.5 * (u0 + u1), 0.5 * (v0 + v1)]]))[0][0, 2])
    top = int(np.argmin(np.abs(np.array(zs) - z_top)))
    bot = int(np.argmin(np.abs(np.array(zs) - z_bot)))
    return min(top, bot), max(top, bot)


def _search(h, i, j):
    st, info = HullSeparation(h).pair(i, j, 1e-3, time_cap_s=30, work_cap=200_000)
    assert st == UNDECIDED
    return pair_witnesses(h, SIGeometry(h), [(i, j)], {(i, j): info["seeds"]}, {}, SIParams(), {},
                          lambda: None)  # fmt: skip


def test_witness_search_finds_crossing_faces():
    # a thin plate whose top face crosses the inside of a box's top face: they meet inside both
    a = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 2).Shape())
    b = _faces(BRepPrimAPI_MakeBox(gp_Pnt(2, 2, 1), 6, 6, 2).Shape())
    h = _compound(*a, *b)
    geo = SIGeometry(h)

    # top face of a (z = 2) and a side face of b (x = 2, z in [1, 3]) cross along z = 2
    def centre(k):
        u0, u1, v0, v1 = geo.bounds(k)
        return geo.evaluate(k, np.array([[0.5 * (u0 + u1), 0.5 * (v0 + v1)]]))[0][0]

    top = next(k for k in range(6) if abs(centre(k)[2] - 2.0) < 1e-9)
    side = next(k for k in range(6, 12) if abs(centre(k)[0] - 2.0) < 1e-9)
    i, j = min(top, side), max(top, side)
    out = _search(h, i, j)
    assert out["witnesses"], out
    w = out["witnesses"][0]
    assert w["margin"] <= 1e-5 and abs(w["witness"][2] - 2.0) < 1e-6


def test_witness_search_certifies_a_near_contact_without_a_witness():
    # two plates 0.5 um apart: closer than the clear margin, never touching
    top = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0.0005), 10, 10, 1).Shape())
    bot = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, -1), 10, 10, 1).Shape())
    h = _compound(*top, *bot)
    i, j = _top_bottom(h, 0.0005, 0.0)
    out = _search(h, i, j)
    assert not out["witnesses"]
    (near,) = out["near"].values()
    assert near["distance_mm"] == pytest.approx(5e-4, abs=1e-9)


def test_witness_edge_distances_use_segments_not_vertices():
    # a gently curved or straight edge is a sparse polyline: a point on the edge can be far
    # from every vertex (0.11 mm on a NACA trailing edge made two adjacent faces that meet on
    # their shared edge look like a crossing beyond the band)
    seg = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    assert polyline_distance([seg], np.array([5.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-12)
    assert polyline_distance([seg], np.array([5.0, 3.0, 4.0])) == pytest.approx(5.0)
    assert polyline_distance([seg[:1]], np.array([3.0, 4.0, 0.0])) == pytest.approx(5.0)
    h = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 2).Shape(), "test", prefix="res")
    geo = SIGeometry(h)
    top = next(
        k
        for k in range(len(h.index.faces))
        if abs(geo.evaluate(k, np.array([[0.5 * sum(geo.bounds(k)[:2]),
                                          0.5 * sum(geo.bounds(k)[2:])]]))[0][0, 2] - 2.0) < 1e-9
    )  # fmt: skip
    edges = Edges(h, {})
    assert edges.beside(top, np.array([5.0, 5e-5, 2.0])) is not None  # by the edge's middle
    assert edges.beside(top, np.array([5.0, 5.0, 2.0])) is None


def _dented(middle, half: float, deep: float) -> ShapeHandle:
    """A shallow bowl of 100 x 100 mm (0.02 mm per 10 mm squared) with a dent of a few ``half``."""
    knots = [np.sort(np.r_[[0.0] * 4, 25.0, x + half * np.arange(-2, 3), 75.0, [100.0] * 4])
             for x in middle]  # fmt: skip
    x, y = (np.array([t[i + 1 : i + 4].mean() for i in range(len(t) - 4)]) for t in knots)
    X, Y = np.meshgrid(x, y, indexing="ij")
    Z = 0.002 * ((X - 50.0) ** 2 + (Y - 50.0) ** 2)
    Z[np.abs(x - middle[0]).argmin(), np.abs(y - middle[1]).argmin()] -= deep
    poles = TColgp_Array2OfPnt(1, len(x), 1, len(y))
    for (i, j), z in np.ndenumerate(Z):
        poles.SetValue(i + 1, j + 1, gp_Pnt(float(x[i]), float(y[j]), float(z)))
    K, M = [], []
    for t in knots:
        at, n = np.unique(t, return_counts=True)
        K.append(TColStd_Array1OfReal(1, len(at)))
        M.append(TColStd_Array1OfInteger(1, len(at)))
        for i, (a, m) in enumerate(zip(at, n, strict=True)):
            K[-1].SetValue(i + 1, float(a))
            M[-1].SetValue(i + 1, int(m))
    surface = Geom_BSplineSurface(poles, *K, *M, 3, 3)
    return _compound(BRepBuilderAPI_MakeFace(surface, 1e-7).Face())


def test_the_foot_on_a_narrow_dent_is_found_from_known_parameters():
    """OpenCascade's search gives points *of* the face a distance of up to 0.15 mm from it."""
    middle, half = np.array([33.7, 20.557]), 0.024
    geo = SIGeometry(_dented(middle, half, 0.3375))
    uv = middle + np.random.default_rng(0).uniform(-half, half, (60, 2))
    points = [geo.value(0, *q) for q in uv]
    alone = [geo.foot(0, p).dist for p in points]
    assert max(alone) > 0.01
    feet = [geo.foot(0, p, q) for p, q in zip(points, uv, strict=True)]
    assert max(f.dist for f in feet) < 1e-9
    # a point beside the sheet has its foot on the outline: there the kernel's answer stands
    beside = np.array([150.0, 50.0, 5.0])
    assert geo._foot_from(0, beside, (90.0, 50.0)) is None
    assert geo.foot(0, beside, (90.0, 50.0)).dist == geo.foot(0, beside).dist > 50.0
