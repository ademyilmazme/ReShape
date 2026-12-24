"""Pairs of faces that an intersection test gets wrong easily, judged by the exact stages of S4 as
a whole (report 37). ``never clear`` is the point: ``intersecting`` where the common point is
evidence enough, else ``inconclusive``."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.Geom import Geom_BezierSurface, Geom_CylindricalSurface, Geom_SphericalSurface
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.kernel import ShapeHandle
from reshape.kernel.selfint import SIGeometry
from reshape.validation import exact, hullstage
from reshape.validation.selfint import SIParams
from reshape.validation.sharedband import TIGHT_MM, TOUCH_MM, Boundary, band_sag

CM = 1e-3
UP = gp_Dir(0, 0, 1)


def _shape(*faces) -> ShapeHandle:
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for f in faces:
        b.Add(c, f)
    return ShapeHandle.from_shape(c, "pair")


def _plane(hole: tuple[float, float, float] | None = None):
    pln = gp_Pln(gp_Pnt(0, 0, 0), UP)
    if hole is None:
        return BRepBuilderAPI_MakeFace(pln, -5.0, 5.0, -5.0, 5.0).Face()
    x, y, r = hole
    ring = gp_Circ(gp_Ax2(gp_Pnt(x, y, 0), UP), r)
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(ring).Edge()).Wire()
    make = BRepBuilderAPI_MakeFace(pln, -5.0, 5.0, -5.0, 5.0)
    make.Add(wire.Reversed())
    return make.Face()


def _graph(f, d: int = 4):
    """The surface ``z = f(x, y)`` over [-2, 2]^2, ``f`` a polynomial of degree at most ``d``."""
    t = np.linspace(0, 1, d + 1)
    B = np.array([[math.comb(d, i) * x**i * (1 - x) ** (d - i) for i in range(d + 1)] for x in t])
    Z = np.array([[f(4 * a - 2, 4 * b - 2) for b in t] for a in t])
    Q = np.linalg.solve(B, np.linalg.solve(B, Z).T).T
    P = TColgp_Array2OfPnt(1, d + 1, 1, d + 1)
    for i in range(d + 1):
        for j in range(d + 1):
            P.SetValue(i + 1, j + 1, gp_Pnt(4 * i / d - 2, 4 * j / d - 2, float(Q[i, j])))
    return BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face()


def _sphere(z: float, r: float = 3.0):
    """A whole sphere with its south pole (where the parametrisation collapses) at height z."""
    ax = gp_Ax3(gp_Pnt(0.3, -0.4, z + r), UP)
    return BRepBuilderAPI_MakeFace(Geom_SphericalSurface(ax, r), 1e-7).Face()


def _cylinder(z: float, r: float = 2.0):
    """A cylinder along y with its seam line at height z."""
    ax = gp_Ax3(gp_Pnt(0.1, -3, z + r), gp_Dir(0, 1, 0), gp_Dir(0, 0, -1))
    return BRepBuilderAPI_MakeFace(Geom_CylindricalSurface(ax, r), 0.0, 2 * math.pi, 0.0, 6.0,
                                   1e-7).Face()  # fmt: skip


def _judge(res: ShapeHandle, base: ShapeHandle):
    rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base)
    out = exact.exact_check(res, rel, [], [(0, 1)], SIParams(clear_margin=CM), lambda: None, 20.0,
                            base_geo=SIGeometry(base))  # fmt: skip
    return out["verdict"], out


def _bowl(z):
    return _graph(lambda x, y: z + 0.1 * (x - 0.3) ** 2 + 0.1 * (y + 0.2) ** 2)


BASE = _shape(_plane(), _bowl(1.0))


@pytest.mark.parametrize(("make", "gap", "verdict"), [
    (_bowl, 1.02e-3, "clear"),
    (_sphere, 1.02e-3, "clear"),
    (_cylinder, 1.02e-3, "clear"),
    (_bowl, 5e-4, "inconclusive"),  # apart, but by less than the margin asked for
    (_sphere, 5e-4, "inconclusive"),
    (_bowl, 1e-9, "never clear"),
    (_bowl, 0.0, "never clear"),  # touches at one point
    (_sphere, 0.0, "never clear"),  # ... at its pole
    (_cylinder, 0.0, "never clear"),  # ... along its seam
    (_bowl, -1e-9, "never clear"),  # a loop of radius 1e-4 mm
    (_bowl, -1e-5, "never clear"),  # 0.01 mm
    (_sphere, -1e-4, "intersecting"),
    (_cylinder, -1e-4, "intersecting"),
])  # fmt: skip
def test_gaps_contacts_and_small_loops(make, gap, verdict):
    got, out = _judge(_shape(_plane(), make(gap)), _shape(_plane(), make(1.0)))
    if verdict == "never clear":
        assert got != "clear", out["reasons"]
    else:
        assert got == verdict, out["reasons"]


@pytest.mark.parametrize("f", [
    lambda x, y: (x - 0.3) ** 3,  # crosses along a line with the same tangent plane there
    lambda x, y: 0.2 * (x - 0.3) ** 2 - 0.2 * (y + 0.1) ** 2,  # a saddle: two lines
    lambda x, y: 0.05 * (x - 0.3) ** 2 * (1 + y * y),  # touches along a whole line
])  # fmt: skip
def test_crossings_and_contacts_with_a_common_tangent_plane_are_never_clear(f):
    got, out = _judge(_shape(_plane(), _graph(f)), BASE)
    assert got != "clear", out["reasons"]


@pytest.mark.parametrize(("hole", "verdict"), [
    ((0.3, -0.2, 0.8), "clear"),  # the loop of radius 0.707 lies wholly in the hole
    ((0.3, -0.2, 0.6), "intersecting"),
    ((0.42, -0.2, 0.8), "intersecting"),  # only a sickle 0.03 mm wide is left of it
])  # fmt: skip
def test_the_trimming_curves_decide_where_the_faces_are(hole, verdict):
    got, out = _judge(_shape(_plane(hole), _bowl(-0.05)), _shape(_plane(hole), _bowl(1.0)))
    assert got == verdict, out["reasons"]


def test_the_sampled_rule_looks_only_at_what_is_left_open(monkeypatch):
    asked = []

    def component_check(_shape, faces, pairs, *_a, **_k):
        asked.append((faces, pairs))
        return {("pair", *ij): ("clear", None, "") for ij in pairs}

    monkeypatch.setattr(exact, "component_check", component_check)
    assert _judge(_shape(_plane(), _bowl(0.5)), BASE)[0] == "clear"
    assert not asked
    # the same pair without any work allowed: that samples find nothing does not clear it
    monkeypatch.setattr(hullstage, "HULL_WORK", 0)
    got, out = _judge(_shape(_plane(), _bowl(0.5)), BASE)
    assert got == "inconclusive"
    assert asked == [([], [(0, 1)])]
    assert out["sampled_search"]["n_pairs_checked"] == 1


def test_the_rule_that_stops_at_a_common_point_completes_the_one_that_passes():
    # a cell that ends just inside the band is passed, a contact just outside stops the pair; no
    # place is left between them, where neither did and the work budget was used up
    for band in (TIGHT_MM, 0.01, 0.8):
        sag = band_sag(band)
        assert 0 < sag <= 0.1 * band
        b = Boundary([np.array([[0.0, 0, 0], [0, 5, 0]])], sag, band)
        d = np.array([0.5 * band, band - TOUCH_MM - 1.001 * sag, band - TOUCH_MM - 0.999 * sag])
        assert b.beyond(np.c_[d, np.full(3, 2.5), np.zeros(3)]).tolist() == [False, False, True]
