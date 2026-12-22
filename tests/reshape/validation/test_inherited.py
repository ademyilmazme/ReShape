"""Contacts of the reference are told cell by cell (report 37, S4-G)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import Geom_BezierSurface
from OCC.Core.gp import gp_Pln, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.kernel import ShapeHandle
from reshape.kernel.selfint import SIGeometry
from reshape.validation.exact import exact_stages
from reshape.validation.facesep import face_stage
from reshape.validation.hullsep import HullSeparation, hull_stage
from reshape.validation.selfint import SIParams

CM = 1e-3
D = 14  # degree of the strips
WIDTH = 0.1


def _bernstein(t):
    return np.array([[math.comb(D, i) * x**i * (1 - x) ** (D - i) for i in range(D + 1)]
                     for x in t])  # fmt: skip


def _strip(xz):
    """The curve ``xz(t)``, as a polynomial of degree ``D``, swept over ``WIDTH`` in y."""
    t = 0.5 - 0.5 * np.cos(np.pi * (np.arange(D + 1) + 0.5) / (D + 1))  # Chebyshev's
    Q = np.linalg.solve(_bernstein(t), np.array([xz(x) for x in t]))
    P = TColgp_Array2OfPnt(1, D + 1, 1, 2)
    for i, (x, z) in enumerate(Q):
        for j in (0, 1):
            P.SetValue(i + 1, j + 1, gp_Pnt(float(x), j * WIDTH, float(z)))
    return BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face()


def _shape(*curves):
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for x in curves:
        b.Add(c, _strip(x) if callable(x) else x)
    return ShapeHandle.from_shape(c, "strips")


def _flat(t):
    return 2.0 * t, 0.0


def _touching(depth):
    """Above the flat strip, on it at t = 0.2, and ``depth`` lower around t = 0.8."""
    def curve(t):
        z = 4.0 * (t - 0.2) ** 2 - depth * ((t - 0.2) / 0.6) ** 2 * (1 - 25 * (t - 0.8) ** 2)
        return 2.0 * t, z

    return curve


def _pairs(res, base, **kw):
    rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base, **kw)
    p = SimpleNamespace(clear_margin=CM, rho_h=1.0)
    return hull_stage(res, rel, None, [(0, 1)], [], p, lambda: None, None)


def test_a_contact_of_the_reference_is_set_aside():
    base = _shape(_flat, _touching(0.0))
    out = _pairs(_shape(_flat, _touching(0.0)), base)
    assert not out["open"]
    (rec,) = out["reference_contacts"]
    assert rec["cells"] > 0
    lo, hi = rec["box_mm"]
    assert 0.3 < lo[0] < 0.4 < hi[0] < 0.5


def test_a_new_crossing_of_faces_that_touch_elsewhere_on_the_reference_is_found():
    # one box around everything open also covers the new crossing: excused until 1.4
    base = _shape(_flat, _touching(0.0))
    out = _pairs(_shape(_flat, _touching(1.6)), base)
    assert not out["reference_contacts"]
    assert not out["non_adjacent_cleared"]
    (rec,) = out["open"]
    assert rec["meeting"]["reference_gap_mm"] > 0.1
    assert rec["meeting"]["point"][0] > 0.8


def test_without_correspondence_nothing_is_inherited():
    base = _shape(_flat, _touching(0.0))
    res = _shape(_flat, _touching(0.0))
    planes = [BRepBuilderAPI_MakeFace(gp_Pln(), 0.0, 2.0, 0.0, WIDTH).Face() for _ in range(2)]
    other = _shape(*planes)  # the same place, in other parameters
    for out in (_pairs(res, base, loose=frozenset({1})), _pairs(res, other)):
        assert not out["reference_contacts"]
        (rec,) = out["open"]
        assert "not established" in rec["reference"]


def test_a_crossing_without_correspondence_is_neither_a_witness_nor_inherited():
    res, base = _shape(_flat, _touching(1.6)), _shape(_flat, lambda t: (2.0 * t, 1.0 + t))
    p = SIParams(clear_margin=CM)
    for loose, verdict in ((frozenset(), "intersecting"), (frozenset({0}), "inconclusive")):
        rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base, loose=loose)
        hs = HullSeparation(res)
        got, out = exact_stages(res, rel, None, set(), p, lambda: None, {}, [], {}, [(0, 1)], [],
                                [], 20.0, hs, SIGeometry(res), SIGeometry(base))  # fmt: skip
        assert got == verdict, out["reasons"]
        assert bool(out["witnesses"]) != bool(loose)
        if loose:
            assert "not known" in out["near_contacts"][0]["how"]


def _loops(a, b):
    """A strip along a wave of two periods that meets itself in the first one when ``a``, in the
    second one when ``b`` (a prolate cycloid: loops where the radius exceeds the pitch)."""
    def curve(t):
        w = 1.0 / (1.0 + math.exp(-16.0 * (t - 0.5)))
        r = (1 - w) * (1.6 if a else 0.5) + w * (1.6 if b else 0.5)
        q = 4.0 * math.pi * t
        return q + r * math.sin(q), r * math.cos(q)

    return curve


@pytest.mark.parametrize(("res", "base", "verdict"), [
    ((True, False), (True, False), "reference"),
    ((True, True), (True, False), "open"),
    ((True, True), (True, True), "reference"),
    ((False, True), (True, False), "open"),
    ((False, False), (True, False), "cleared"),
])  # fmt: skip
def test_every_contact_within_a_face_is_compared(res, base, verdict):
    out = face_stage(_shape(_loops(*res)), _shape(_loops(*base)), [0], CM, lambda: None)
    got = {"cleared": out["cleared"], "open": out["open"], "reference": out["reference_contacts"]}
    assert [k for k, v in got.items() if v] == [verdict], got
