"""S4 beside a shared edge (report 37): proven polylines, long cells, the band of the tolerance."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom import Geom_BezierSurface
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.kernel.curvehull import edge_polyline
from reshape.kernel.selfint import SIGeometry
from reshape.validation.hullcells import _Cells
from reshape.validation.hullsep import CLEAR, HullSeparation
from reshape.validation.hullstage import hull_stage
from reshape.validation.selfint import SIParams
from reshape.validation.sharedband import TIGHT_MM, Boundary, tight_band


def _far(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Distance of each point of ``X`` from the polyline ``P``."""
    a, d = P[:-1], np.diff(P, axis=0)
    r = X[:, None] - a
    t = np.clip(np.einsum("nkj,kj->nk", r, d) / np.einsum("kj,kj->k", d, d), 0.0, 1.0)
    return np.linalg.norm(r - t[..., None] * d, axis=2).min(1)


def test_an_edge_lies_within_the_sag_of_its_polyline():
    # a nearly straight, slightly wavy edge, as a morph leaves them: OpenCascade's sampler gave
    # polylines up to 117 times the deflection asked for away (SimJEB 518)
    x = np.linspace(0.0, 40.0, 161)
    pts = TColgp_Array1OfPnt(1, len(x))
    for i, s in enumerate(x):
        y = 2e-3 * math.sin(1.3 * s) + 6e-3 * math.exp(-(((s - 27.0) / 0.8) ** 2))
        pts.SetValue(i + 1, gp_Pnt(float(s), y, 0.0))
    curve = GeomAPI_PointsToBSpline(pts).Curve()
    h = ShapeHandle.from_shape(BRepBuilderAPI_MakeEdge(curve).Edge(), "e")
    t = np.linspace(curve.FirstParameter(), curve.LastParameter(), 4001)
    X = np.array([curve.Value(float(s)).Coord() for s in t])
    for sag in (5e-3, 1e-3, 5e-5):
        line = edge_polyline(h, 0, sag)
        assert _far(line.points, X).max() <= line.sag <= sag


def test_the_trimming_polygon_holds_its_bound():
    # the pcurve of a cylinder cut by an oblique plane, against the polygon's own sag
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
    from OCC.Core.gp import gp_Dir, gp_Pln

    pln = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 6), gp_Dir(0.5, 0.2, 1.0))).Face()
    half = BRepPrimAPI_MakeHalfSpace(pln, gp_Pnt(0, 0, 0)).Solid()
    h = ShapeHandle.from_shape(
        BRepAlgoAPI_Common(BRepPrimAPI_MakeCylinder(5.0, 12.0).Shape(), half).Shape(), "c"
    )
    k = h.index.surface_types.index("cylinder")
    fp = face_patches(h, k)
    face = h.index.face(h.index.faces[k])
    for e, fs in enumerate(h.index.edge_faces):
        if len(set(fs)) != 2 or k not in fs:
            continue
        c, f, last = BRep_Tool.CurveOnSurface(h.index.edge(h.index.edges[e]), face)
        at = (c.Value(float(s)) for s in np.linspace(f, last, 997))
        X = np.array([[q.X(), q.Y()] for q in at])
        a, d = fp.trim[:, 0], fp.trim[:, 1] - fp.trim[:, 0]
        r = X[:, None] - a
        L2 = np.maximum(np.einsum("kj,kj->k", d, d), 1e-300)
        t = np.clip(np.einsum("nkj,kj->nk", r, d) / L2, 0.0, 1.0)
        off = np.linalg.norm(r - t[..., None] * d, axis=2) - fp.tsag
        assert off.min(1).max() <= 1e-12
    assert fp.tsag.max() * 5.0 < TIGHT_MM


def test_a_cell_beside_a_curved_edge_is_within_the_radius_claimed():
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.2, 400)
    edge = 5.0 * np.column_stack([np.cos(t), np.sin(t), 0.1 * t])
    b = Boundary([edge], 1e-4, 0.05)
    nets, rect = [], []
    for _ in range(200):  # patches along the arc, of many lengths and widths
        s0, ds, w = rng.uniform(0.1, 0.6), 10 ** rng.uniform(-3, -0.3), 10 ** rng.uniform(-4, 0)
        s = np.linspace(s0, s0 + ds, 4)
        mid = 5.0 * np.column_stack([np.cos(s), np.sin(s), 0.1 * s])
        nets.append(np.stack([np.column_stack([mid + [0, 0, z], np.ones(4)]) for z in (0.0, w)], 1))
        rect.append([0.0, 1.0, 0.0, 1.0])
    c = _Cells.of(np.array(nets), np.array(rect), np.zeros((len(nets), 2)))
    got = b.beside(c, None, 0)
    assert 20 < got.in_band.sum() < 180
    far = np.array([_far(edge, X).max() for X in c.X])  # the hull's farthest point is a control one
    assert (far[got.in_band] <= b.band).all()


@pytest.mark.parametrize("shape", ["box", "cylinder"])
def test_faces_at_an_edge_are_told_apart_down_to_the_tolerance(shape):
    # a straight edge and a round one, down to 0.0005 mm of it. Cells quartered in u and v
    # needed more than 330 000 tests for the box and were still undecided
    box = shape == "box"
    s = BRepPrimAPI_MakeBox(100.0, 60.0, 20.0) if box else BRepPrimAPI_MakeCylinder(5.0, 20.0)
    h = ShapeHandle.from_shape(s.Shape(), "s")
    hs = HullSeparation(h)
    e, (a, b) = next((e, sorted(set(f))) for e, f in enumerate(h.index.edge_faces)
                     if len(set(f)) == 2)  # fmt: skip
    st, info = hs.pair(a, b, 1e-3, edges=[e], vertices=list(hs.corners(a, b).values()),
                       band=TIGHT_MM, near=1.0, work_cap=60_000, time_cap_s=30)  # fmt: skip
    assert st == CLEAR, info


def test_the_band_of_the_tolerance_follows_the_edges_tolerance_and_angle():
    assert tight_band(0.0, math.pi / 2) == TIGHT_MM
    # one tolerance, several places of an edge; where the angle is not known: as if it were flat
    got = tight_band(0.005, np.array([math.pi, math.pi / 3, math.nan]))
    assert got == pytest.approx([0.01001 / 0.75, 0.02002, 0.01001 / 0.75])
    # an angle of nothing is not an unknown one: two faces on top of each other
    assert tight_band(0.005, 0.0) == pytest.approx(0.01001 / math.sin(math.radians(0.25)))


def _corner(gap):
    """Two strips sewn along x = 0, the second ``gap(x)`` above the first."""
    sew = BRepBuilderAPI_Sewing(1e-6)
    t = np.linspace(0.0, 1.0, 5)
    B = np.array([[math.comb(4, i) * x**i * (1 - x) ** (4 - i) for i in range(5)] for x in t])
    for z in (np.zeros(5), np.linalg.solve(B, [gap(x) for x in t])):
        P = TColgp_Array2OfPnt(1, 5, 1, 2)
        for i in range(5):
            for j, y in enumerate((-0.5, 0.5)):
                P.SetValue(i + 1, j + 1, gp_Pnt(float(t[i]), y, float(z[i])))
        sew.Add(BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face())
    sew.Perform()
    return ShapeHandle.from_shape(sew.SewedShape(), "strips")


def test_a_contact_close_beside_the_shared_edge_is_not_passed():
    # the faces cross again 0.02 mm from their edge: far outside what the edge's tolerance
    # explains, though inside the 0.05 mm that were passed until report 37. One reference has no
    # such contact (the pair is new), one has it too (a contact of the reference: warned)
    def crossing(x):
        return 2.0 * x * (x - 0.02)

    res = _corner(crossing)
    adj = SIGeometry(res).adjacency()
    assert list(adj[0]) == [(0, 1)]
    for ref, inherited in ((lambda x: 2.0 * x * (x + 0.5), False), (crossing, True)):
        rel = SimpleNamespace(cache={"adj": adj}, base=_corner(ref))
        out = hull_stage(res, rel, 1.0, [], [(0, 1)], SIParams(), lambda: None, {})
        assert not out["adjacent_cleared"]
        assert bool(out["reference_contacts"]) == inherited
        if not inherited:
            (rec,) = out["open"]
            assert rec["faces"] == [1, 2]
            assert rec["meeting"]["point"][0] == pytest.approx(0.02, abs=1e-6)
            assert rec["meeting"]["reference_gap_mm"] > 1e-3


def test_the_last_open_pair_may_use_what_the_others_left(monkeypatch):
    # report 38: the limit per pair protects the other pairs; for the only one left, what counts
    # is the limit of the whole check, and beyond that nothing is passed
    from reshape.validation import hullstage

    res = _corner(lambda x: 2.0 * x * (x + 0.05))
    rel = SimpleNamespace(cache={"adj": SIGeometry(res).adjacency()}, base=res,
                          loose=frozenset((0, 1)))  # fmt: skip

    def check(times=1, **kw):
        return hull_stage(res, rel, 1.0, [], times * [(0, 1)], SIParams(), lambda: None, {}, **kw)

    needs = check()["work"]
    monkeypatch.setattr(hullstage, "FIRST_WORK", needs // 8)
    monkeypatch.setattr(hullstage, "HULL_PAIR_WORK", needs // 3)
    capped = check()
    assert not capped["adjacent_cleared"]
    assert capped["open"][0]["why"] == "work cap"
    assert check(lone=True)["adjacent_cleared"] == [(0, 1)]
    assert not check(times=2, lone=True)["adjacent_cleared"]  # two are left
    monkeypatch.setattr(hullstage, "HULL_WORK", needs // 2)
    assert not check(lone=True)["adjacent_cleared"]
