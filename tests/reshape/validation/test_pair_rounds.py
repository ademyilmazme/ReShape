"""The subdivision of a face pair (S4): outlines searched in strips, which cell is halved, when a
common point is looked for, and contacts at the rim of what an edge's tolerance leaves open."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.Geom import Geom_BezierSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.validation import hullcells, hullsep, trimdomain
from reshape.validation.hullcells import _Cells, gaps, separation
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation
from reshape.validation.hullstage import hull_stage
from reshape.validation.selfint import SIParams
from reshape.validation.sharedband import TOUCH_MM, Boundary, band_sag, touching
from reshape.validation.trimdomain import Outline, _crossings, _passes

RNG = np.random.default_rng(11)
START = RNG.bit_generator.state


@pytest.fixture(autouse=True)
def _same_numbers():
    """In every test, whichever ran before it."""
    RNG.bit_generator.state = START


def _outline(n: int, grow: float) -> Outline:
    ang = np.sort(RNG.uniform(0.0, 2.0 * math.pi, n))
    r = 1.0 + 0.5 * RNG.uniform(-1.0, 1.0, n)
    poly = np.round(np.c_[r * np.cos(ang), r * np.sin(ang)], 3)
    return Outline(np.stack([poly, np.roll(poly, -1, axis=0)], 1), RNG.uniform(0, grow, n))


def _crosses_a_side(a, b, r) -> bool:
    """Whether a segment has an end in the rectangle or crosses one of its sides."""
    box = np.array([[r[0], r[2]], [r[1], r[2]], [r[1], r[3]], [r[0], r[3]]])
    if any((box[0] <= p).all() and (p <= box[2]).all() for p in (a, b)):
        return True

    def side(p, q, x):
        return np.sign((q[0] - p[0]) * (x[1] - p[1]) - (q[1] - p[1]) * (x[0] - p[0]))

    return any(side(a, b, p) * side(a, b, q) <= 0 and side(p, q, a) * side(p, q, b) <= 0
               for p, q in zip(box, np.roll(box, -1, axis=0), strict=True))  # fmt: skip


@pytest.mark.parametrize(("n", "chunk"), [(3, 10**6), (700, 10**6), (700, 500), (9000, 20_000)])
def test_rectangles_and_points_are_compared_with_the_segments_beside_them_only(
    n, chunk, monkeypatch
):
    """The same answers as with every segment, for outlines of one strip and of many, and however
    many queries go into one batch."""
    monkeypatch.setattr(trimdomain, "CHUNK", chunk)
    line = _outline(n, 0.01)
    c, size = RNG.uniform(-1.8, 1.8, (200, 2)), 10 ** RNG.uniform(-4, 0, (200, 2))
    r = np.column_stack([c[:, 0], c[:, 0] + size[:, 0], c[:, 1], c[:, 1] + size[:, 1]])
    every = [_passes(np.repeat(x[None], n, 0), line.a, line.b, line.grow).any() for x in r]
    assert np.array_equal(line.meets(r), every)
    assert 0 < np.sum(every) < 200
    pts = RNG.uniform(-1.8, 1.8, (500, 2))
    pts[:200, 1] = line.a[RNG.integers(0, n, 200), 1]  # as high as an end of a segment
    assert np.array_equal(line.inside(pts), _crossings(pts, line.a, line.b) % 2 == 1)


def test_a_segment_passes_through_a_rectangle_when_it_crosses_a_side_or_ends_in_it():
    r0, d = RNG.uniform(-1, 1, (3000, 2)), RNG.uniform(0.01, 1, (3000, 2))
    r = np.column_stack([r0[:, 0], r0[:, 0] + d[:, 0], r0[:, 1], r0[:, 1] + d[:, 1]])
    a, b = RNG.uniform(-1.5, 1.5, (2, 3000, 2))
    b[:300, 0], b[300:600, 1] = a[:300, 0], a[300:600, 1]  # upright and level ones too
    grow = np.where(np.arange(3000) % 2, 0.1, 0.0)
    grown = r + grow[:, None] * [-1.0, 1.0, -1.0, 1.0]
    want = [_crosses_a_side(*x) for x in zip(a, b, grown, strict=True)]
    assert np.array_equal(_passes(r, a, b, grow), want)
    assert 500 < np.sum(want) < 2500


def _cells(n: int, at) -> _Cells:
    P = np.ones((n, 4, 4, 4))
    P[..., :3] = RNG.uniform(-1.0, 1.0, (n, 1, 1, 3)) + RNG.uniform(-0.4, 0.4, (n, 4, 4, 3)) + at
    return _Cells.of(P, np.tile([0.0, 1.0, 0.0, 1.0], (n, 1)), np.zeros((n, 2)))


def test_the_gap_of_two_cells_holds_for_all_their_points():
    A, B = _cells(30, 0.0), _cells(30, [0.6, 0.3, 0.1])
    ia, ib = (x.ravel() for x in np.meshgrid(np.arange(30), np.arange(30)))
    best, axis = gaps(A, B, ia, ib, np.full(900, 0.05))
    a, b = (np.einsum("nkj,nj->nk", C.X[k], axis) for C, k in ((A, ia), (B, ib)))
    assert np.allclose(np.maximum(b.min(1) - a.max(1), a.min(1) - b.max(1)), best, atol=1e-12)
    assert np.linalg.norm(axis, axis=1) == pytest.approx(1.0)
    assert np.array_equal(separation(A, B, ia, ib, np.full(900, 0.05))[0], best >= 0.05)
    nearest = [np.linalg.norm(A.X[i][:, None] - B.X[j][None], axis=2).min()
               for i, j in zip(ia, ib, strict=True)]  # fmt: skip
    assert (best <= np.array(nearest) + 1e-12).all()
    assert 0 < np.sum(best > 0) < 900  # some have one, some have none


def _wire(*corners):
    poly = BRepBuilderAPI_MakePolygon()
    for p in corners:
        poly.Add(gp_Pnt(*p))
    poly.Close()
    return poly.Wire()


def _compound(*faces) -> ShapeHandle:
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for f in faces:
        b.Add(c, f)
    return ShapeHandle.from_shape(c, "pair")


def test_a_large_cell_that_reaches_beyond_its_face_is_halved_first(monkeypatch):
    """A small wavy face 1.2 mm beside the long side of a large triangle, through its plane. The
    cells of the plane reach beyond the triangle and hold a line of the small face: halving the
    cells along it again and again does not part them, only showing that the plane's lie outside
    does."""
    plane = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    large = BRepBuilderAPI_MakeFace(plane, _wire((0, 0, 0), (100, 0, 0), (0, 100, 0))).Face()
    along, out = np.array([1.0, -1.0, 0.0]) / 2**0.5, np.array([1.0, 1.0, 0.0]) / 2**0.5
    P, a = TColgp_Array2OfPnt(1, 4, 1, 4), np.linspace(-1.0, 1.0, 4)
    for i, j in np.ndindex(4, 4):
        off = 1.2 + 0.2 * (1.0 + math.cos(2.0 * a[j]))
        q = [50.0, 50.0, 0.2 * (a[j] + 0.3 * math.sin(3.0 * a[i]))] + off * out + a[i] * along
        P.SetValue(i + 1, j + 1, gp_Pnt(*(float(x) for x in q)))
    h = _compound(large, BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face())
    status, info = HullSeparation(h).pair(0, 1, 1e-3)
    assert status == CLEAR
    monkeypatch.setattr(hullcells, "BALANCE", math.inf)
    before, slow = HullSeparation(h).pair(0, 1, 1e-3, time_cap_s=60.0)
    assert before == CLEAR
    assert info["work"] < 0.2 * slow["work"]


def _strip(z, y0=0.0) -> Geom_BezierSurface:
    """The polynomial ``z(x)`` of degree 4 above ``0 <= x <= 1``, 1 mm wide."""
    t = np.linspace(0.0, 1.0, 5)
    B = np.array([[math.comb(4, i) * x**i * (1 - x) ** (4 - i) for i in range(5)] for x in t])
    P = TColgp_Array2OfPnt(1, 5, 1, 2)
    for i, q in enumerate(np.linalg.solve(B, [z(x) for x in t])):
        for j in (0, 1):
            P.SetValue(i + 1, j + 1, gp_Pnt(float(t[i]), y0 + j, float(q)))
    return Geom_BezierSurface(P)


def _sewn(z) -> ShapeHandle:
    """Two strips with the edge x = 0 in common, the second ``z(x)`` above the first."""
    sew = BRepBuilderAPI_Sewing(1e-6)
    for f in (lambda x: 0.0, z):
        sew.Add(BRepBuilderAPI_MakeFace(_strip(f), 1e-7).Face())
    sew.Perform()
    return ShapeHandle.from_shape(sew.SewedShape(), "strips")


def _shared(h: ShapeHandle) -> list[int]:
    return [e for e, fs in enumerate(h.index.edge_faces) if len(set(fs)) == 2]


@pytest.mark.parametrize(("at", "inside"), [(0.0200, True), (0.0203, False)])
def test_a_contact_at_the_rim_of_the_band_is_judged_with_a_finer_edge(at, inside, monkeypatch):
    """The band is 0.0201 mm wide, the polyline of the edge may be 0.0003 mm off: a contact at
    0.02 mm lies within the band, and only a finer polyline shows it. One beyond the band stays a
    contact, whatever the polyline."""
    h, band = _sewn(lambda x: 2.0 * x * (x - at)), 0.0201
    kw = {"edges": _shared(h), "band": band, "near": 1.0}
    assert band - TOUCH_MM - band_sag(band) < at < band + band_sag(band)
    status, info = HullSeparation(h).pair(0, 1, 1e-3, **kw)
    assert status == (CLEAR if inside else UNDECIDED)
    if not inside:
        assert info["meeting"]["boundary_mm"] == pytest.approx(at, abs=1e-6)
    monkeypatch.setattr(hullsep, "FINER", 1.0)
    assert HullSeparation(h).pair(0, 1, 1e-3, **kw)[0] == UNDECIDED


def test_two_points_as_close_as_a_thin_wedge_is_there_say_nothing():
    assert touching({"eps_mm": 0.0, "wedge_deg": 1e-4}) == pytest.approx(5.73, abs=0.01)
    assert touching({"eps_mm": 0.01, "wedge_deg": 30.0}) == pytest.approx(0.02002)
    assert touching({"eps_mm": 0.01}) == touching({"eps_mm": 0.01, "wedge_deg": 135.0})
    assert touching({"eps_mm": 0.01}) == pytest.approx(0.01001)


def test_a_common_point_is_looked_for_each_time_the_work_has_doubled(monkeypatch):
    """The search costs as much as several rounds: with a fixed number of rounds between two of
    them it took most of the time of pairs that need many rounds of few cells."""
    calls = []
    monkeypatch.setattr(hullsep, "_meeting", lambda *a, **k: calls.append(1))
    h = _compound(*(BRepBuilderAPI_MakeFace(_strip(lambda x, z=z: z), 1e-7).Face()
                    for z in (0.0, 5e-4)))  # fmt: skip
    status, info = HullSeparation(h).pair(0, 1, 1e-3, work_cap=100_000, time_cap_s=60.0)
    assert (status, info["why"]) == (UNDECIDED, "work cap")
    assert 3 <= len(calls) <= math.log2(100_000 / hullsep.MEET_WORK) + 2


def test_a_face_solved_on_a_finer_net_is_compared_with_the_reference_all_the_same():
    """The two strips touch at x = 0.2 in the reference and in the result, whose upper face has one
    more knot: the contact is the reference's. A reference with a knot the result does not have
    tells nothing, and the pair stays open."""
    low, up = _strip(lambda x: 0.0), _strip(lambda x: 4.0 * (x - 0.2) ** 2)
    finer = geomconvert.SurfaceToBSplineSurface(up)
    finer.InsertUKnot(0.37, 1, 1e-9, False)
    finer = geomconvert.SurfaceToBSplineSurface(finer)
    one, two = (_compound(*(BRepBuilderAPI_MakeFace(s, 1e-7).Face() for s in (low, top)))
                for top in (up, finer))  # fmt: skip
    assert len(face_patches(one, 1).ctrl) == 1
    assert len(face_patches(two, 1).ctrl) == 2

    def check(res, base):
        rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base)
        return hull_stage(res, rel, 1.0, [(0, 1)], [], SIParams(), lambda: None, {})

    out = check(two, one)
    assert not out["open"]
    assert len(out["reference_contacts"]) == 1
    (rec,) = check(one, two)["open"]
    assert rec["reference"] == "correspondence with the reference not established"


def test_the_nearest_piece_of_an_outline_is_found_beside_very_short_ones():
    """SimJEB 192: beside three pieces of microns a long one was not looked at, and a point on
    the edge counted as 0.004 mm from it, beyond the band."""
    x = np.r_[0.0, np.cumsum([1e-4, 2e-4, 1e-4, 3e-4, 1e-4]), 0.05, 4.0]
    line = np.column_stack([x, 0.1 * np.sin(x), np.zeros_like(x)])
    other = np.array([[2.0, 1.0, 0.0], [2.0, 1.001, 0.0], [2.5, 1.001, 1.0]])
    b = Boundary([line, other, np.array([[1.0, -1.0, 0.5]])], 0.0, 1e-3)
    X = np.concatenate([
        RNG.uniform((-0.01, -0.02, -0.01), (0.06, 0.02, 0.01), (400, 3)),
        RNG.uniform((-1, -2, -1), (5, 2, 2), (400, 3)),
    ])  # fmt: skip
    want = np.full(len(X), np.linalg.norm(X - [1.0, -1.0, 0.5], axis=1))
    for P in (line, other):
        for p, q in zip(P, P[1:], strict=False):
            t = np.clip((X - p) @ (q - p) / ((q - p) @ (q - p)), 0.0, 1.0)
            want = np.minimum(want, np.linalg.norm(X - p - t[:, None] * (q - p), axis=1))
    assert np.allclose(b.distance(X), want, atol=1e-12)
