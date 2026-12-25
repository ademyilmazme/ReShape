"""S4 around the edges two faces share (``validation.edgebox``, report 39): boxes in which the faces
are known to meet at the edge only."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Geom import Geom_BezierSurface
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt, TColgp_HArray1OfPnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, entity_tolerances
from reshape.kernel.curvehull import edge_polyline
from reshape.validation import hullsep
from reshape.validation.edgebox import Shared, edge_boxes
from reshape.validation.edgerun import INTERVALS
from reshape.validation.facenet import FaceNet
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation
from reshape.validation.netcone import Nets
from reshape.validation.sharedband import ON_LINE_MM, TOUCH_MM, WORD, Boxes, tight_band
from reshape.validation.trimdomain import _outline

CM, REACH = 1e-3, 1.0


def _plate_with_a_hole():
    axis = gp_Ax2(gp_Pnt(5, 5, -5), gp_Dir(1, 0, 1))
    tool = BRepPrimAPI_MakeCylinder(axis, 0.76, 20.0).Shape()
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(20.0, 10.0, 2.0).Shape(), tool).Shape()


def _tubes():
    """A tube through both walls of another one."""
    a = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -10), gp_Dir(0, 0, 1)), 5.0, 20.0).Shape()
    b = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-8, 0, 0), gp_Dir(1, 0, 0)), 2.0, 16.0).Shape()
    return BRepAlgoAPI_Fuse(a, b).Shape()


def _filleted():
    box = BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape()
    fillet, ex = BRepFilletAPI_MakeFillet(box), TopExp_Explorer(box, TopAbs_EDGE)
    for r in (1.0, 2.0):
        fillet.Add(r, topods.Edge(ex.Current()))
        ex.Next()
    return fillet.Shape()


def _round_ones():
    """A ball, a cone and a ring on one another, a slab cut out of them."""
    up = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    s = BRepAlgoAPI_Fuse(BRepPrimAPI_MakeCone(up, 6.0, 3.0, 8.0).Shape(),
                         BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 9), 4.0).Shape()).Shape()  # fmt: skip
    s = BRepAlgoAPI_Fuse(s, BRepPrimAPI_MakeTorus(up, 7.0, 1.5).Shape()).Shape()
    slab = BRepPrimAPI_MakeBox(gp_Pnt(-20, 1.0, -20), 40.0, 20.0, 40.0).Shape()
    return BRepAlgoAPI_Common(s, slab).Shape()


def _outlined():
    """A plane face with a side that a spline goes on smoothly."""
    P = [gp_Pnt(x, 0.0, z) for x, z in ((2, 0), (10, 0), (10, 8), (9, 11), (6, 13), (2, 13))]
    way = TColgp_HArray1OfPnt(1, 3)
    for i, p in enumerate(P[2:5], start=1):
        way.SetValue(i, p)
    spline = GeomAPI_Interpolate(way, False, 1e-9)
    spline.Load(gp_Vec(0, 0, 1), gp_Vec(-1, 0, 0.2))
    spline.Perform()
    wire = BRepBuilderAPI_MakeWire()
    for n in range(6):
        ends = P[n], P[(n + 1) % 6]
        if n == 2:
            wire.Add(BRepBuilderAPI_MakeEdge(spline.Curve()).Edge())
        elif n != 3:
            wire.Add(BRepBuilderAPI_MakeEdge(*ends).Edge())
    return BRepBuilderAPI_MakeFace(wire.Wire()).Face()


def _sheet(z) -> Geom_BezierSurface:
    """The polynomial ``z(x)`` of degree 4 above ``0 <= x <= 1``, 1 mm wide."""
    t = np.linspace(0.0, 1.0, 5)
    B = np.array([[math.comb(4, i) * x**i * (1 - x) ** (4 - i) for i in range(5)] for x in t])
    P = TColgp_Array2OfPnt(1, 5, 1, 2)
    for i, q in enumerate(np.linalg.solve(B, [z(x) for x in t])):
        for j in (0, 1):
            P.SetValue(i + 1, j + 1, gp_Pnt(float(t[i]), float(j), float(q)))
    return Geom_BezierSurface(P)


def _sheets(z):
    """A flat sheet and one ``z(x)`` above it, sewn along x = 0."""
    sew = BRepBuilderAPI_Sewing(1e-6)
    for f in (lambda x: 0.0, z):
        sew.Add(BRepBuilderAPI_MakeFace(_sheet(f), 1e-7).Face())
    sew.Perform()
    return sew.SewedShape()


SHAPES = {
    "hole": _plate_with_a_hole,
    "tubes": _tubes,
    "fillets": _filleted,
    "round": _round_ones,
    "turned": lambda: BRepPrimAPI_MakeRevol(
        _outlined(), gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 1.8
    ).Shape(),
    "drawn": lambda: BRepPrimAPI_MakePrism(_outlined(), gp_Vec(1, 7, 0)).Shape(),
    "sheets": lambda: _sheets(lambda x: x * (1.0 + x - 1.5 * x**3)),
}


def _pairs(h: ShapeHandle) -> dict[tuple[int, int], list[int]]:
    out: dict[tuple[int, int], list[int]] = {}
    for e, f in enumerate(h.index.edge_faces):
        if len(f) == 2 and f[0] != f[1]:
            out.setdefault((min(f), max(f)), []).append(e)
    return out


def _boxes(h: ShapeHandle, shared=None):
    """The boxes of all pairs of faces that share edges, and what ``hullsep`` knows of the faces."""
    hs, tol, shared = HullSeparation(h), entity_tolerances(h), shared or _pairs(h)
    ids = h.index.edges
    asked = [Shared(ij, es, [tol[ids[e]] for e in es], REACH) for ij, es in shared.items()]
    return hs, asked, edge_boxes(hs.patches, hs._joint, asked, CM)


def _inside(fp, L: np.ndarray, rng, n: int = 80) -> np.ndarray:
    """Points of a face within one box, given by its lines."""
    lo, hi, P = np.array(fp.bounds[::2]), np.array(fp.bounds[1::2]), []
    for a in range(4):
        for b in range(a):
            M = L[[a, b], :2]
            if abs(np.linalg.det(M)) > 1e-12 * np.abs(M).max() ** 2:
                p = np.linalg.solve(M, -L[[a, b], 2])
                if (L[:, :2] @ p + L[:, 2] > -1e-6).all():
                    P.append(p)
    P = np.clip(np.array(P), lo, hi)
    q = rng.uniform(P.min(0), P.max(0), (20 * n, 2))
    q = q[(q @ L[:, :2].T + L[:, 2] >= 0.0).all(1)]
    line = _outline(fp)
    return (q if line is None else q[line.inside(q)])[:n]


def _points(h: ShapeHandle, k: int, uv: np.ndarray) -> np.ndarray:
    s = BRep_Tool.Surface(h.index.face(h.index.faces[k]))
    return np.array([s.Value(float(u), float(v)).Coord() for u, v in uv]).reshape(-1, 3)


def _from(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Distances of the points ``X`` from a polyline."""
    a, d = P[:-1], np.diff(P, axis=0)
    t = np.einsum("nsj,sj->ns", X[:, None] - a, d) / np.einsum("sj,sj->s", d, d)
    return np.linalg.norm(X[:, None] - a - np.clip(t, 0, 1)[..., None] * d, axis=2).min(1)


@pytest.mark.parametrize("name", SHAPES)
def test_in_a_box_the_faces_are_apart_by_what_was_stated(name):
    """``|x - y| >= m (|p| + |q|) - 2 tol``: ``p`` and ``q`` are at least as long as the points'
    distances from the edge, up to its tolerance."""
    h = ShapeHandle.from_shape(SHAPES[name](), name)
    hs, asked, B = _boxes(h)
    assert len(B.pair) >= len(asked) > 0
    rng, sag, seen, least = np.random.default_rng(3), 1e-5, 0, np.inf
    for b in range(len(B.pair)):
        s = asked[B.pair[b]]
        tol = s.tols[list(s.edges).index(B.edge[b])] + ON_LINE_MM
        X = [_points(h, k, _inside(hs.patches(k), B.lines[b, n], rng))
             for n, k in enumerate(s.faces)]  # fmt: skip
        m = (TOUCH_MM + 2.0 * tol) / (B.radius[b] - tol)  # as much at least
        line = edge_polyline(h, int(B.edge[b]), sag).points
        d = np.add.outer(*(_from(line, x) - sag - tol for x in X))
        apart = np.linalg.norm(X[0][:, None] - X[1][None], axis=2) + 2.0 * tol
        seen += d.size
        least = min(least, float((apart - m * np.maximum(d, 0.0)).min(initial=np.inf)))
    assert seen > 1000 * len(B.pair)
    assert least >= 0.0


@pytest.mark.parametrize("name", SHAPES)
def test_a_box_leaves_a_contact_no_more_room_than_two_bands(name):
    h = ShapeHandle.from_shape(SHAPES[name](), name)
    hs, asked, B = _boxes(h)
    for b in range(len(B.pair)):
        s = asked[B.pair[b]]
        e = int(B.edge[b])
        band = tight_band(s.tols[list(s.edges).index(e)], hs.wedge(e, *s.faces))
        assert B.radius[b] <= 2.0 * np.max(band) * (1 + 1e-9)
    # ... and every place of the edges lies in one, but for a few without a direction
    for n, s in enumerate(asked):
        for e in s.edges:
            uv = hs._joint(e, s.faces).frames.uv
            for side in (0, 1):
                at = uv[side]
                rect = np.repeat(at, 2, axis=1)
                held = B.holding(rect, np.full(len(at), n), np.full(len(at), side)).any(1)
                assert held.sum() >= len(at) - 2


@pytest.mark.parametrize("at", [0.002, 0.02, 0.2, 0.7])
def test_a_box_ends_before_the_faces_meet_again(at):
    h = ShapeHandle.from_shape(_sheets(lambda x: 2.0 * x * (x - at)), "sheets")
    hs, asked, B = _boxes(h)
    assert len(B.pair) or at < 0.01  # there they meet at a quarter of a degree
    y = np.linspace(0.05, 0.95, 19)
    held = []
    for side, k in enumerate(asked[0].faces):
        # the sheets' parameters are x and y, whichever comes first
        uv = np.column_stack([np.full(19, at), y])
        assert np.abs(_points(h, k, uv)[:, 0] - at).max() < 1e-9
        assert np.abs(_points(h, k, uv)[:, 2]).max() < 1e-9
        held.append(B.holding(np.repeat(uv, 2, axis=1), np.zeros(19, int), np.full(19, side)))
    assert not (held[0] & held[1]).any()
    ((ij, edges),) = _pairs(h).items()
    how = {"edges": edges, "tols": list(asked[0].tols), "vertices": [], "near": REACH}
    band = float(np.max(tight_band(asked[0].tols[0], hs.wedge(edges[0], *ij))))
    assert hs.pair(*ij, CM, band=band, work_cap=60_000, **how)[0] == UNDECIDED


def _judge(h: ShapeHandle, ij, edges, **kw):
    hs, tol = HullSeparation(h), entity_tolerances(h)
    tols = [tol[h.index.edges[e]] for e in edges]
    band = max(float(np.max(tight_band(t, hs.wedge(e, *ij))))
               for e, t in zip(edges, tols, strict=True))  # fmt: skip
    return hs.pair(*ij, CM, edges=edges, tols=tols, vertices=[], band=band, near=REACH,
                   time_cap_s=60.0, **kw)  # fmt: skip


def test_an_oblique_hole_takes_a_fraction_of_the_work(monkeypatch):
    h = ShapeHandle.from_shape(_plate_with_a_hole(), "plate")
    hole = h.index.surface_types.index("cylinder")
    round_ = {ij: es for ij, es in _pairs(h).items() if hole in ij}
    assert len(round_) == 2
    got = [_judge(h, ij, es) for ij, es in round_.items()]
    monkeypatch.setattr(hullsep, "edge_boxes", lambda *_: Boxes.none())
    before = [_judge(h, ij, es) for ij, es in round_.items()]
    assert {x[0] for x in got + before} == {CLEAR}
    assert all(a[1]["work"] < 0.1 * b[1]["work"] for a, b in zip(got, before, strict=True))


def test_faces_that_cross_away_from_their_edge_are_not_passed():
    """Two tubes joined at both of the closed curves they have in common; where only one of the
    parts of these is said to be shared, they meet at the others as well."""
    h = ShapeHandle.from_shape(_tubes(), "cross")
    types = h.index.surface_types
    joined = {ij: es for ij, es in _pairs(h).items() if {types[k] for k in ij} == {"cylinder"}}
    assert joined
    parts = 0
    for ij, edges in joined.items():
        assert _judge(h, ij, edges)[0] == CLEAR
        if len(edges) > 1:
            assert _judge(h, ij, edges[:1])[0] == UNDECIDED
            parts += 1
    assert parts


@pytest.mark.parametrize("name", ["round", "sheets", "fillets"])
def test_derivatives_over_a_rectangle_lie_in_the_cone_found(name):
    """In direction and, with respect to any vector that all of the cone is on one side of, by as
    much as was found: this is what a box rests on."""
    h = ShapeHandle.from_shape(SHAPES[name](), name)
    hs, rng, checked = HullSeparation(h), np.random.default_rng(5), 0
    for k in range(len(h.index.faces)):
        fp = hs.patches(k)
        nets = Nets([FaceNet.of(fp)])
        lo, hi = np.array(fp.bounds[::2]), np.array(fp.bounds[1::2])
        s = BRep_Tool.Surface(h.index.face(h.index.faces[k]))
        size = 10.0 ** rng.uniform(-3, -0.3, (12, 2)) * (hi - lo)
        a = lo + rng.random((12, 2)) * (hi - lo - size)
        rect = np.column_stack([a[:, 0], a[:, 0] + size[:, 0], a[:, 1], a[:, 1] + size[:, 1]])
        d = rng.normal(size=(12, 2, 2))
        cones: dict[int, list[np.ndarray]] = {n: [] for n in range(12)}
        for V, none, r in nets.directions(np.zeros(12, int), rect, d):
            for n, v, no in zip(r, V, none, strict=True):
                cones[int(n)].append(v[~no])
        for n, parts in cones.items():
            V = np.vstack(parts)
            axis = V.mean(0) / np.linalg.norm(V.mean(0))
            low = (V @ axis).min()
            if low <= 0.05:
                continue
            for u, v in a[n] + rng.random((20, 2)) * size[n]:
                p, su, sv = _derivatives(s, u, v)
                for x in d[n]:
                    w = x[0] * su + x[1] * sv
                    assert w @ axis >= (low - 1e-9) * np.linalg.norm(w)
                    checked += 1
    assert checked > 200


def _derivatives(s, u: float, v: float):
    p, su, sv = gp_Pnt(), gp_Vec(), gp_Vec()
    s.D1(float(u), float(v), p, su, sv)
    return (np.array(x.Coord()) for x in (p, su, sv))


def test_more_boxes_than_a_word_has_bits():
    """Each box holds one cell of a row; the bits of the second word are the later ones."""
    n = WORD + 9
    lines = np.zeros((n, 2, 4, 3))
    for k in range(n):
        lines[k, :] = [[1, 0, -k], [-1, 0, k + 1], [0, 1, 0], [0, -1, 1]]
    B = Boxes(np.zeros(n, int), np.zeros(n, int), lines, np.ones(n), np.ones(n))
    rect = np.column_stack([np.arange(n) + 0.1, np.arange(n) + 0.9, np.full(n, 0.2), np.ones(n)])
    got = B.holding(rect, np.zeros(n, int), np.zeros(n, int))
    assert got.shape == (n, 2)
    bits = [(int(a) | (int(b) << WORD)) for a, b in got]
    assert bits == [1 << k for k in range(n)]
    rect[:, 1] += 0.2  # into the next one
    assert not B.holding(rect, np.zeros(n, int), np.ones(n, int)).any()


def test_a_face_whose_patches_form_no_grid_has_no_boxes(monkeypatch):
    """A bent ABC part (00009070) has one, and its check ended in an error."""
    h = ShapeHandle.from_shape(_plate_with_a_hole(), "plate")
    _, asked, _ = _boxes(h)
    lost, net_of = asked[0].faces[0], FaceNet.of
    monkeypatch.setattr(FaceNet, "of", lambda fp: None if fp is gone[0] else net_of(fp))
    hs = HullSeparation(h)
    gone = [hs.patches(lost)]
    B = edge_boxes(hs.patches, hs._joint, asked, CM)
    assert set(B.pair.tolist()) == {n for n, p in enumerate(asked) if lost not in p.faces}
    assert len(B.pair)


def test_runs_cover_the_edge_and_overlap():
    h = ShapeHandle.from_shape(_plate_with_a_hole(), "plate")
    _, asked, B = _boxes(h)
    assert INTERVALS == 32
    assert set(B.pair.tolist()) == set(range(len(asked)))
    assert np.all(np.diff(B.pair) >= 0)
    assert B.of(1).pair.tolist() == [0] * int((B.pair == 1).sum())
    assert B.height.min() > 0.0
