"""Edges along the mesh's own lines, where no smooth curve can be the border."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax3, gp_Pnt

from reshape.geometry.bcurve import Curve
from reshape.kernel import build
from reshape.kernel.build import analytic_solid
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.foot import project_point
from reshape.kernel.lines import MOST, line_curve, line_trim, lined_keys
from reshape.kernel.queries import volume
from reshape.kernel.tangency import Moved
from reshape.recon.bsurface import PERIODIC, FreeformSurface

TEETH = np.array([[0, 0], [4, 0.1], [0.5, 0.2], [4, 0.3], [0, 0.45], [3, 0.5]], float)


def test_a_line_goes_through_every_point_that_makes_its_shape():
    X = np.c_[TEETH, np.zeros(6)]
    way = np.concatenate([X[:1], [0.5 * (X[0] + X[1])], X[1:], X[-1:]])  # one on a line, one twice
    c = line_curve(way)
    assert c.Degree() == 1
    assert np.allclose([c.Pole(i + 1).Coord() for i in range(c.NbPoles())], X)
    length = np.linalg.norm(np.diff(X, axis=0), axis=1).sum()
    assert c.LastParameter() - c.FirstParameter() == pytest.approx(length)
    with pytest.raises(ValueError, match="without length"):
        line_curve(np.zeros((3, 3)))


def _on(surface, trim, curve) -> float:
    """How far the trimming curve leaves the points of the edge."""
    s = np.linspace(curve.FirstParameter(), curve.LastParameter(), 97)
    X = np.array([curve.Value(float(t)).Coord() for t in s])
    uv = trim.evaluate(s)[:, :2]
    if isinstance(surface, FreeformSurface):
        Y = surface.evaluate(np.mod(uv[:, 0], 1.0), uv[:, 1])
    else:
        Y = np.array([surface.Value(*p).Coord() for p in uv.tolist()])
    return float(np.linalg.norm(X - Y, axis=1).max())


def test_the_trimming_line_goes_over_the_start_of_a_round_surface():
    """Teeth across u = 0 of a cylinder, and across both starts of a torus."""
    a, b = TEETH.T * [[0.1], [2.0]]
    a = a - 0.2
    cylinder = Geom_CylindricalSurface(gp_Ax3(), 5.0)
    curve = line_curve(np.c_[5.0 * np.cos(a), 5.0 * np.sin(a), b])
    trim = line_trim("cylinder", {}, cylinder, curve)
    assert np.ptp(trim.poles[:, 0]) == pytest.approx(np.ptp(a))
    assert _on(cylinder, trim, curve) < 5.0 * (1.0 - np.cos(0.5 * np.abs(np.diff(a)).max())) + 1e-9
    torus = Geom_ToroidalSurface(gp_Ax3(), 5.0, 2.0)
    r = 5.0 + 2.0 * np.cos(b - 0.5)
    curve = line_curve(np.c_[r * np.cos(a), r * np.sin(a), 2.0 * np.sin(b - 0.5)])
    trim = line_trim("torus", {}, torus, curve)
    assert np.allclose(np.ptp(trim.poles[:, :2], axis=0), [np.ptp(a), np.ptp(b)])
    assert line_trim("plane", {}, None, curve) is None


def test_the_trimming_line_follows_a_long_line_across_a_cone():
    """A chord from one vertex to the next one 3 mm away, on a cone of half angle 60 degrees: in
    its parameters the line is a curve, 0.6 mm beside the straight way between the two feet."""
    cone = Geom_ConicalSurface(gp_Ax3(), np.pi / 3.0, 0.0)
    a, r = np.array([-0.9, 0.9, 1.0]), np.array([2.0, 2.0, 2.1])
    X = np.c_[r * np.cos(a), r * np.sin(a), r / np.tan(np.pi / 3.0)]
    curve = line_curve(X)
    trim = line_trim("cone", {}, cone, curve)
    s = np.linspace(curve.FirstParameter(), curve.LastParameter(), 97)
    foot = [np.linalg.norm(project_point(cone, p)[0] - p)
            for p in (np.array(curve.Value(float(t)).Coord()) for t in s)]  # fmt: skip
    assert _on(cone, trim, curve) < max(foot) + 2e-4
    ends = np.array([curve.Knot(i) for i in (1, 2, 3)])
    straight = Curve(trim.evaluate(ends), np.ones(3), ends[[0, 0, 1, 2, 2]], 1)
    assert _on(cone, straight, curve) > max(foot) + 0.2


def test_the_trimming_line_stays_on_its_half_of_a_cone():
    """An edge passes the apex of a flat cone at 0.37 mm, and there it is up to 0.05 mm off: nearer
    to the half beyond the apex."""
    flat = np.radians(85.5)
    cone, apex = Geom_ConicalSurface(gp_Ax3(), flat, 3.0), -3.0 / np.tan(flat)
    x = np.linspace(-3.0, 3.0, 13)
    high = np.hypot(x, 0.37) / np.tan(flat)
    off = 0.05 * np.maximum(1.0 - np.abs(x), 0.0)
    assert (high < off).sum() == 1
    curve = line_curve(np.c_[x, np.full(13, 0.37), apex + high - off])
    trim = line_trim("cone", {}, cone, curve)
    v = trim.evaluate(np.linspace(curve.FirstParameter(), curve.LastParameter(), 9999))[:, 1]
    assert 3.0 + v.min() * np.sin(flat) == pytest.approx(0.37, abs=0.01)
    assert _on(cone, trim, curve) < 0.0505


def test_a_point_that_has_no_foot_on_that_half_ends_the_line():
    cone = Geom_ConicalSurface(gp_Ax3(), 0.5, 0.0)
    with pytest.raises(ValueError, match="without a foot"):
        line_trim("cone", {}, cone, line_curve(np.array([[-1.0, 0, 2], [0.1, 0, -5], [1, 0, 2]])))


def test_the_trimming_line_goes_over_the_start_of_a_closed_spline():
    t = np.linspace(0.0, 1.0, 65)[:-1]
    knots = np.r_[-3:68] / 64.0
    ring = np.c_[np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)][np.r_[63, np.arange(64), 0, 1]]
    poles = np.stack([np.c_[ring, np.full(67, z)] for z in (0.0, 0.5, 1.0, 1.5)], axis=1)
    ends = np.r_[np.zeros(4), np.ones(4)]
    uv = np.array([[u, v] for u in np.arange(64) / 64 for v in (0.0, 0.3, 0.6, 1.0)])
    bare = FreeformSurface(poles, knots, ends, np.zeros((1, 3)), np.zeros((1, 2)), "tube",
                           closure=PERIODIC)  # fmt: skip
    fs = FreeformSurface(poles, knots, ends, bare.evaluate(*uv.T), uv, "tube", closure=PERIODIC)
    u, v = (TEETH * [0.02, 1.5] + [-0.04, 0.1]).T
    curve = line_curve(fs.evaluate(np.mod(u, 1.0), v))
    trim = line_trim("bspline", {"surface": fs}, None, curve)
    assert np.ptp(trim.poles[:, 0]) == pytest.approx(np.ptp(u), abs=1e-6)
    assert _on(fs, trim, curve) < 1.0 - np.cos(0.08 * np.pi)


def test_only_the_borders_that_cross_become_lines_else_all_of_a_small_region():
    def edge(a: float, b: float, y: float = 0.0):
        return BRepBuilderAPI_MakeEdge(gp_Pnt(a, y, 0.0), gp_Pnt(b, y, 0.0)).Edge()

    keys = [(i, i + 1) for i in range(MOST + 1)]
    edges = {k: edge(*k) for k in keys}
    assert lined_keys(keys, edges, [edges[keys[3]], edge(3.0, 4.0, 1.0)]) == [keys[3]]
    curve, first, last = BRep_Tool.Curve(edges[keys[5]])  # (a part of it: the kernel cut it)
    part = BRepBuilderAPI_MakeEdge(curve, first, 0.5 * (first + last)).Edge()
    assert lined_keys(keys, edges, [part, edges[keys[3]]]) == [keys[3], keys[5]]
    assert lined_keys(keys, edges, []) == []
    assert lined_keys(keys[:5], edges, []) == keys[:5]


def _divided_box() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """A box of 10 x 4 x 1 mm. Its top is two regions, a plane and a cylinder that is 0.006 mm lower
    at the end of the box, and the border between them runs from x = 5 to x = 9 and back in ten
    teeth of unequal width."""
    left = [0, 0.3, 0.9, 1.0, 1.3, 2.0, 2.1, 2.6, 3.2, 3.3, 4]
    right = [0, 0.7, 0.8, 1.2, 1.9, 2.0, 2.5, 2.7, 3.25, 3.9, 4]
    L, R = ([(x, y, 1) for y in ys] for x, ys in ((5, left), (9, right)))
    faces = [(0, [(0, 0, 1), *L, (0, 4, 1)]), (1, [(10, 0, 1), (10, 4, 1), *R[::-1]])]
    for i in range(10):
        faces += [(0, [L[i], R[i], L[i + 1]]), (1, [R[i], R[i + 1], L[i + 1]])]
    faces += [
        (2, [(0, 0, 0), (0, 4, 0), (10, 4, 0), (10, 0, 0)]),
        (3, [(0, 0, 0), (10, 0, 0), (10, 0, 1), R[0], L[0], (0, 0, 1)]),
        (4, [(10, 0, 0), (10, 4, 0), (10, 4, 1), (10, 0, 1)]),
        (5, [(10, 4, 0), (0, 4, 0), (0, 4, 1), L[-1], R[-1], (10, 4, 1)]),
        (6, [(0, 4, 0), (0, 0, 0), (0, 0, 1), (0, 4, 1)]),
    ]
    at, T, labels = {}, [], []
    for label, corners in faces:
        v = [at.setdefault(tuple(map(float, c)), len(at)) for c in corners]
        T += [[v[0], a, b] for a, b in zip(v[1:-1], v[2:], strict=True)]
        labels += [label] * (len(v) - 2)
    planes = {0: (0, 0, 1, 1), 2: (0, 0, -1, 0), 3: (0, -1, 0, 0), 4: (1, 0, 0, 10),
              5: (0, 1, 0, 4), 6: (-1, 0, 0, 0)}  # fmt: skip
    fits = {r: ("plane", {"n": np.array(p[:3], float), "d": float(p[3])})
            for r, p in planes.items()}  # fmt: skip
    along = {"p0": np.array([5.0, 0.0, -1999.0]), "a": np.array([0.0, 1.0, 0.0]), "R": 2000.0}
    fits[1] = ("cylinder", along)
    return np.array(list(at)), np.array(T), np.array(labels), fits


def _built(monkeypatch):
    """In a large network whose chords may be 0.1 mm off: no point is added to the border, and the
    smooth curve through the tips of the teeth crosses itself three times."""
    V, T, labels, fits = _divided_box()
    directed = T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).tolist()
    assert sorted(directed) == sorted([b, a] for a, b in directed)
    monkeypatch.setattr(build, "MANY", 0)
    moved = Moved()
    moved.sagitta_mm = 0.1
    return *analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved), moved


def test_a_border_in_teeth_is_made_of_lines(monkeypatch):
    solid, info, moved = _built(monkeypatch)
    assert solid is not None, info
    assert analyzer_report(solid).valid
    assert closure_report(solid).free_edges == ()
    assert len(solid.index.faces) == 7
    assert volume(solid) == pytest.approx(40.0, abs=0.05)
    (key,) = moved.lines
    assert len(key) == 20  # every tip
    border = Geom_BSplineCurve.DownCast(moved.edges[key])
    assert (border.Degree(), border.NbPoles()) == (1, 20)


def test_without_lines_that_border_crosses_itself(monkeypatch):
    monkeypatch.setattr(Moved, "ask", lambda _self, _r, _chains: False)
    solid, _info, moved = _built(monkeypatch)
    assert not moved.lines
    assert solid is None or "SelfIntersectingWire" in str(analyzer_report(solid).statuses)


def test_a_face_whose_border_crosses_itself_is_told_with_the_edges(monkeypatch):
    told = []
    look = build.crossed

    def seen(*args):
        told.append(look(*args))
        return told[-1]

    monkeypatch.setattr(build, "crossed", seen)
    monkeypatch.setattr(Moved, "ask", lambda _self, _r, _chains: False)
    _built(monkeypatch)
    assert sum(t is None for t in told) >= 6  # the other faces
    assert any(t for t in told if t is not None)  # and which edge it is
