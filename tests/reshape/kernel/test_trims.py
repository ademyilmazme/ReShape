"""The trimming curve a new edge gets on a freeform surface (``kernel.trims``, report 39)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TopLoc import TopLoc_Location
from scipy.interpolate import make_interp_spline

from reshape.kernel.build import bspline_surface
from reshape.kernel.tangency import Moved
from reshape.kernel.trims import TRIM_MM, add_trim, trim_curve
from reshape.recon.bsurface import PERIODIC, FreeformSurface


def _curve(X: np.ndarray, closed: bool = False):
    """A 3D curve through ``X``."""
    n = len(X) - closed
    pts = TColgp_HArray1OfPnt(1, n)
    for i, x in enumerate(X[:n].tolist()):
        pts.SetValue(i + 1, gp_Pnt(*x))
    it = GeomAPI_Interpolate(pts, closed, 1e-9)
    it.Perform()
    return it.Curve()


def _seeds(fs_args, uv) -> FreeformSurface:
    poles, ku, kv, how, closure = fs_args
    bare = FreeformSurface(poles, ku, kv, np.zeros((1, 3)), np.zeros((1, 2)), how, closure=closure)
    return FreeformSurface(poles, ku, kv, bare.evaluate(*uv.T), uv, how, closure=closure)


def _grid(n: int, m: int) -> np.ndarray:
    return np.array([[u, v] for u in np.arange(n) / n for v in np.linspace(0.0, 1.0, m)])


def _hill() -> FreeformSurface:
    u, v = np.linspace(0.0, 1.0, 31), np.linspace(0.0, 1.0, 25)
    x, y = np.meshgrid(40.0 * u**1.3, 30.0 * v, indexing="ij")
    X = np.stack([x, y, 3.0 * np.sin(x / 6.0) * np.cos(y / 8.0)], axis=-1)
    su = make_interp_spline(u, X, k=3)
    sv = make_interp_spline(v, np.moveaxis(su.c, 1, 0), k=3)
    return _seeds((np.moveaxis(sv.c, 1, 0), su.t, sv.t, "pca", ""), _grid(20, 15))


def _plate(thick: float) -> FreeformSurface:
    """The side of a plate 20 mm wide with round edges, closed in u: 25 mm high."""
    r, n = 0.5 * thick, 96
    a, b = np.linspace(-9.0, 9.0, 33), np.linspace(-0.5 * np.pi, 0.5 * np.pi, 17)[1:-1]
    half = np.r_[np.c_[a, np.full(33, -r)], np.c_[9.0 + r * np.cos(b), r * np.sin(b)]]
    ring = np.r_[half, -half]
    ku = np.arange(-3, n + 4) / n
    kv = np.r_[np.zeros(4), np.ones(4)]
    z = np.array([0.0, 25.0 / 3.0, 50.0 / 3.0, 25.0])
    poles = np.stack([np.c_[ring, np.full(n, h)] for h in z], axis=1)
    return _seeds((poles[np.r_[0:n, 0:3]], ku, kv, "tube", PERIODIC), _grid(3 * n, 6))


def _off(fs, curve, trim) -> tuple[float, np.ndarray]:
    """Largest distance of the trimming curve's image from the curve, and its parameters."""
    t = np.linspace(curve.FirstParameter(), curve.LastParameter(), 3001)
    uv = trim.evaluate(t)[:, :2]
    X = np.array([curve.Value(float(x)).Coord() for x in t])
    Y = fs.evaluate(np.mod(uv[:, 0], 1.0) if fs.closed else uv[:, 0], uv[:, 1])
    return float(np.linalg.norm(X - Y, axis=1).max()), uv


def test_it_follows_a_curve_across_an_open_surface():
    fs = _hill()
    t = np.linspace(0.0, 1.0, 400)
    X = fs.evaluate(0.1 + 0.8 * t, 0.5 + 0.35 * np.sin(7.0 * t))
    c = _curve(X)
    off, _uv = _off(fs, c, trim_curve(fs, c))
    assert off < 10.0 * TRIM_MM


@pytest.mark.parametrize("thick", [4.0, 0.4, 0.1])
def test_a_curve_round_a_thin_plate_goes_round_it_once(thick):
    """The kernel's own projection took a foot on the other side of a plate 0.4 mm thick and
    the trimming curve was 0.417 mm from its edge."""
    fs = _plate(thick)
    u = np.arange(961) / 960
    X = fs.evaluate(np.mod(u, 1.0), 0.5 + 0.3 * np.sin(2.0 * np.pi * u))
    c = _curve(X, closed=True)
    off, uv = _off(fs, c, trim_curve(fs, c))
    assert off < 10.0 * TRIM_MM
    assert abs(abs(uv[-1, 0] - uv[0, 0]) - 1.0) < 1e-6
    assert abs(uv[-1, 1] - uv[0, 1]) < 1e-6
    assert np.abs(np.diff(uv[:, 0])).max() < 0.01  # no step to the other side


def test_an_edge_beside_the_surface_keeps_its_distance_to_it():
    """The curve lies 0.02 mm off the surface: its trimming curve holds the nearest points."""
    fs = _plate(0.4)
    t = np.linspace(0.0, 1.0, 300)
    X = fs.evaluate(np.full(300, 0.15), t) + [0.0, -0.02, 0.0]
    c = _curve(X)
    off, uv = _off(fs, c, trim_curve(fs, c))
    assert off == pytest.approx(0.02, abs=1e-3)
    assert np.ptp(uv[:, 0]) < 1e-3


def test_where_the_nearest_point_jumps_from_wave_to_wave_the_way_goes_on():
    """Above a wavy surface, farther off than its waves are bent, the nearest point jumps from
    crest to crest: the way between them is taken if it is about as near (ABC 2562: the kernel's
    own curve went 7.3 mm away)."""
    x = np.linspace(0.0, 4.0, 161)
    X = np.stack([np.c_[x, np.full(161, y), 0.05 * np.sin(2.0 * np.pi * x / 0.55)]
                  for y in (0.0, 1.0, 2.0, 3.0)], axis=1)  # fmt: skip
    su = make_interp_spline(x / 4.0, X, k=3)
    fs = _seeds((su.c, su.t, np.r_[np.zeros(4), np.ones(4)], "pca", ""), _grid(160, 4))
    c = _curve(np.c_[np.linspace(0.3, 3.7, 200), np.linspace(1.4, 1.6, 200), np.full(200, 0.2)])
    trim = trim_curve(fs, c)
    assert trim is not None
    off, uv = _off(fs, c, trim)
    nearest = np.abs(fs.closest(np.array([c.Value(t).Coord() for t in np.linspace(
        c.FirstParameter(), c.LastParameter(), 500).tolist()]))[1]).max()  # fmt: skip
    assert off < 1.5 * nearest + 1e-3
    assert np.diff(uv[:, 0]).min() > -1e-3  # it goes on, never back to another wave


@pytest.mark.parametrize(("deep", "found"), [(0.06, True), (0.2, False)])
def test_a_small_fold_beside_the_edge_is_followed(deep, found):
    """The nearest point jumps from one side of the fold to the other. The way along its bottom is
    three times as long, but no farther from the edge than the surface is elsewhere; that of a deep
    one is. (On a face of a turbine blade the kernel's own curve got stuck in such a fold.)"""
    x = np.linspace(0.0, 4.0, 1601)
    X = np.stack([np.c_[x, np.full(1601, y), -deep * np.exp(-(((x - 2.0) / 0.008) ** 2))]
                  for y in (0.0, 1.0, 2.0, 3.0)], axis=1)  # fmt: skip
    su = make_interp_spline(x / 4.0, X, k=3)
    fs = _seeds((su.c, su.t, np.r_[np.zeros(4), np.ones(4)], "pca", ""), _grid(1600, 4))
    c = _curve(np.c_[np.linspace(0.3, 3.7, 200), np.linspace(1.4, 1.6, 200), np.full(200, -0.045)])
    trim = trim_curve(fs, c)
    assert (trim is not None) == found
    if found:
        off, uv = _off(fs, c, trim)
        assert off < 1.05 * 0.045
        assert np.diff(uv[:, 0]).min() > -1e-3


@pytest.mark.parametrize("away", [0.21, 0.24, 0.6])
def test_an_edge_through_a_plate_gets_none_however_near_its_end_is(away):
    """It comes from one side of a plate 0.4 mm thick to the other, ``away`` mm from its end. The
    way round that may be about as near as the sides are, but it is no curve of this edge."""
    fs = _plate(0.4)
    P = fs.evaluate(np.arange(4000) / 4000, np.full(4000, 0.5))
    x = float(P[:, 0].max()) - away
    s = np.linspace(-1.0, 1.0, 400)
    c = _curve(np.c_[np.full(400, x), 0.1 * s, P[0, 2] + 0.5 * s])
    assert trim_curve(fs, c) is None


def test_the_edge_gets_it_on_the_kernels_form_of_the_surface():
    fs = _hill()
    surface = bspline_surface(fs)
    c = _curve(fs.evaluate(np.linspace(0.2, 0.9, 200), np.linspace(0.9, 0.1, 200)))
    edge = BRepBuilderAPI_MakeEdge(c).Edge()
    tol = BRep_Tool.Tolerance(edge)
    assert BRep_Tool.CurveOnSurface(edge, surface, TopLoc_Location())[0] is None
    add_trim(edge, surface, trim_curve(fs, c))
    q, a, b = BRep_Tool.CurveOnSurface(edge, surface, TopLoc_Location())
    for t in np.linspace(a, b, 50).tolist():
        p = q.Value(t)
        assert surface.Value(p.X(), p.Y()).Distance(c.Value(t)) < 10.0 * TRIM_MM
    assert BRep_Tool.Tolerance(edge) == tol
    add_trim(edge, surface, None)  # none was found: the edge stays as it is
    assert BRep_Tool.CurveOnSurface(edge, surface, TopLoc_Location())[0] is not None


def test_it_is_computed_once_for_a_surface_and_a_curve():
    """An attempt to build a network changes a few regions; on the others' surfaces the trimming
    curves are those of the attempt before."""
    a, b, made = {"surface": 1}, {"surface": 2}, []
    moved = Moved()

    def trim(region: int, curve: object):
        return moved.trim(region, curve, lambda: made.append((region, curve)) or len(made))

    c, d = object(), object()
    moved.network({0: ("bspline", a), 1: ("bspline", b)})
    first = [trim(0, c), trim(1, c), trim(0, d)]
    assert first == [1, 2, 3]
    moved.network({5: ("bspline", a), 1: ("bspline", {"surface": 2})})  # b was refitted
    assert trim(5, c) == 1
    assert trim(5, d) == 3
    assert trim(1, c) == 4
    del c  # the curve is held: its identity goes to no other
    assert trim(5, object()) == 5
