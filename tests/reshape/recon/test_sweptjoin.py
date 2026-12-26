"""Pieces of one turned or extruded face become that face (``recon.sweptjoin``), walls with their
fillets and the sides of a polygon stay what they are."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy.interpolate import BSpline, CubicSpline, make_interp_spline

from reshape.recon import fits as F
from reshape.recon import profiles, sweptjoin
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.regions import find_regions
from reshape.recon.segment import SegParams

TOL = 0.05


def _prism(front, faces, height=12.0, deep=30.0):
    """A plate whose front side has the corners ``front`` (from left to right, above y = 0) and in
    front of its bottom one vertex under each of them; per triangle its face: that of its segment
    ``faces``, and one more for each of the other sides."""
    n, m = len(front), max(faces) + 1
    low = np.c_[front[:, 0], np.full(n, -deep)]
    V = np.vstack([np.c_[p, np.full(n, z)] for z in (0.0, height) for p in (low, front)])
    a, b, c, d = (k * n + np.arange(n) for k in range(4))
    T, face = [], []
    for k, p, q, r, s in (
        (faces, b[:-1], d[:-1], d[1:], b[1:]),
        ([m] * (n - 1), a[:-1], a[1:], c[1:], c[:-1]),
        ([m + 1], a[:1], c[:1], d[:1], b[:1]),
        ([m + 2], a[-1:], b[-1:], d[-1:], c[-1:]),
        ([m + 3] * (n - 1), a[:-1], b[:-1], b[1:], a[1:]),
        ([m + 4] * (n - 1), c[:-1], c[1:], d[1:], d[:-1]),
    ):
        T += [np.c_[p, q, r], np.c_[p, r, s]]
        face += [k, k]
    return V, np.concatenate(T), np.concatenate(face)


def _path(steps, start_deg=0.0):
    """Corners after ``(length, turn in degrees)`` each."""
    turn = np.radians(start_deg + np.cumsum([t for _s, t in steps]))
    s = np.array([s for s, _t in steps])[:, None]
    return np.vstack([[0.0, 0.0], np.cumsum(s * np.c_[np.cos(turn), np.sin(turn)], axis=0)])


def _corrugated(walls=7, wall=4.5, r=20.0, facet_deg=10.0):
    """Walls with fillets of two facets each between them, bent one way and the other."""
    chord = 2.0 * r * np.sin(np.radians(0.5 * facet_deg))
    steps, faces = [(wall, 0.0)], [0]
    for k in range(1, walls):
        w = facet_deg if k % 2 else -facet_deg
        steps += [(chord, 0.5 * w), (chord, w), (wall, 0.5 * w)]
        faces += [2 * k - 1, 2 * k - 1, 2 * k]
    return _path(steps), faces


def _turned(rows, around, radius):
    """A solid of revolution about z with flat ends, meshed in rows (their number or places);
    faces 0 the side, 1, 2."""
    z = np.linspace(0.0, 40.0, rows) if np.isscalar(rows) else rows
    rows = len(z)
    a = 2.0 * np.pi * np.arange(around) / around
    V = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(around, h)]
                        for r, h in zip(radius(z), z, strict=True)])  # fmt: skip
    p = (np.arange(rows - 1)[:, None] * around + np.arange(around)).ravel()
    q = (np.arange(rows - 1)[:, None] * around + np.roll(np.arange(around), -1)).ravel()
    i = np.arange(1, around - 1)
    top = (rows - 1) * around
    T = [np.c_[p, q, q + around], np.c_[p, q + around, p + around],
         np.c_[0 * i, i + 1, i], np.c_[0 * i, i, i + 1] + top]  # fmt: skip
    return V, np.concatenate(T), np.repeat(range(len(T)), [len(t) for t in T]).clip(1) - 1


def _regions(V, T, cap):
    r = find_regions(V, T, fit_tol_mm=TOL, facet_cap_mm=cap)
    return r, Counter(k for k, _g in r.fits.values())


def _is_partition(labels, face):
    """The regions are the faces."""
    pairs = np.unique(np.c_[labels, face], axis=0)
    return len(pairs) == len(np.unique(labels)) == len(np.unique(face))


def _wavy(n):
    x = np.linspace(0.0, 60.0, n)
    return np.c_[x, 3.0 * np.sin(0.21 * x) + 0.002 * x * x]


@pytest.mark.parametrize("rows", [25, 61])
def test_the_facets_of_a_wavy_wall_are_one_face(rows):
    V, T, face = _prism(_wavy(rows), [0] * (rows - 1))
    r, kinds = _regions(V, T, 0.02)
    assert r.seg["n_swept_faces_joined"] == 1
    assert kinds == {"plane": 5, "bspline": 1}
    assert _is_partition(r.labels, face)


def _between_walls(n, wall):
    """A wavy side of ``n`` points between two flat walls that lean outwards by 30 degrees and
    meet it at kinks of 23 and 19 degrees."""
    corners = np.array([(0.0, 0), (10, 4), (20, -3), (30, 5), (40, 0)])
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
    wave = CubicSpline(t, corners, bc_type="natural")(np.linspace(0.0, t[-1], n))
    d = wall * np.array([0.5, 0.75**0.5])
    return np.vstack([wave[0] - d, wave, wave[-1] + d * [1, -1]])


@pytest.mark.parametrize("wall", [15.0, 5.0])
def test_a_flat_wall_that_meets_a_wave_at_a_kink_stays_a_wall(wall):
    """It adds one point to the profile, and the kink looks like one more turn of the curve, which
    then bulged over a wall of 15 mm by more than 1 mm."""
    V, T, face = _prism(_between_walls(36, wall), [0] + [1] * 35 + [2])
    r, kinds = _regions(V, T, 0.08)
    assert kinds == {"plane": 7, "bspline": 1}
    assert _is_partition(r.labels, face)


def test_a_conical_ring_that_meets_a_turned_face_at_a_kink_stays_a_cone():
    z = np.linspace(0.0, 40.0, 25)
    r = 12.0 + 3.0 * np.sin(0.19 * z) + 0.002 * z * z
    slope = (r[-1] - r[-2]) / (z[-1] - z[-2])
    z = np.r_[z, 48.0]
    r = np.r_[r, r[-1] + 8.0 * np.tan(np.arctan(slope) - np.radians(22.0))]
    V, T, face = _turned(z, 48, lambda _z: r)
    face[np.isin(T, np.arange(25 * 48, 26 * 48)).any(axis=1) & (face == 0)] = 3
    found, kinds = _regions(V, T, 0.1)
    assert kinds == {"plane": 2, "bspline": 1, "cone": 1}
    assert _is_partition(found.labels, face)


def test_a_thin_strip_beside_a_wide_wall_allows_the_wall_no_bulge():
    """The chord error at an edge by the narrower of its facets: that of even strips is the same."""
    front = np.array([[0.0, 0], [15, 0], [15.9, 0.4], [16.7, 1.0]])
    V, T, face = _prism(front, [0, 1, 2])
    ctx = MeshCtx(build_edge_table(V, T), 0.05)
    side = np.flatnonzero(face <= 2)
    assert ctx.own_sag(side, ctx.edge_sag) > 5.0 * ctx.own_sag(side, ctx.thin_sag) > 0.0
    even = _path([(2.0, 5.0)] * 6)
    V, T, face = _prism(even, [0] * 6)
    ctx = MeshCtx(build_edge_table(V, T), 0.05)
    side = np.flatnonzero(face == 0)
    same = pytest.approx(ctx.own_sag(side, ctx.edge_sag), rel=0.01)
    assert ctx.own_sag(side, ctx.thin_sag) == same


def _strips(points):
    """A curve through the points, their places on it, and the two triangles of each segment of an
    extruded face over them, all as ``profiles.alike`` takes them."""
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    n = len(points)
    a = np.arange(n - 1)
    tri = np.vstack([np.c_[a, a + 1, a + 1 + n], np.c_[a, a + 1 + n, a + n]])
    curve: BSpline = make_interp_spline(u, points, k=3)
    return curve, np.vstack([points, points]), np.r_[u, u], tri


def test_the_chord_errors_of_one_curve_have_no_gap():
    even = _wavy(25)
    assert profiles.alike(*_strips(even), 0.0, TOL)
    uneven = _wavy(61)[np.r_[0:20, 20:40:2, 40:61:3]]
    assert profiles.alike(*_strips(uneven), 0.0, TOL)  # wide and narrow facets of the curve
    wall = _between_walls(36, 15.0)
    assert not profiles.alike(*_strips(wall), 0.0, TOL)
    assert profiles.alike(*_strips(wall), 0.0, 5.0)  # within the tolerance nothing is asked
    assert profiles.alike(*_strips(wall[1:-1]), 0.0, TOL)


def test_the_rows_of_a_turned_face_are_one_face():
    V, T, face = _turned(25, 24, lambda z: 12.0 + 3.0 * np.sin(0.19 * z) + 0.002 * z * z)
    r, kinds = _regions(V, T, 0.2)
    assert kinds == {"plane": 2, "bspline": 1}
    assert _is_partition(r.labels, face)
    surface = next(g["surface"] for k, g in r.fits.values() if k == "bspline")
    assert surface.method == "turned"


def test_walls_and_the_fillets_between_them_stay(monkeypatch):
    """Two facets each: a smooth wave goes through all of their vertices as well, but only the
    planes and cylinders go over into each other tangentially."""
    front, faces = _corrugated()
    V, T, face = _prism(front, faces)
    r, kinds = _regions(V, T, 0.1)
    assert r.seg["n_swept_faces_joined"] == 0
    assert kinds == {"plane": 12, "cylinder": 6}
    assert _is_partition(r.labels, face)
    monkeypatch.setattr(sweptjoin._Pieces, "tangent", lambda _self, _group: False)
    r, kinds = _regions(V, T, 0.1)
    assert r.seg["n_swept_faces_joined"] == 1


def test_a_cylinder_with_points_to_spare_stays_beside_a_wave():
    """A fillet of six facets goes over into a wavy wall."""
    wave = _wavy(25)
    d = wave[-1] - wave[-2]
    start = np.degrees(np.arctan2(d[1], d[0]))
    arc = _path([(3.0, 4.0)] * 6, start_deg=start + 4.0)
    V, T, face = _prism(np.vstack([wave, wave[-1] + arc[1:]]), [0] * 24 + [1] * 6)
    r, kinds = _regions(V, T, 0.1)
    assert kinds["cylinder"] == 1
    assert kinds["bspline"] == 1
    of = np.unique(r.labels[face == 1])
    assert any(r.fits[k][0] == "cylinder" for k in of.tolist())


@pytest.mark.parametrize("thinner", [0.03, 0.06])
def test_the_end_of_a_slot_is_no_cylinder_that_misses_it(thinner):
    """Half an ellipse 1 mm wide: its vertices are up to 0.01 or 0.02 mm off a cylinder, which is
    within the tolerance. (``sortout`` then made planes and cylinders of two or four triangles.)"""
    t = np.linspace(np.pi, 0.0, 15)
    V, T, face = _prism(0.5 * np.c_[np.cos(t), (1.0 - thinner) * np.sin(t)], [0] * 14,
                        height=0.8, deep=2.0)  # fmt: skip
    r, kinds = _regions(V, T, 0.004)
    assert kinds == {"plane": 5, "bspline": 1}
    assert _is_partition(r.labels, face)
    k = next(k for k, (kind, _g) in r.fits.items() if kind == "bspline")
    surface = r.fits[k][1]["surface"]
    assert surface.method == "extruded"
    assert np.abs(surface.distance(V[np.unique(T[r.labels == k])])).max() < 1e-3


def test_a_cylinder_of_a_finite_element_mesh_stays_one():
    """Its nodes are some 0.0003 mm off, those at one end 0.004 mm. A profile of a dozen poles is
    closer to them, but that is no reason to give up the cylinder."""
    t = np.linspace(np.pi, 0.0, 31)
    r = 10.0 + 3e-4 * np.sin(5.0 * t)
    r[-3:] += 0.004
    V, T, face = _prism(np.c_[r * np.cos(t), r * np.sin(t)], [0] * 30)
    ctx, params = MeshCtx(build_edge_table(V, T), 0.05), SegParams(tau_mm=TOL)
    types, fits = {k: "plane" if k else "cylinder" for k in range(6)}, {}
    for k, kind in types.items():
        tris = np.flatnonzero(face == k)
        _, P, FN, TC, VN = ctx.region_data(tris)
        fits[k] = F.fit_type(kind, P, FN, TC, VN, ctx.weights(tris))
    ctx.exact_mm[face > 0] = 1e-4
    profile, _res = sweptjoin.swept_fit(ctx, np.flatnonzero(face == 0), params, steady=True)
    assert profile.max_resid < 0.5 * fits[0].max_resid
    _labels, kinds, _fits, joined = sweptjoin.join_swept(ctx, ctx.table, face, types, fits, params,
                                                         np.inf)  # fmt: skip
    assert joined == 0
    assert kinds == types


def test_a_round_end_stays_a_cylinder():
    t = np.linspace(np.pi, 0.0, 15)
    V, T, face = _prism(0.5 * np.c_[np.cos(t), np.sin(t)], [0] * 14, height=0.8, deep=2.0)
    r, kinds = _regions(V, T, 0.004)
    assert kinds == {"plane": 5, "cylinder": 1}
    assert _is_partition(r.labels, face)


@pytest.mark.parametrize("seed", range(4))
def test_the_sides_of_a_polygon_are_no_profile(seed):
    rng = np.random.default_rng(seed)
    n = 18
    Y = _path(list(zip(rng.uniform(3, 9, n), rng.uniform(-30, 30, n), strict=True)))
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
    assert not profiles.steady(Y, u, False, 1e-3)


def test_points_of_a_smooth_curve_are_a_profile():
    Y = _wavy(25)
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
    assert profiles.steady(Y, u, False, 1e-3)
    a = 2.0 * np.pi * np.arange(17) / 16
    ring = np.c_[9.0 * np.cos(a), 5.0 * np.sin(a)]
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    assert profiles.steady(ring, u, True, 1e-3)
    assert not profiles.steady(ring[:7], u[:7], False, 1e-3)  # too few to say
