"""Turned and extruded freeform faces: only their profile is fitted, and only where the vertices
show one (``recon.swept``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline
from scipy.spatial import Delaunay

from reshape.recon import profiles
from reshape.recon.meshlimit import evident
from reshape.recon.swept import fit_swept

TOL = 0.05
SHIFT = np.array([40.0, -7.0, 12.0])


def _placed(X):
    """Somewhere in space, along no axis of the coordinates."""
    d = np.array([0.36, -0.48, 0.8])
    e = np.array([0.8, 0.6, 0.0])
    return X @ np.stack([e, np.cross(d, e), d]) + SHIFT


def _grid(n, m, closed=False):
    """The triangles of ``n`` points along the profile (closed round) times ``m`` across."""
    k = np.arange(n * m).reshape(n, m)
    i = np.arange(n if closed else n - 1)
    j = (i + 1) % n
    a, b, c, d = (
        k[i][:, :-1].ravel(),
        k[j][:, :-1].ravel(),
        k[j][:, 1:].ravel(),
        k[i][:, 1:].ravel(),
    )
    return np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])


def _extruded(profile, heights):
    return np.concatenate([np.c_[np.tile(p, (len(heights), 1)), heights] for p in profile])


def _turned(profile, angles):
    return np.concatenate(
        [np.c_[r * np.cos(angles), r * np.sin(angles), np.full(len(angles), z)] for r, z in profile]
    )


def _wave(x):
    return np.c_[x, 0.8 * np.sin(1.1 * x) + 0.1 * x * x]


def _vase(x):
    return np.c_[5.0 + np.sin(x), 1.5 * x]


def _scattered(n, closed, on_seam=False, seed=3):
    """``n`` places ``(t, z)`` in the unit square as a mesh has them that goes round holes and
    letters, with more along its borders (and at ``t = 0``: ``on_seam``), and their triangles;
    closed in ``t`` or not."""
    inside = np.random.default_rng(seed).uniform(0.02, 0.98, (n, 2))
    k = int(1.5 * np.sqrt(n))
    a, b = np.arange(k) / k, np.linspace(0.0, 1.0, k // 2)
    rims = [np.c_[a, np.zeros(k)], np.c_[a, np.ones(k)]]
    if closed:
        x = np.vstack([inside, *rims] + [np.c_[0.0 * b, b][1:-1]] * on_seam)
        X = np.concatenate([x - [1.0, 0.0], x, x + [1.0, 0.0]])
        tri = Delaunay(X * [3.0, 1.0]).simplices
        mid = X[tri][:, :, 0].mean(axis=1)
        tri = tri[(mid >= 0.0) & (mid < 1.0)]
    else:
        X = x = np.vstack([inside, *rims, np.c_[0.0 * b, b][1:-1], np.c_[0.0 * b + 1.0, b]])
        tri = Delaunay(X).simplices
    d = X[tri][:, 1:] - X[tri][:, :1]
    area = np.abs(d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
    return x, tri[area > 1e-9] % len(x)


def _outwards(P, tri, away):
    """The triangles turned to the side of ``away`` (one direction per triangle)."""
    C = P[tri]
    n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
    return np.where(((n * away).sum(axis=1) < 0.0)[:, None], tri[:, ::-1], tri)


def _off(res, X):
    return float(np.abs(res.surface.distance(_placed(X))).max())


def test_an_extruded_face_is_its_profile_also_between_the_vertices():
    P = _extruded(_wave(np.linspace(0, 6, 19)), np.linspace(0, 9, 4))
    res = fit_swept(_placed(P), _grid(19, 4), TOL)
    assert res.surface.method == "extruded"
    assert res.surface.closure == ""
    assert res.surface.shape[1] == 4  # one straight piece along the sweep
    assert res.max_resid < 1e-3
    assert _off(res, _extruded(_wave(np.linspace(0, 6, 400)), np.array([4.1]))) < 1e-3
    assert evident("bspline", {"surface": res.surface}, _placed(P), TOL)


def test_two_rows_of_vertices_are_an_extruded_strip():
    P = _extruded(_wave(np.linspace(0, 6, 19)), np.array([0.0, 9.0]))
    res = fit_swept(_placed(P), _grid(19, 2), TOL)
    assert res is not None
    assert _off(res, _extruded(_wave(np.linspace(0, 6, 400)), np.array([4.1]))) < 1e-3


def test_few_vertices_show_no_profile():
    P = _extruded(_wave(np.linspace(0, 6, 7)), np.array([0.0, 9.0]))
    assert fit_swept(_placed(P), _grid(7, 2), TOL) is None


def test_a_closed_profile_is_closed_smoothly():
    a = 2.0 * np.pi * np.arange(48) / 48
    P = _extruded(np.c_[8.0 * np.cos(a), 4.0 * np.sin(a)], np.linspace(0, 12, 3))
    res = fit_swept(_placed(P), _grid(48, 3, closed=True), TOL)
    assert res.surface.closure == "periodic"
    b = np.linspace(0, 2.0 * np.pi, 700)
    assert _off(res, _extruded(np.c_[8.0 * np.cos(b), 4.0 * np.sin(b)], np.array([5.0]))) < 1e-3


def _drop(t):
    """Round on one side, with a corner at 0."""
    return np.c_[5.0 * (1.0 - np.cos(t)), 4.2 * np.sin(t) * np.sin(0.5 * t)]


@pytest.mark.parametrize("first", [0, 1, 30, 59])
def test_a_closed_profile_with_a_corner_starts_and_ends_there(first):
    """Whichever vertex the way along the profile is counted from, and the last segment before the
    corner is as good as the first behind it."""
    t = 2.0 * np.pi * np.arange(60) / 60
    prof = np.roll(_drop(t), -first, axis=0)
    P = _extruded(prof, np.linspace(0, 12, 3))
    res = fit_swept(_placed(P), _grid(60, 3, closed=True), TOL)
    assert res.surface.closure == "c0"
    corner = _placed(np.array([[0.0, 0.0, 6.0]]))
    seam = res.surface.evaluate(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert np.linalg.norm(seam - corner, axis=1).max() < 1e-3
    assert _off(res, _extruded(_drop(np.linspace(0, 2.0 * np.pi, 1201)), np.array([6.0]))) < 3e-3


@pytest.mark.parametrize(("degrees", "n"), [(30, 4), (90, 7), (320, 20), (360, 20)])
def test_a_turned_face_is_its_profile_about_the_axis(degrees, n):
    all_round = degrees == 360
    angles = np.radians(np.linspace(10, 10 + degrees, n, endpoint=not all_round))
    P = _turned(_vase(np.linspace(0, 6, 19)), angles)
    tri = _grid(19, n, closed=False)
    if all_round:  # and the strip from the last angle to the first
        k = np.arange(19 * n).reshape(19, n)
        a, b, c, d = k[:-1, -1], k[1:, -1], k[1:, 0], k[:-1, 0]
        tri = np.concatenate([tri, np.c_[a, b, c], np.c_[a, c, d]])
    res = fit_swept(_placed(P), tri, TOL)
    assert res.surface.method == "turned"
    assert res.surface.closure == ("periodic" if all_round else "")
    between = _turned(_vase(np.linspace(0, 6, 400)), 0.5 * (angles[1:2] + angles[2:3]))
    assert _off(res, between) < 1.5e-3


def _pot(wall):
    """A bottom, a fillet, a wall of ``wall`` segments, a second fillet and a slanted rim."""
    a, b = np.linspace(0, np.pi / 2, 9), np.linspace(0, np.radians(40.0), 6)
    top = np.array([25.0 - 6.0 * (1.0 - np.cos(b[-1])), 38.0 + 6.0 * np.sin(b[-1])])
    rim = top + np.linspace(0, 10, 6)[1:, None] * np.array([-np.sin(b[-1]), np.cos(b[-1])])
    return np.concatenate([
        np.c_[np.linspace(9, 21, 6), np.zeros(6)],
        np.c_[21 + 4 * np.sin(a), 4 - 4 * np.cos(a)][1:],
        np.c_[np.full(wall, 25.0), np.linspace(4, 38, wall + 1)[1:]],
        np.c_[25 - 6 * (1 - np.cos(b)), 38 + 6 * np.sin(b)][1:],
        rim])  # fmt: skip


def _round(prof, n):
    k = np.arange(len(prof) * n).reshape(len(prof), n)
    a, b = k[:-1].ravel(), k[1:].ravel()
    c, d = np.roll(k, -1, axis=1)[1:].ravel(), np.roll(k, -1, axis=1)[:-1].ravel()
    return (_turned(prof, 2.0 * np.pi * np.arange(n) / n),
            np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]))  # fmt: skip


def test_between_vertices_on_a_line_the_profile_is_straight():
    """Behind a fillet a smooth spline swings into the wall (0.035 mm here)."""
    P, tri = _round(_pot(8), 36)
    res = fit_swept(_placed(P), tri, TOL)
    assert res.surface.method == "turned"
    assert res.max_resid < 1e-3
    wall = np.c_[np.full(50, 25.0), np.linspace(4, 38, 50)]
    assert _off(res, _turned(wall, np.array([0.4]))) < 5e-3


def test_a_profile_with_a_corner_is_no_smooth_one():
    prof = _pot(8)
    prof[-11:] = np.c_[25.0 - 1.2 * np.arange(1, 12), 38.0 + 0.6 * np.arange(1, 12)]
    P, tri = _round(prof, 36)
    assert fit_swept(_placed(P), tri, TOL) is None


@pytest.mark.parametrize("off_mm", [0.01, 0.003])
def test_noise_shows_no_profile(off_mm):
    P = _extruded(_wave(np.linspace(0, 6, 19)), np.linspace(0, 9, 4))
    P += np.random.default_rng(1).normal(0, off_mm, P.shape)
    assert fit_swept(_placed(P), _grid(19, 4), TOL) is None


def _nearly_extruded(off_mm: float, n: int = 80, m: int = 4):
    """Every seventh row of vertices is up to ``off_mm`` beside the wall, below on one side and
    above on the other. And no row is a straight line: its vertices are 0.001 mm apart along the
    profile."""
    x = np.linspace(0, 6, n)[:, None] + np.random.default_rng(1).uniform(-1e-3, 1e-3, (n, m))
    x[[0, -1]] = [[0.0], [6.0]]
    x, z = x.ravel(), np.linspace(0, 9, m)
    t = _wave(x + 1e-6) - _wave(x - 1e-6)
    t /= np.linalg.norm(t, axis=1)[:, None]
    off = off_mm * np.tile(2.0 * z / 9.0 - 1.0, n) * np.repeat(np.arange(n) % 7 == 0, m)
    return np.c_[_wave(x) + off[:, None] * np.c_[-t[:, 1], t[:, 0]], np.tile(z, n)]


def test_the_profile_of_a_nearly_extruded_wall_has_no_loops(monkeypatch):
    """Held to its vertices within 0.001 mm it had 300 knots and turned back by 145 degrees at
    their rows (three walls of a turbine blade: 325 000 triangles for one of 1400)."""
    P, tri = _placed(_nearly_extruded(0.0011)), _grid(80, 4)
    wall = _extruded(_wave(np.linspace(0.05, 5.95, 700)), np.array([4.5]))
    res = fit_swept(P, tri, TOL)
    assert res.surface.method == "extruded"
    assert res.surface.shape[0] < 30
    assert res.max_resid < 5e-3
    assert _off(res, wall) < 5e-3
    monkeypatch.setattr(profiles, "wavy", lambda *_a: False)
    res = fit_swept(P, tri, TOL)  # when this fails, the rule may be needed no more
    assert res.surface.shape[0] > 200
    assert _off(res, wall) > 0.01
    monkeypatch.setattr(profiles, "wavy", lambda *_a: True)
    assert fit_swept(P, tri, TOL) is None


@pytest.mark.parametrize(("at", "wavy"), [(None, False), (5.0, True), (0.0, True)])
def test_a_loop_is_no_turn(at, wavy):
    """A corner rounded with 0.05 mm turns by 90 degrees within 0.08 mm; a loop goes back."""
    a = np.linspace(0.0, 0.5 * np.pi, 9)
    X = np.concatenate([
        np.c_[np.linspace(0, 4.9, 50), np.zeros(50)],
        np.c_[4.95 + 0.05 * np.sin(a), 0.05 - 0.05 * np.cos(a)],
        np.c_[np.full(50, 5.0), np.linspace(0.1, 5, 50)],
    ])  # fmt: skip
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    if at is not None:
        k = int(np.searchsorted(s, at)) + 1
        X = np.insert(X, k, X[k - 1] + [[0.001, 0.001], [0.0005, -0.001]], axis=0)
        s = np.insert(s, k, s[k - 1] + [0.0014, 0.0035])
    curve = make_interp_spline(s, X, k=3)
    assert profiles.wavy(curve, float(s[-1]), False, 0.01) is wavy


def test_a_surface_that_changes_along_the_way_is_none():
    P = _extruded(_wave(np.linspace(0, 6, 19)), np.linspace(0, 9, 4))
    P[:, 1] += 0.02 * P[:, 0] * P[:, 2]
    assert fit_swept(_placed(P), _grid(19, 4), TOL) is None


def test_a_free_surface_is_none():
    x, y = np.meshgrid(np.linspace(0, 8, 12), np.linspace(0, 8, 12), indexing="ij")
    P = np.c_[x.ravel(), y.ravel(), (0.6 * np.sin(0.9 * x) * np.cos(0.7 * y)).ravel()]
    assert fit_swept(_placed(P), _grid(12, 12), TOL) is None


@pytest.mark.parametrize("seed", range(4))
def test_scattered_vertices_show_an_extruded_face(seed):
    """No two vertices on one line along the sweep: no triangle has the exact direction."""
    x, tri = _scattered(300, closed=False, seed=seed)
    P = np.c_[_wave(6.0 * x[:, 0]), 9.0 * x[:, 1]]
    tri = _outwards(P, tri, np.array([0.0, 1.0, 0.0]))
    res = fit_swept(_placed(P), tri, TOL)
    assert res.surface.method == "extruded"
    assert _off(res, _extruded(_wave(np.linspace(0.1, 5.9, 400)), np.array([4.1]))) < 1.5e-3


@pytest.mark.parametrize("seed", range(4))
def test_scattered_vertices_show_a_turned_face_all_round(seed):
    x, tri = _scattered(500, closed=True, seed=seed)
    prof, a = _vase(6.0 * x[:, 1]), 2.0 * np.pi * x[:, 0]
    P = np.c_[prof[:, 0] * np.cos(a), prof[:, 0] * np.sin(a), prof[:, 1]]
    C = P[tri].mean(axis=1)
    res = fit_swept(_placed(P), _outwards(P, tri, C * [1.0, 1.0, 0.0]), TOL)
    assert res.surface.method == "turned"
    assert res.surface.closure == "periodic"
    assert _off(res, _turned(_vase(np.linspace(0.1, 5.9, 400)), np.array([0.7]))) < 1.5e-3


@pytest.mark.parametrize("seed", range(4))
def test_scattered_vertices_show_a_closed_profile_with_a_corner(seed):
    x, tri = _scattered(500, closed=True, on_seam=True, seed=seed)
    P = np.c_[_drop(2.0 * np.pi * x[:, 0]), 12.0 * x[:, 1]]
    C = P[tri].mean(axis=1)
    res = fit_swept(_placed(P), _outwards(P, tri, C - [6.0, 0.0, 0.0] * np.ones(3)), TOL)
    assert res.surface.closure == "c0"
    t = np.linspace(0, 2.0 * np.pi, 1201)
    assert _off(res, _extruded(_drop(t), np.array([6.0]))) < 5e-3


@pytest.mark.parametrize("m", [16, 40])
@pytest.mark.parametrize("end", ["round", "pointed"])
def test_a_turned_face_may_end_on_the_axis(end, m):
    """A nose or a tip: the profile ends there, in the pole of the surface."""
    t = np.linspace(0.0, 1.0, 14)

    def nose(t):
        a = 0.5 * np.pi * t
        rho = 5.0 * np.cos(a) if end == "round" else 5.0 * (1.0 - t * t)
        return np.c_[rho, 9.0 * (np.sin(a) if end == "round" else t)]

    P = np.vstack([_turned(nose(t[:-1]), 2.0 * np.pi * np.arange(m) / m), [[0.0, 0.0, 9.0]]])
    i, j = (x.ravel() for x in np.meshgrid(np.arange(12), np.arange(m), indexing="ij"))
    a, b = i * m + j, i * m + (j + 1) % m
    last = 12 * m + np.arange(m)
    tri = np.vstack([np.c_[a, b, b + m], np.c_[a, b + m, a + m],
                     np.c_[last, np.roll(last, -1), np.full(m, len(P) - 1)]])  # fmt: skip
    res = fit_swept(_placed(P), tri, TOL)
    assert res.surface.method == "turned"
    assert res.max_resid < 2e-3
    assert _off(res, _turned(nose(np.linspace(0.0, 0.999, 300)), np.array([0.3, 2.9]))) < 5e-3
    ends = [np.ptp(res.surface.poles[:, k], axis=0).max() for k in (0, -1)]
    assert min(ends) < 1e-9 < max(ends)  # all poles of one end in one point
