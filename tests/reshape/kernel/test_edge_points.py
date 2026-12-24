"""The points of a new edge (report 39): a point keeps to its own side of a thin part, and a corner
stays where the edge has one."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.kernel.foot import Foot, project_point
from reshape.kernel.tangency import ordered_points


def _folded(gap: float, length: float = 20.0):
    """A smooth surface that runs along y = -gap/2, round an edge at x = length, and back along
    y = +gap/2."""
    x = np.r_[np.linspace(0.0, length - 1.0, 12), length + 0.5 * gap,
              np.linspace(length - 1.0, 0.0, 12)]  # fmt: skip
    y = np.r_[np.full(12, -0.5 * gap), 0.0, np.full(12, 0.5 * gap)]
    pts = TColgp_Array2OfPnt(1, len(x), 1, 3)
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        for j, z in enumerate((0.0, 5.0, 10.0)):
            pts.SetValue(i + 1, j + 1, gp_Pnt(float(a), float(b), z))
    f = GeomAPI_PointsToBSplineSurface()
    f.Interpolate(pts)
    return f.Surface()


@pytest.mark.parametrize("gap", [0.05, 0.2, 0.45])
def test_a_point_on_one_side_of_a_thin_edge_has_its_foot_there(gap):
    """The last foot, on the other side, is close and a local minimum: it is not the nearest."""
    s = _folded(gap)
    u, v = np.linspace(0.12, 0.36, 9), 0.5
    b = s.Bounds()
    for x in u:
        lower = np.array(s.Value(b[0] + x * (b[1] - b[0]), v * (b[2] + b[3])).Coord())
        upper = np.array(s.Value(b[1] - x * (b[1] - b[0]), v * (b[2] + b[3])).Coord())
        for p in (lower, upper, lower):
            assert np.linalg.norm(project_point(s, p)[0] - p) < 1e-6


def _nearest(s, p: np.ndarray) -> np.ndarray:
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf

    return np.array(GeomAPI_ProjectPointOnSurf(gp_Pnt(*p), s).NearestPoint().Coord())


@pytest.mark.parametrize("gap", [0.08, 0.2, 0.45])
def test_a_point_that_goes_from_one_side_to_the_other_changes_its_foot(gap):
    """Points 0.03 mm apart on their way through a thin plate, inside and outside of it: the
    search is only asked again where another foot may be nearer, and none is missed."""
    s = _folded(gap)
    for x in (4.0, 11.0, 17.5):
        for y in np.arange(-1.5 * gap, 1.5 * gap, 0.03):
            p = np.array([x + 0.3 * y, y, 4.0 + y])
            foot, want = project_point(s, p)[0], _nearest(s, p)
            assert np.linalg.norm(foot - p) < np.linalg.norm(want - p) + 1e-6


def test_the_search_is_not_repeated_along_a_single_sheet(monkeypatch):
    """Along an edge 0.02 mm beside its surface every point was searched on the whole surface."""
    s = _folded(8.0)
    foot = Foot(s)
    n, search = [], foot.search

    class Counted:
        def Perform(self, p):
            n.append(1)
            search.Perform(p)

        def __getattr__(self, name):
            return getattr(search, name)

    foot.search = Counted()
    for x in np.linspace(2.0, 16.0, 400):
        p = np.array([x, -4.02, 5.0])
        assert np.linalg.norm(foot(p)[0] - _nearest(s, p)) < 1e-5
    assert len(n) < 80  # one per NEAR_MM


def _wedge(inside: bool):
    """Two flat sheets 6 degrees apart that meet at x = 0: there one surface ends and begins, or
    has a crease ``inside``."""
    h = 20.0 * np.tan(np.radians(3.0))
    side = np.linspace(0.0, 1.0, 5)[:, None] * [[-20.0, h]]
    back = (side * [1, -1])[::-1]
    P = np.r_[back, side[1:]] if inside else np.r_[side, [[-22.0, 0.0]], back]
    n = len(P)
    pts = TColgp_Array2OfPnt(1, n, 1, 2)
    knots, often = TColStd_Array1OfReal(1, n), TColStd_Array1OfInteger(1, n)
    for i, (x, y) in enumerate(P):
        knots.SetValue(i + 1, float(i))
        often.SetValue(i + 1, 2 if i in (0, n - 1) else 1)
        for j, z in enumerate((0.0, 10.0)):
            pts.SetValue(i + 1, j + 1, gp_Pnt(float(x), float(y), z))
    high, twice = TColStd_Array1OfReal(1, 2), TColStd_Array1OfInteger(1, 2)
    for i in (1, 2):
        high.SetValue(i, i - 1.0)
        twice.SetValue(i, 2)
    return Geom_BSplineSurface(pts, knots, high, often, twice, 1, 1, False, False)


@pytest.mark.parametrize("inside", [False, True])
def test_beside_a_sharp_edge_the_foot_does_not_depend_on_the_point_before(inside):
    """The kernel's search says nothing of a sheet that ends: an aerofoil's rim went from its
    trailing edge back along the side it had come from, as the last foot was there."""
    s = _wedge(inside)
    t = np.tan(np.radians(3.0))
    at = [(0.0, 0.0), (-0.02, 1), (-0.02, -1), (-0.3, 1), (-0.05, -1), (-0.1, 1), (-0.1, -1)]
    X = np.array([[x, y * -x * t, 4.0 + x] for x, y in at])
    foot = Foot(s)
    for i in np.random.default_rng(0).integers(0, len(X), 60).tolist():
        assert np.linalg.norm(foot(X[i])[0] - X[i]) < 1e-9
    # and beside the sheets, where the other one is only a little farther
    for x in (-0.05, -0.2, -0.45):
        for off in (0.001, 0.01, -0.01):
            for side in (1, -1):
                p = np.array([x, side * (-x * t + off), 5.0])
                want = min(np.linalg.norm(_onto(p, k)) for k in (1, -1))
                assert np.linalg.norm(foot(p)[0] - p) == pytest.approx(want, abs=1e-9)


def _onto(p: np.ndarray, side: int) -> np.ndarray:
    """From ``p`` to the nearest point of the half plane ``y = -side x tan(3 deg)``, ``x <= 0``."""
    a = np.radians(3.0)
    d = np.array([-np.cos(a), side * np.sin(a), 0.0])
    q = np.array([p[0], p[1], 0.0])
    return max(float(q @ d), 0.0) * d - q


def test_a_point_beyond_the_end_of_its_sheet_goes_to_the_end():
    """No point of that sheet is right below it: the foot was that on the sheet 0.4 mm behind."""
    s = _folded(0.4)
    b = s.Bounds()
    end = np.array(s.Value(b[0], 0.5 * (b[2] + b[3])).Coord())
    p = end + [-0.01, -0.001, 0.0]
    assert np.linalg.norm(Foot(s)(p)[0] - end) < 1e-6


@pytest.mark.parametrize(("heights", "point"), [
    ([[3, -6, -2], [-2, 7, -8], [6, -7, 8]], [-1, -2, 11]),
    ([[1, 8, 1], [5, -1, -8], [-7, 2, 5]], [-3, -3, -6]),
    ([[2, 8, -6], [5, -3, -3], [4, 1, -2]], [-3, -1, -5]),
])  # fmt: skip
def test_a_point_far_beside_a_corner_goes_to_the_corner(heights, point):
    """The kernel does not name the corner of a surface, and it was only looked at within half a
    millimetre: the foot was one up to 12 mm away, where the corner is 8 mm away."""
    pts, knots, often = TColgp_Array2OfPnt(1, 3, 1, 3), *(a(1, 2) for a in (
        TColStd_Array1OfReal, TColStd_Array1OfInteger))  # fmt: skip
    for i in range(3):
        for j in range(3):
            pts.SetValue(i + 1, j + 1, gp_Pnt(10.0 * i, 10.0 * j, float(heights[i][j])))
    for i in (1, 2):
        knots.SetValue(i, i - 1.0)
        often.SetValue(i, 3)
    s = Geom_BSplineSurface(pts, knots, knots, often, often, 2, 2)
    foot, _ = Foot(s)(np.array(point, float))
    assert np.linalg.norm(foot - [0.0, 0.0, heights[0][0]]) < 1e-9


def _corners(P: np.ndarray, pts: np.ndarray) -> bool:
    return all(np.linalg.norm(pts - p, axis=1).min() < 1e-12 for p in P)


@pytest.mark.parametrize("angle", [20.0, 60.0, 85.0, 90.0, 95.0, 120.0])
def test_a_closed_edge_keeps_its_corner_wherever_it_starts(angle):
    """A drop: two straight sides that meet at ``angle`` and a round end between them."""
    h = np.radians(0.5 * angle)
    side = np.linspace(0.0, 12.0, 13)[:, None] * [[-np.cos(h), np.sin(h)]]
    c = np.array([-12.0 / np.cos(h), 0.0])
    r = 12.0 * np.tan(h)
    a = np.linspace(0.5 * np.pi - h, 1.5 * np.pi + h, 25)[1:-1]
    arc = c + r * np.c_[np.cos(a), np.sin(a)]
    P = np.r_[side, arc, (side * [1, -1])[:0:-1]]
    P = np.c_[P, np.zeros(len(P))]
    for k in range(len(P)):
        q = np.roll(P, k, axis=0)
        out = ordered_points(np.r_[q, q[:1]], True)
        assert _corners(P[:1], out)
        assert _corners(P, out)  # and nothing else is lost


@pytest.mark.parametrize("bulge", [0.05, 0.12, 0.4])
def test_the_curved_side_past_a_right_angle_is_not_cut_off(bulge):
    """Behind a corner of 90 degrees no point is ahead in the direction of the last step."""
    s = np.linspace(0.0, 1.0, 21)
    first = np.c_[10.0 * s, 0.0 * s]
    second = np.c_[10.0 + 40.0 * bulge * s * (1 - s), 10.0 * s]  # an arc that leaves at about 90
    P = np.r_[first, second[1:]]
    P = np.c_[P, np.zeros(len(P))]
    for q in (P, P[::-1]):
        assert _corners(P, ordered_points(q, False))


def test_a_square_rim_keeps_its_four_corners():
    s = np.linspace(-5.0, 5.0, 11)[:-1]
    P = np.concatenate([np.c_[s, s * 0 - 5], np.c_[s * 0 + 5, s], np.c_[-s, s * 0 + 5],
                        np.c_[s * 0 - 5, -s]])  # fmt: skip
    P = np.c_[P, np.zeros(len(P))]
    corners = P[np.abs(P[:, :2]).min(axis=1) == 5.0]
    assert len(corners) == 4
    for k in (0, 3, 17):
        q = np.roll(P, k, axis=0)
        for chain in (np.r_[q, q[:1]], q):  # (an open one through corners as well)
            assert _corners(corners, ordered_points(chain, len(chain) > len(q)))


def test_points_that_step_back_along_a_smooth_edge_are_still_left_out():
    t = 2.0 * np.pi * np.arange(40) / 40
    back = t.copy()
    back[7] = t[5] + 0.03  # behind the one before it
    P = 10.0 * np.c_[np.cos(back), np.sin(back), 0.0 * back]
    out = ordered_points(np.r_[P, P[:1]], True)
    assert len(out) == 40
    a = np.unwrap(np.arctan2(out[:, 1], out[:, 0]))
    assert (np.diff(a) > 0).all()
