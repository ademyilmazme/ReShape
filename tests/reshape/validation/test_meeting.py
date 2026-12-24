"""Common points of two patches: found by Newton's method, proved only where they cross."""

import math

import numpy as np
import pytest

from reshape.geometry.bernstein import restricted
from reshape.validation.meeting import (
    common_points,
    crossing_at,
    crossing_near,
    frames,
    least_distance,
    proved_crossing,
    value,
)


def _patch(f, d: int = 2, w=None) -> np.ndarray:
    """A polynomial patch of degree ``d`` through ``f(s, t)`` at the Greville grid."""
    t = np.linspace(0, 1, d + 1)
    B = np.array([[math.comb(d, i) * x**i * (1 - x) ** (d - i) for i in range(d + 1)] for x in t])
    X = np.array([[f(a, b) for b in t] for a in t], float)
    C = np.einsum("ai,bj,ijk->abk", np.linalg.inv(B), np.linalg.inv(B), X)
    w = np.ones((d + 1, d + 1)) if w is None else w
    return np.concatenate([C * w[..., None], w[..., None]], 2)


def _plane(z0: float = 0.0, slope: float = 0.0) -> np.ndarray:
    return _patch(lambda a, b: (10 * a, 10 * b, z0 + slope * (10 * a - 4.3)))


def _dome(gap: float, r: float = 50.0) -> np.ndarray:
    """A paraboloid that opens upwards, ``gap`` above ``z = 0`` at its lowest point."""
    return _patch(lambda a, b: (10 * a, 10 * b,
                                gap + (10 * a - 4) ** 2 / (2 * r)
                                + (10 * b - 6) ** 2 / (2 * r)))  # fmt: skip


def test_derivatives_agree_with_differences():
    rng = np.random.default_rng(0)
    P = _patch(lambda a, b: (a + b * b, b - a * b, a * a), 2, rng.uniform(0.6, 1.5, (3, 3)))
    s, t, h = np.array([0.3]), np.array([0.7]), 1e-6
    _, du, dv = frames(P[None], s, t)
    nu = (frames(P[None], s + h, t)[0] - frames(P[None], s - h, t)[0]) / (2 * h)
    nv = (frames(P[None], s, t + h)[0] - frames(P[None], s, t - h)[0]) / (2 * h)
    assert np.abs(du - nu).max() < 1e-8
    assert np.abs(dv - nv).max() < 1e-8


@pytest.mark.parametrize("deg", [90.0, 5.0, 0.05])
def test_a_crossing_is_found_and_proved(deg):
    A, B = _plane(), _plane(slope=math.tan(math.radians(min(deg, 80.0))))
    x, pts, dist = common_points(A[None], B[None])
    assert dist[0] < 1e-9
    proof = proved_crossing(A, B, x[0])
    assert proof is not None
    assert proof["normals_deg"] == pytest.approx(min(deg, 80.0), rel=1e-6)
    assert abs(pts[0][0] - 4.3) < 1e-8


def test_rational_patches_cross():
    # two quarter cylinders of radius 5 whose axes cross at right angles
    k = math.sqrt(0.5)
    arc = np.array([[5.0, 0.0], [5.0, 5.0], [0.0, 5.0]])
    w = np.array([1.0, k, 1.0])
    A = np.array([[[*p, z, 1.0] for z in (-6.0, 1.0, 6.0)] for p in arc]) * w[:, None, None]
    B = A[..., [2, 1, 0, 3]] + np.array([0.3, 0.2, 0.1, 0.0]) * A[..., 3:]
    x, _, dist = common_points(A[None], B[None])
    assert dist[0] < 1e-9
    assert proved_crossing(A, B, x[0]) is not None


@pytest.mark.parametrize("gap", [0.0, 1e-9, 1e-12, 1e-15])
def test_a_tangential_contact_or_a_tiny_gap_is_never_proved(gap):
    # the computed points are as close as rounding allows, with a contact or without one
    A, B = _plane(), _dome(gap)
    x, _, dist = common_points(A[None], B[None])
    assert dist[0] < 1e-7
    assert proved_crossing(A, B, x[0]) is None


def test_patches_apart_have_no_common_point():
    A, B = _plane(), _dome(1e-4)
    assert common_points(A[None], B[None])[2][0] >= 0.99e-4


def _cell(P, s0, s1, t0, t1):
    s, t = np.array([[s0], [s1]]), np.array([[t0], [t1]])
    return restricted(restricted(P[None], 1, *s), 2, *t)


@pytest.mark.parametrize("gap", [1e-4, 1e-6, 0.0])
def test_the_closest_points_of_nearly_parallel_cells_are_found(gap):
    """Cells 0.01 mm across that overlap in part, around the lowest point of the dome: Newton's
    method for a common point runs off to their rims."""
    A = _cell(_plane(), 0.3994, 0.4004, 0.5994, 0.6004)
    B = _cell(_dome(gap), 0.3997, 0.4007, 0.5998, 0.6008)
    d = least_distance(A, B)[0]
    assert gap - 1e-12 <= d <= gap + 0.005**2 / 50.0


def test_cells_that_cross_have_a_common_point():
    A, B = _cell(_plane(), 0.4, 0.5, 0.2, 0.3), _cell(_plane(slope=2.0), 0.35, 0.45, 0.25, 0.35)
    assert least_distance(A, B)[0] < 1e-12


def test_a_dome_dipping_through_a_plane_crosses_along_a_small_loop():
    # 1e-6 mm deep: a loop of radius 0.01 mm. Newton ends at its side, which is a crossing
    A, B = _plane(), _dome(-1e-6)
    x, pts, dist = common_points(A[None], B[None])
    assert dist[0] < 1e-9
    r = math.hypot(pts[0][0] - 4, pts[0][1] - 6)
    assert r == pytest.approx(0.01, rel=1e-3)
    assert proved_crossing(A, B, x[0]) is not None


def test_face_parameters_reach_the_right_place_on_an_arc():
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder

    from reshape.kernel import ShapeHandle
    from reshape.kernel.bezier import face_patches

    cyl = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5, 10).Shape(), "t", prefix="a")
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(40, 40, 4).Shape(), "t", prefix="b")
    fc = face_patches(cyl, cyl.index.surface_types.index("cylinder"))
    for u in (0.1, 0.77, 2.0, 4.4, 6.2):
        want = (5 * math.cos(u), 5 * math.sin(u), 3.0)
        assert np.abs(value(fc, (u, 3.0)) - want).max() < 1e-9
    top = next(face_patches(box, k) for k in range(6)
               if abs(face_patches(box, k).ctrl[..., 2] - 4.0).max() < 1e-9)  # fmt: skip
    u = 0.6
    xy = value(fc, (u, 4.0))
    grid = [(a, b) for a in np.linspace(0, 40, 9) for b in np.linspace(0, 40, 9)]
    at = min(((a, b) for a in (xy[0], xy[1], -xy[0], -xy[1]) for b in (xy[0], xy[1], -xy[0], -xy[1])
              if value(top, (a, b)) is not None),
             key=lambda q: np.linalg.norm(value(top, q) - xy), default=grid[0])  # fmt: skip
    assert np.linalg.norm(value(top, at) - xy) < 1e-9
    proof = crossing_at(fc, (u, 4.0), top, at)
    assert proof is not None
    assert proof["normals_deg"] == pytest.approx(90.0)


def _faces():
    """A cylinder of radius 5 about z, 10 long, and two planes: across it at z = 4, and along it,
    touching it at x = 5."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

    from reshape.kernel import ShapeHandle
    from reshape.kernel.bezier import face_patches

    cyl = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5, 10).Shape(), "t", prefix="a")
    out = [face_patches(cyl, cyl.index.surface_types.index("cylinder"))]
    for p, n, x in (((0, 0, 4), (0, 0, 1), (1, 0, 0)), ((5, 0, 0), (1, 0, 0), (0, 1, 0))):
        pln = gp_Pln(gp_Ax3(gp_Pnt(*map(float, p)), gp_Dir(*n), gp_Dir(*x)))
        face = BRepBuilderAPI_MakeFace(pln, -9.0, 9.0, -9.0, 9.0).Face()
        out.append(face_patches(ShapeHandle.from_shape(face, "p", prefix="p"), 0))
    return out


def test_a_crossing_is_found_from_places_beside_it():
    cyl, across, _ = _faces()
    border = float(cyl.arcs[0][1])
    a, u = (border - 0.02, 3.6), border + 0.1
    b = (4.8 * math.cos(u), 4.8 * math.sin(u))  # on the other side of the cylinder's piece
    got = crossing_near(cyl, a, across, b, 1.0)
    assert got["normals_deg"] == pytest.approx(90.0)
    assert np.abs(np.diff(got["points"], axis=0)).max() < 1e-9
    x, y, z = got["points"][0]
    assert math.hypot(x, y) == pytest.approx(5.0)
    assert z == pytest.approx(4.0)
    assert border < math.atan2(y, x) % (2 * math.pi) < u
    assert crossing_near(cyl, a, across, b, 0.2) is None  # 0.4 mm away


def test_a_touch_is_no_crossing_whatever_the_angle():
    cyl, _, beside = _faces()
    for angle in (None, 10.0, 0.01):
        assert crossing_near(cyl, (0.01, 3.0), beside, (0.0, 3.0), 1.0, angle) is None


def test_a_crossing_at_a_small_angle_needs_no_proof_where_it_is_compared():
    """Two planes at 1e-9 rad: nothing is proved, but the angle is as large as asked."""
    _, across, _ = _faces()
    assert crossing_near(across, (1.0, 1.0), across, (1.0, 1.0), 1.0) is None
    assert crossing_near(across, (1.0, 1.0), across, (1.0, 1.0), 1.0, 0.01) is None
