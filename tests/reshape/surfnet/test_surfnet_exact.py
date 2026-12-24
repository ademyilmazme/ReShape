"""Analytic geometry as B-splines: the same points at the parameters the scales give (report 39)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.surfnet.exact import (
    Scale,
    carried,
    exact_curve,
    exact_patch,
    fitted_curve,
    fitted_patch,
)
from reshape.surfnet.span import CurveForm, SurfaceForm

TURN = 2.0 * math.pi
ORIGIN = np.array([3.0, -2.0, 5.0])
X, Y, _ = np.linalg.qr(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]]))[0].T
Z = np.cross(X, Y)
WAVE = CurveForm(
    "bspline",
    poles=np.array([[14.0, 0, 0], [16, 0, 4], [12, 0, 8], [15, 0, 12]]) @ [X, Y, Z] + ORIGIN,
    weights=np.array([1.0, 0.7, 1.3, 1.0]),
    knots=np.repeat([0.0, 1.0], 4),
    p=3,
)


def _frame(kind: str, **kw) -> SurfaceForm:
    return SurfaceForm(kind, ORIGIN, X, Y, Z, **kw)


CURVES = {
    "line": (CurveForm("line", ORIGIN, 3.0 * X), -1.0, 4.0),
    "arc": (CurveForm("conic", ORIGIN, 7.0 * X, 7.0 * Y), 0.3, 1.1),
    "circle from 40 degrees": (CurveForm("conic", ORIGIN, 7.0 * X, 7.0 * Y), 0.7, 0.7 + TURN),
    "ellipse": (CurveForm("conic", ORIGIN, 7.0 * X, 2.0 * Y), -2.0, 3.5),
    "hyperbola": (CurveForm("hyperbola", ORIGIN, 2.0 * X, 3.0 * Y), -1.5, 2.6),
    "parabola": (CurveForm("parabola", ORIGIN, 0.4 * X, 2.0 * Y), -2.0, 3.0),
    "B-spline": (WAVE, 0.2, 0.9),
}

APEX = -4.0 / math.sin(0.3)
SURFACES = {
    "plane": (_frame("plane"), (-1.0, 2.0), (4.0, 7.0)),
    "cylinder": (_frame("cylinder", r1=6.0), (0.7, -3.0), (0.7 + TURN, 9.0)),
    "cylinder, more than a turn": (_frame("cylinder", r1=6.0), (0.0, 0.0), (7.15, 9.0)),
    "cone to its apex": (_frame("cone", r1=4.0, angle=0.3), (1.0, APEX), (4.0, 5.0)),
    "whole sphere": (
        _frame("sphere", r1=9.0),
        (0.7, -math.pi / 2),
        (0.7 + TURN, math.pi / 2),
    ),
    "torus": (_frame("torus", r1=9.0, r2=2.5), (-0.4, 1.0), (2.0, 1.0 + TURN)),
    "extruded ellipse": (
        _frame("extrusion", curve=CURVES["ellipse"][0]),
        (0.1, -2.0),
        (4.0, 3.0),
    ),
    "turned circle": (
        _frame("revolution", curve=CurveForm("conic", ORIGIN + 9.0 * X, 2.0 * X, 2.0 * Z)),
        (0.2, 0.4),
        (3.0, 2.0),
    ),
    "turned B-spline": (_frame("revolution", curve=WAVE), (0.5, 0.0), (0.5 + TURN, 1.0)),
}


@pytest.mark.parametrize("name", CURVES)
def test_a_curve_keeps_its_points(name):
    form, a, b = CURVES[name]
    curve, scale = exact_curve(form, a, b)
    s = np.linspace(a, b, 401)
    t = scale.back(s)
    assert t[0] == pytest.approx(a, abs=1e-12)
    assert t[-1] == pytest.approx(b, abs=1e-12)
    assert (np.diff(t) > 0).all()
    assert np.abs(scale.to(t) - s).max() < 1e-12 * max(1.0, abs(a), abs(b))
    assert np.linalg.norm(curve.evaluate(s) - form.at(t)[0], axis=1).max() < 1e-12 * 30


@pytest.mark.parametrize("name", SURFACES)
def test_a_surface_keeps_its_points(name):
    form, lo, hi = SURFACES[name]
    patch, (U, V) = exact_patch(form, np.array(lo), np.array(hi))
    assert patch.u_range == pytest.approx((lo[0], hi[0]))
    assert patch.v_range == pytest.approx((lo[1], hi[1]))
    u, v = (x.ravel() for x in np.meshgrid(np.linspace(lo[0], hi[0], 61),
                                           np.linspace(lo[1], hi[1], 53)))  # fmt: skip
    want = form.at(np.column_stack([U.back(u), V.back(v)]))[0]
    assert np.linalg.norm(patch.evaluate(u, v) - want, axis=1).max() < 1e-12 * 60
    assert (patch.weights > 0).all()


def test_a_whole_turn_closes_to_the_last_digit():
    patch, _ = exact_patch(*SURFACES["whole sphere"])
    assert np.array_equal(patch.poles[0], patch.poles[-1])
    assert np.array_equal(
        patch.poles[:, 0], np.repeat(patch.poles[:1, 0], len(patch.poles), axis=0)
    )


def _wavy(lo, hi) -> CurveForm:
    """A trimming curve in the angles of a face, with a corner in the middle."""
    s = np.array([0.0, 0.2, 0.35, 0.5, 0.8, 0.9, 1.0])
    bend = np.array([0.0, 0.15, -0.1, 0.0, 0.2, 0.05, 0.0])
    P = np.array(lo) + np.column_stack([s, np.clip(s + bend, 0, 1)]) * (np.array(hi) - np.array(lo))
    return CurveForm(
        "bspline", poles=P, weights=np.ones(7), knots=np.r_[[0.0] * 4, [0.5] * 3, [1.0] * 4], p=3
    )


@pytest.mark.parametrize("name", [n for n in SURFACES if n != "plane"])
def test_a_trimming_curve_stays_on_the_same_points(name):
    """What the kernel's conversion projects anew: up to 53 mm beside the edge on a CAD part."""
    form, lo, hi = SURFACES[name]
    patch, (U, V) = exact_patch(form, np.array(lo), np.array(hi))
    q = _wavy(lo, hi)
    for T in (Scale(0.0, 1.0), exact_curve(CurveForm("conic", ORIGIN, X, Y), 0.0, 1.0)[1]):
        new = carried(q, T, U, V)
        s = np.linspace(0.0, 1.0, 1001)
        uv = new.evaluate(s)
        want = form.at(q.at(T.back(s))[0])[0]
        assert np.linalg.norm(patch.evaluate(uv[:, 0], uv[:, 1]) - want, axis=1).max() < 1e-8


def test_a_straight_one_stays_straight_and_a_circle_in_a_plane_a_circle():
    circle = CurveForm("conic", ORIGIN, 6.0 * X, 6.0 * Y)
    _, T = exact_curve(circle, 0.7, 0.7 + TURN)
    form, lo, hi = SURFACES["cylinder"]
    _, (U, V) = exact_patch(form, np.array(lo), np.array(hi))
    rim = carried(CurveForm("line", np.array([0.0, 2.0]), np.array([1.0, 0.0])), T, U, V)
    assert (rim.p, rim.n) == (1, 2)
    plain = Scale(-9.0, 9.0), Scale(-9.0, 9.0)
    flat = carried(
        CurveForm("conic", np.zeros(2), np.array([6.0, 0]), np.array([0, 6.0])), T, *plain
    )
    assert flat.p == 2
    s = np.linspace(0.7, 0.7 + TURN, 200)
    a = T.back(s)
    assert (
        np.abs(flat.evaluate(s)[:, :2] - 6.0 * np.column_stack([np.cos(a), np.sin(a)])).max()
        < 1e-13
    )
    assert carried(CurveForm("line", np.zeros(2), np.ones(2)), Scale(0.0, 1.0), *plain) is None


def test_a_function_without_an_exact_form_is_interpolated_in_its_own_parameters():
    """An offset surface with a crease: 1e-6 mm, and the crease stays where it is."""

    def at(u, v):
        u, v = np.meshgrid(u, v, indexing="ij")
        z = 3.0 * np.sin(u) * np.cos(0.5 * v) + 0.4 * np.abs(u - 1.0) * v
        return np.stack([5 * u, 4 * v, z], axis=2)

    u = np.array([0.0, 1.0, 2.5]), np.array([False, True, False])
    v = np.array([0.0, 3.0]), np.zeros(2, bool)
    patch, off = fitted_patch(at, u, v, 1e-6)
    a, b = np.linspace(0.0, 2.5, 101), np.linspace(0.0, 3.0, 67)
    A, B = np.meshgrid(a, b, indexing="ij")
    d = np.linalg.norm(patch.evaluate(A.ravel(), B.ravel()).reshape(101, 67, 3) - at(a, b), axis=2)
    assert off < 2e-6
    assert d.max() < 2e-6
    assert np.sum(patch.uknots == 1.0) == patch.p
    curve, off = fitted_curve(lambda t: at(t, np.array([2.0]))[:, 0], *u, np.full(3, 1e-6))
    assert off < 2e-6
    assert np.abs(curve.evaluate(a) - at(a, np.array([2.0]))[:, 0]).max() < 2e-6


def test_equal_weights_of_a_plane_stay_equal():
    patch, _ = exact_patch(*SURFACES["plane"])
    assert isinstance(patch, Patch)
    assert np.ptp(patch.weights) == 0.0


def _bent(width: float):
    """A sheet that turns up by 60 degrees within ``width`` of its range, and is flat beside it."""

    def at(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = (np.asarray(u) - 0.37) / width
        rise = width * (np.logaddexp(s, -s)) * np.tan(np.radians(30.0))
        return np.stack(np.broadcast_arrays(20.0 * np.asarray(u)[:, None], 5.0 * np.asarray(v),
                                            20.0 * rise[:, None]), axis=-1)  # fmt: skip

    return at


@pytest.mark.parametrize("width", [0.05, 0.004, 0.0005])
def test_a_sharp_turn_gets_the_cells_it_needs(width):
    """64 equal cells were too wide for it: the copy of an offset surface was up to 0.6 mm off."""
    at, breaks = _bent(width), (np.array([0.0, 1.0]), np.array([False, False]))
    patch, off = fitted_patch(at, breaks, breaks, 1e-6)
    assert off < 2e-6
    u = np.sort(np.r_[np.linspace(0, 1, 501), 0.37 + width * np.linspace(-5, 5, 501)])
    v = np.linspace(0, 1, 3)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    got = patch.evaluate(uu.ravel(), vv.ravel()).reshape(*uu.shape, 3)
    assert np.linalg.norm(got - at(u, v), axis=2).max() < 2e-6
    assert patch.nu < 200  # and only there: equal cells would be thousands
    assert patch.nv == 6


def test_what_cannot_be_interpolated_ends_and_says_how_far_off_it_is():
    """A jump of the direction that no break announces: the cells beside it end at ``FINEST``."""

    def at(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.stack(np.broadcast_arrays(20.0 * u[:, None], 5.0 * v,
                                            1e3 * np.abs(u - 0.37)[:, None]), axis=-1)  # fmt: skip

    breaks = np.array([0.0, 1.0]), np.array([False, False])
    patch, off = fitted_patch(at, breaks, breaks, 1e-6)
    assert 1e-5 < off < 1.0
    assert patch.nu < 400
