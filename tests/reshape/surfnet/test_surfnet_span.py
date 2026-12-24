"""The bound of an edge's distance from its face over the complete edge (report 39)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.geometry.unroll import covering
from reshape.surfnet.span import CurveForm, SpanStatus, SurfaceForm, span_bound, taylor

RNG = np.random.default_rng(3)
X, Y, Z, ORIGIN = *np.eye(3), np.zeros(3)


@pytest.fixture(autouse=True)
def _the_same_numbers_in_any_order():
    RNG.bit_generator.state = np.random.default_rng(3).bit_generator.state


def _flat(knots: list[float], p: int) -> np.ndarray:
    return np.r_[[knots[0]] * p, knots, [knots[-1]] * p].astype(float)


def _pcurve(weights=None) -> CurveForm:
    poles = np.c_[np.linspace(0.05, 0.95, 7), 0.5 + 0.35 * RNG.uniform(-1, 1, 7)]
    w = np.ones(7) if weights is None else weights
    return CurveForm("bspline", poles=poles, weights=w, knots=_flat([0, 0.3, 0.5, 0.8, 1], 3), p=3)


def _patch(rational: bool) -> SurfaceForm:
    k = _flat([0, 0.4, 0.7, 1], 3)
    g = np.linspace(0, 10, 6)
    P = np.array([[(a, b, RNG.normal()) for b in g] for a in g])
    W = RNG.uniform(0.6, 1.4, (6, 6)) if rational else np.ones((6, 6))
    return SurfaceForm("bspline", patch=Patch(P, W, k, k, 3, 3))


def _curve_near(S: SurfaceForm, q: CurveForm) -> CurveForm:
    """A cubic through a few points of the image of ``q``: off it between them."""
    kn = _flat([0, 0.25, 0.5, 0.75, 1], 3)
    g = np.array([kn[i + 1 : i + 4].mean() for i in range(7)])
    return CurveForm("bspline", poles=S.at(q.at(g)[0])[0], weights=np.ones(7), knots=kn, p=3)


def _dense(S, q, C, t0=0.0, t1=1.0) -> float:
    t = np.linspace(t0, t1, 20001)
    return float(np.linalg.norm(S.at(q.at(t)[0])[0] - C.at(t)[0], axis=1).max())


SURFACES = {
    "patch": lambda: _patch(False),
    "rational patch": lambda: _patch(True),
    "plane": lambda: SurfaceForm("plane", ORIGIN, X, Y, Z),
    "cylinder": lambda: SurfaceForm("cylinder", ORIGIN, X, Y, Z, 5.0),
    "cone": lambda: SurfaceForm("cone", ORIGIN, X, Y, Z, 5.0, angle=0.4),
    "sphere": lambda: SurfaceForm("sphere", ORIGIN, X, Y, Z, 5.0),
    "torus": lambda: SurfaceForm("torus", ORIGIN, X, Y, Z, 9.0, 2.0),
    "extrusion": lambda: SurfaceForm(
        "extrusion", z=Z, curve=CurveForm("conic", ORIGIN, 3 * X, 2 * Y)
    ),
    "revolution": lambda: SurfaceForm(
        "revolution", o=ORIGIN, z=Z, curve=CurveForm("line", 4 * X, (X + Z) / math.sqrt(2))
    ),
}


@pytest.mark.parametrize("name", SURFACES)
def test_the_bound_encloses_the_largest_deviation(name):
    S, q = SURFACES[name](), _pcurve()
    C = _curve_near(S, q)
    true = _dense(S, q, C)
    b = span_bound(S, q, C, 0.0, 1.0, 1.03 * true)
    assert b.lower_mm <= true * (1 + 1e-6)  # (the largest value may lie between the dense points)
    assert b.upper_mm >= true * (1 - 1e-9)
    assert b.status is SpanStatus.WITHIN  # and it is sharp to 3 %
    assert span_bound(S, q, C, 0.0, 1.0, 0.98 * true).status is SpanStatus.EXCEEDS


def test_the_bound_is_as_sharp_with_very_unequal_weights():
    """The largest weight of the surface is more than twice the least."""
    over = []
    for _ in range(20):
        S, q = _patch(True), _pcurve()
        C = _curve_near(S, q)
        true = _dense(S, q, C)
        over.append(span_bound(S, q, C, 0.0, 1.0, 1.0001 * true).upper_mm / true)
    assert min(over) >= 1.0 - 1e-9
    assert max(over) <= 1.01


def test_a_deviation_between_the_usual_check_points_is_found():
    """OpenCascade compares an edge with its face at 23 points; a wiggle that vanishes at all of
    them leaves the edge with a tolerance far too small."""
    k = _flat(np.linspace(0, 1, 23).tolist(), 2)
    n = len(k) - 3
    poles = np.c_[np.array([k[i + 1 : i + 3].mean() for i in range(n)]), np.zeros(n)]
    poles[1:-1:2, 1] = 0.01
    poles[2:-1:2, 1] = -0.01
    q = CurveForm("bspline", poles=poles, weights=np.ones(n), knots=k, p=2)
    plane, line = SurfaceForm("plane", ORIGIN, X, Y, Z), CurveForm("line", ORIGIN, X)
    t = np.linspace(0, 1, 23)
    at_23 = float(np.linalg.norm(plane.at(q.at(t)[0])[0] - line.at(t)[0], axis=1).max())
    b = span_bound(plane, q, line, 0.0, 1.0, 1.01 * at_23)
    assert at_23 < 0.5 * b.lower_mm
    assert b.status is SpanStatus.EXCEEDS


def test_an_exact_edge_is_proven_to_be_exact():
    """A circle on a cylinder and on the plane that cuts it."""
    circle = CurveForm("conic", 7 * Z, 5 * X, 5 * Y)
    cyl, plane = SurfaceForm("cylinder", ORIGIN, X, Y, Z, 5.0), SurfaceForm("plane", 7 * Z, X, Y, Z)
    on_cyl = CurveForm("line", np.array([0.0, 7.0]), np.array([1.0, 0.0]))
    on_plane = CurveForm("conic", np.zeros(2), 5 * np.eye(2)[0], 5 * np.eye(2)[1])
    for S, q in ((cyl, on_cyl), (plane, on_plane)):
        b = span_bound(S, q, circle, 0.0, 2 * math.pi, 1e-7)
        assert b.status is SpanStatus.WITHIN
        assert b.upper_mm < 1e-8


def test_a_rational_pcurve_on_an_angle_is_not_claimed():
    q = _pcurve(np.r_[1, 2, 1, 2, 1, 2, 1.0])
    S = SURFACES["cylinder"]()
    b = span_bound(S, q, _curve_near(S, q), 0.0, 1.0, 100.0)
    assert b.status is SpanStatus.ESTIMATED
    assert math.isinf(b.upper_mm)


def _closed(n: int = 8) -> CurveForm:
    """A closed plane cubic whose seam at t = 0 is as smooth as its other knots."""
    a = np.arange(n) * 2 * math.pi / n
    P = np.c_[7 * np.cos(a), 4 * np.sin(a), np.zeros(n)]
    return CurveForm("bspline", poles=np.vstack([P, P[:3]]), weights=np.ones(n + 3),
                     knots=np.arange(-3, n + 4, dtype=float), p=3, period=float(n))  # fmt: skip


def test_an_edge_across_the_seam_of_its_own_curve_is_examined_to_its_end():
    """Clipped to one period, all of the edge behind the seam was compared with a single point."""
    C = _closed()
    P, k = covering(np.c_[C.poles, C.weights], C.knots, 3, 5.0, 12.0, 8.0)
    q = CurveForm("bspline", poles=P[:, :2].copy(), weights=np.ones(len(P)), knots=k, p=3)
    plane = SurfaceForm("plane", ORIGIN, X, Y, Z)
    exact = span_bound(plane, q, C, 5.0, 12.0, 1e-7)
    assert exact.status is SpanStatus.WITHIN
    assert exact.upper_mm < 1e-10
    behind = np.flatnonzero(k[: len(P)] >= 9.0)[0]  # moves the pcurve only for t > 9
    q.poles[behind] += (0.0, 0.5)
    b = span_bound(plane, q, C, 5.0, 12.0, 0.1)
    assert b.status is SpanStatus.EXCEEDS
    assert 0.2 < b.lower_mm <= b.upper_mm < 0.5
    assert span_bound(plane, q, C, 5.0, 8.9, 1e-7).status is SpanStatus.WITHIN


def test_the_range_of_a_pcurve_is_bounded_between_its_samples_too():
    """An arc that bulges over the border of its surface between two sample points."""
    q = _pcurve()
    q.poles[:, 1] = RNG.normal(size=7)
    lo, hi = q.reach(0.0, 1.0)
    P = q.at(np.linspace(0, 1, 20001))[0]
    assert (lo <= P.min(axis=0)).all()
    assert (hi >= P.max(axis=0)).all()
    assert (hi - lo <= 1.05 * np.ptp(P, axis=0)).all()


@pytest.mark.parametrize("past", [1e-16, 1e-12])
def test_the_range_of_a_pcurve_that_ends_past_its_knots_by_rounding(past):
    """Fusion 360 32074: the edge ends one rounding step behind the last knot."""
    q = _pcurve()
    q = CurveForm("bspline", poles=1e3 * q.poles, weights=q.weights, knots=1e3 * q.knots, p=3)
    lo, hi = q.reach(-1e3 * past, 1e3 * (1.0 + past))
    P = q.at(np.linspace(0.0, 1e3, 20001))[0]
    assert np.all(lo <= P.min(axis=0) + 1e-9)
    assert np.all(hi >= P.max(axis=0) - 1e-9)
    size = np.ptp(P, axis=0)
    assert np.all(P.min(axis=0) - lo <= 0.02 * size)
    assert np.all(hi - P.max(axis=0) <= 0.02 * size)


def test_the_remainder_of_a_profile_follows_its_radii_not_the_piece():
    """The chord of a short arc of an extruded circle of a metre: its sagitta is 4.5e-7 mm."""
    R, h = 1000.0, 3e-5
    S = SurfaceForm("extrusion", z=Z, curve=CurveForm("conic", ORIGIN, R * X, R * Y))
    q = CurveForm("line", np.zeros(2), np.array([1.0, 0.0]))
    a, b = (S.at(np.array([[t, 0.0]]))[0][0] for t in (-h, h))
    chord = CurveForm("line", 0.5 * (a + b), (b - a) / (2 * h))
    assert span_bound(S, q, chord, -h, h, 1.0).upper_mm >= R * (1 - math.cos(h))


def test_weights_that_only_a_subdivision_shows_to_be_positive():
    w = np.array([1.0, 10.0, 10.0, 1.0])
    P = np.array([[0.0, 0, 0], [1, 2, 0], [3, 2, 0], [4, 0, 0]])
    k = np.repeat([0.0, 1.0], 4)
    C = CurveForm("bspline", poles=P, weights=w, knots=k, p=3)
    q = CurveForm("bspline", poles=P[:, :2], weights=w, knots=k, p=3)
    b = span_bound(SurfaceForm("plane", ORIGIN, X, Y, Z), q, C, 0.0, 1.0, 1e-7)
    assert b.status is SpanStatus.WITHIN


def test_a_number_that_is_none_proves_nothing():
    q, plane = _pcurve(), SurfaceForm("plane", ORIGIN, X, Y, Z)
    C = _curve_near(plane, q)
    C.poles[3] = np.nan
    b = span_bound(plane, q, C, 0.0, 1.0, 0.1)
    assert b.status is SpanStatus.ESTIMATED
    assert math.isinf(b.upper_mm)


def test_an_edge_beyond_what_it_states_is_still_bounded_closely():
    """The tolerance a file states is not the only limit an edge is judged by."""
    S, q = SURFACES["cylinder"](), _pcurve()
    C = _curve_near(S, q)
    true = _dense(S, q, C)
    b = span_bound(S, q, C, 0.0, 1.0, 0.01 * true)
    assert b.status is SpanStatus.EXCEEDS
    assert true * (1 - 1e-9) <= b.upper_mm <= 1.03 * true


def _falling(share: float) -> tuple[Patch, CurveForm, CurveForm]:
    """A flat sheet whose weights fall steeply to its last knot, a line on it that passes this
    knot by ``share``, and the straight edge there."""
    k = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, 9), [1.0] * 3]
    x, y = np.meshgrid(np.linspace(0, 40, 11), np.linspace(0, 20, 2), indexing="ij")
    w = np.ones((11, 2))
    w[-1] = 0.5
    sheet = Patch(np.stack([x, y, 0 * x], -1), w, k, np.array([0.0, 0.0, 1.0, 1.0]), 3, 1)
    q = CurveForm("line", np.array([0.0, 0.3]), np.array([1.0 + share, 0.0]))
    return sheet, q, CurveForm("line", np.array([0.0, 6.0, 0.0]), 40.0 * X)


@pytest.mark.parametrize(("share", "sure"), [(0.0, True), (0.02, True), (0.06, False)])
def test_weights_that_go_through_zero_beyond_the_knots_prove_nothing(share, sure):
    """It raised ``weights must be positive``, and the check of the whole solid ended."""
    sheet, q, C = _falling(share)
    b = span_bound(SurfaceForm("bspline", patch=sheet), q, C, 0.0, 1.0, 1e-7)
    assert (b.status is not SpanStatus.ESTIMATED) is sure
    assert math.isfinite(b.upper_mm) is sure
    # the same weights along an edge
    k, w = sheet.uknots, sheet.weights[:, 0]
    curve = CurveForm("bspline", poles=sheet.poles[:, 0], weights=w, knots=k, p=3)
    assert (curve.over(0.0, 1.0 + share) is not None) is sure


def test_the_angle_along_a_parabola_is_not_taken_for_less(monkeypatch):
    """Four samples of ``t^2`` gave 0.38 of its range, not half: a Taylor polynomial of too low a
    degree, and too small a remainder."""
    seen = []
    monkeypatch.setattr("reshape.surfnet.span.taylor", lambda h, s: seen.append(h) or taylor(h, s))
    q = CurveForm("parabola", np.zeros(2), np.array([0.4, 0.0]), np.array([0.0, 1.0]))
    S = SURFACES["cylinder"]()
    C = CurveForm("line", S.at(np.zeros((1, 2)))[0][0], Z)
    b = span_bound(S, q, C, -1.0, 1.0, 0.1)
    assert max(seen) >= 0.2 - 1e-12  # half of what u = 0.4 t^2 varies by
    assert b.lower_mm <= _dense(S, q, C, -1.0, 1.0) <= b.upper_mm


def test_the_taylor_remainder_bounds_a_sine():
    k, rem = taylor(0.5, 100.0)
    x = np.linspace(-0.5, 0.5, 1001)
    for mid in (0.0, 0.7, 2.0):
        got = sum(np.sin(mid + n * math.pi / 2) * x**n / math.factorial(n) for n in range(k + 1))
        assert np.abs(got - np.sin(mid + x)).max() <= rem + 1e-15
    assert 100.0 * rem <= 1e-10
