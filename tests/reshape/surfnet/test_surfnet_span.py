"""The bound of an edge's distance from its face over the complete edge (report 39)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.geometry.bspline import Patch
from reshape.surfnet.span import CurveForm, SpanStatus, SurfaceForm, span_bound, taylor

RNG = np.random.default_rng(3)
X, Y, Z, ORIGIN = *np.eye(3), np.zeros(3)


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
    assert b.lower_mm <= true * (1 + 1e-9)
    assert b.upper_mm >= true * (1 - 1e-9)
    assert b.status is SpanStatus.WITHIN  # and it is sharp to 3 %
    assert span_bound(S, q, C, 0.0, 1.0, 0.98 * true).status is SpanStatus.EXCEEDS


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


def test_the_taylor_remainder_bounds_a_sine():
    k, rem = taylor(0.5, 100.0)
    x = np.linspace(-0.5, 0.5, 1001)
    for mid in (0.0, 0.7, 2.0):
        got = sum(np.sin(mid + n * math.pi / 2) * x**n / math.factorial(n) for n in range(k + 1))
        assert np.abs(got - np.sin(mid + x)).max() <= rem + 1e-15
    assert 100.0 * rem <= 1e-10
