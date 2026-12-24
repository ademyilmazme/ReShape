"""Trimming curves of kept analytic faces are finer towards the ends of an edge (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.primitives import AnalyticFace, eval_primitive
from reshape.kernel.analytic import ROUNDS, TIP_LEAST_MM, TIP_OPENS, fit_pcurve

TOL = 1e-4  # mm
AXES = {"O": np.array([1.0, -2.0, 0.5]), "z": np.array([0.0, 0.0, 1.0]),
        "x": np.array([1.0, 0.0, 0.0])}  # fmt: skip


def _face(kind: str, **sizes) -> AnalyticFace:
    return AnalyticFace(kind, AXES | sizes, AXES | sizes)


def _graded(n: int, first: float) -> np.ndarray:
    """Samples on [0, 1], geometrically closer ones towards both ends."""
    g = np.geomspace(first, 1.0 / n, 24)
    return np.unique(np.r_[0.0, g, np.linspace(0.0, 1.0, n), 1.0 - g, 1.0])


def _off(af: AnalyticFace, pc, uv_at, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far the face at the fitted curve is from the edge at ``t``, and the distances along
    the edge from its nearer end."""
    f = af.kernel_frame()
    true = eval_primitive(af.kind, f, *uv_at(t).T)
    got = eval_primitive(af.kind, f, *np.array([pc.Value(float(x)).Coord() for x in t]).T)
    run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(true, axis=0), axis=1))]
    return np.linalg.norm(got - true, axis=1), np.minimum(run, run[-1] - run)


@pytest.mark.parametrize("wave", [0.0, 0.02])
def test_a_trimming_curve_is_more_accurate_towards_its_ends(wave):
    """An edge that crosses a fillet of 3 mm obliquely: within 1e-4 mm in the middle, and within
    0.002 r^2 at the distance r from its ends, where the tip of a narrow face may be 1e-5 mm wide.
    With every fourth sample alone the ends are as inaccurate as the rest."""
    af = _face("cylinder", R=3.0)

    def uv_at(t):
        return np.c_[1.2 * t + 0.4 * np.sin(3.0 * t), 8.0 * t**2 + wave * np.sin(40.0 * t)]

    T = _graded(257, 1e-4)
    pc, dev = fit_pcurve(af, T, uv_at(T), TOL)
    assert dev <= TOL
    t = np.unique(np.r_[T, np.geomspace(1e-5, 0.5, 400), 1.0 - np.geomspace(1e-5, 0.5, 400)])
    off, r = _off(af, pc, uv_at, t)
    assert np.all(off <= 1.5 * np.clip(TIP_OPENS * r**2, TIP_LEAST_MM, TOL))


def test_a_simple_edge_keeps_every_fourth_sample():
    """A ruling and a circle are straight in the parameters: nothing has to be added."""
    af = _face("cylinder", R=3.0)
    T = _graded(257, 1e-4)
    for d in ((0.0, 9.0), (1.5, 0.0), (1.1, 4.0)):
        pc, dev = fit_pcurve(af, T, T[:, None] * np.array([d]), TOL)
        assert dev < 1e-12
        assert pc.NbPoles() <= len(T) // 4 + 5


def test_samples_are_added_only_where_they_are_needed():
    """A sharp bend in the middle of a long edge: the poles stay a fraction of the samples."""
    af = _face("plane")

    def uv_at(t):
        return np.c_[20.0 * t, 0.5 * np.sqrt((t - 0.5) ** 2 + 1e-4)]

    T = _graded(513, 1e-4)
    pc, dev = fit_pcurve(af, T, uv_at(T), TOL)
    assert dev <= TOL
    assert pc.NbPoles() < 0.6 * len(T)


def test_a_noisy_edge_takes_all_its_samples_and_ends():
    """Rounding noise far above what is allowed at the ends: the search ends after a few rounds
    and every sample is met."""
    af = _face("sphere", R=7.0)
    T = _graded(257, 1e-4)
    uv = np.c_[0.8 * T, 0.3 * T] + np.random.default_rng(3).normal(0.0, 1e-5, (len(T), 2))
    pc, dev = fit_pcurve(af, T, uv, 1e-7)
    assert ROUNDS < 10
    assert dev < 1e-7
    assert pc.NbPoles() <= len(T) + 4
