"""What the rounding of a spline's knots in a file moves it at most (``facegeom._knot_term``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.kernel import splines
from reshape.kernel.facegeom import _knot_term


def _surface(poles, ku, mu, kv, mv, p, q, closed):
    net = TColgp_Array2OfPnt(1, poles.shape[0], 1, poles.shape[1])
    for i, row in enumerate(poles, 1):
        for j, x in enumerate(row, 1):
            net.SetValue(i, j, gp_Pnt(*map(float, x)))

    def filled(kind, values):
        out = kind(1, len(values))
        for i, x in enumerate(values, 1):
            out.SetValue(i, x)
        return out

    return Geom_BSplineSurface(
        net, filled(TColStd_Array1OfReal, ku), filled(TColStd_Array1OfReal, kv),
        filled(TColStd_Array1OfInteger, mu), filled(TColStd_Array1OfInteger, mv), p, q,
        closed, False,
    )  # fmt: skip


def _pair(rng, p, closed, beside, by):
    """A surface with uneven knots, two of which lie ``beside`` each other, and the one whose
    inner knots are up to ``by`` off."""
    k = np.concatenate([[0.0], np.cumsum(rng.uniform(0.05, 0.3, 9))])
    k = np.sort(np.append(k, k[4] + beside))
    often = np.ones(len(k), int)
    often[[0, -1]] = 1 if closed else p + 1
    often[6] = min(2, p)
    moved = k + rng.uniform(-by, by, len(k))
    moved[[0, -1]] = k[[0, -1]]
    n = int(often[:-1].sum()) if closed else int(often.sum()) - p - 1
    poles = rng.uniform(-50.0, 50.0, (n, 3, 3))
    return [_surface(poles, list(map(float, u)), often.tolist(), [0.0, 1.0], [3, 3], p, 2, closed)
            for u in (k, moved)]  # fmt: skip


def _apart(a, b, n=1500):
    u0, u1, v0, v1 = a.Bounds()
    return max(a.Value(float(u), float(v)).Distance(b.Value(float(u), float(v)))
               for u in np.linspace(u0, u1, n) for v in (v0, 0.3, v1))  # fmt: skip


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_the_bound_holds(p, closed):
    rng = np.random.default_rng(p)
    for beside in (0.02, 1e-3):
        for _ in range(4):
            a, b = _pair(rng, p, closed, beside, 1e-4 * beside)
            bound, off = _knot_term(a, b, splines.poles(a)), _apart(a, b)
            assert 0.0 < off <= bound


def test_a_knot_right_beside_another_one_does_not_blow_it_up():
    """The wall of a wing begins 8e-8 of its period from a knot, and its file begins there."""
    a, b = _pair(np.random.default_rng(1), 3, True, 8e-8, 1e-16)
    assert _knot_term(a, b, splines.poles(a)) < 1e-11
