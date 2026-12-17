"""Sampled maxima climbed to local maxima: independent of where the samples fall (1.4)."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

from reshape.kernel import ShapeHandle
from reshape.kernel.sampling import area_samples, local_maxima


def test_two_sample_sets_climb_to_the_same_peak():
    h = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape(), "box")
    peak = np.array([17.3, 11.9, 20.0])  # on the top face, between any grid's samples

    def f(Q):
        return 1.0 - np.linalg.norm(np.asarray(Q) - peak, axis=1)

    got = []
    for spacing in (3.0, 3.7):  # two samplings, neither hitting the peak
        P, _n, F = area_samples(h, spacing)
        d = f(P)
        assert d.max() < 1.0 - 1e-3
        top = np.argsort(d)[-4:]
        got.append(local_maxima(h, P[top], F[top], f, spacing).max())
    assert abs(got[0] - got[1]) < 1e-3
    assert got[0] > 1.0 - 1e-3
