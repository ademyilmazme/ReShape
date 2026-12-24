"""Where a closed chain of points starts (the edges round the side of a tube: ``kernel.rims``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

from reshape.kernel.build import make_surface
from reshape.kernel.rims import from_point, from_sharpest, rim_starts
from reshape.kernel.tangency import on_surfaces
from reshape.recon.bsurface import PERIODIC, FreeformSurface


def _ring(n: int = 24, a: float = 5.0, b: float = 3.0) -> np.ndarray:
    t = 2.0 * np.pi * np.arange(n) / n
    return np.c_[a * np.cos(t), b * np.sin(t), 0.0 * t]


def test_a_start_near_a_point_of_the_chain_takes_its_place():
    q = _ring()
    x = q[7] + 0.05 * (q[8] - q[7])
    got = from_point(q, x)
    assert len(got) == len(q)
    assert np.array_equal(got[0], x)
    assert np.array_equal(got[1:], np.roll(q, -7, axis=0)[1:])


def test_a_start_between_two_points_goes_between_them():
    q = _ring()
    for i in (3, len(q) - 1):  # (the last segment closes the chain)
        x = 0.5 * (q[i] + q[(i + 1) % len(q)])
        got = from_point(q, x)
        assert len(got) == len(q) + 1
        assert np.array_equal(got[0], x)
        assert np.array_equal(got[1:], np.roll(q, -(i + 1), axis=0))


def test_a_chain_starts_at_its_sharpest_turn():
    house = np.array([[0.0, 0, 0], [5, 0, 0], [10, 0, 0], [10, 10, 0], [4, 11, 0], [-2, 10, 0]])
    for k in range(6):
        assert np.array_equal(from_sharpest(np.roll(house, k, axis=0))[0], [-2, 10, 0])


HIGH, N_RIM = 12.0, 48


def _side() -> FreeformSurface:
    """An elliptic cylinder closed in u, sharpest at u = 0 and 0.5, from z = -1 to 13."""
    x = np.arange(97) / 96
    t = 2.0 * np.pi * x
    t[-1] = 0.0
    ring = make_interp_spline(x, np.c_[8.0 * np.cos(t), 4.0 * np.sin(t)], k=3, bc_type="periodic")
    z = np.linspace(-1.0, HIGH + 1.0, 4)
    poles = np.stack([np.c_[ring.c, np.full(len(ring.c), h)] for h in z], axis=1)
    kv = np.r_[np.zeros(4), np.ones(4)]
    uv = np.array([[u, v] for u in np.arange(96) / 96 for v in (0.0, 0.3, 0.6, 1.0)])
    bare = FreeformSurface(poles, ring.t, kv, np.zeros((1, 3)), np.zeros((1, 2)), "tube",
                           closure=PERIODIC)  # fmt: skip
    return FreeformSurface(poles, ring.t, kv, bare.evaluate(*uv.T), uv, "tube", closure=PERIODIC)


@pytest.mark.parametrize("wide", [0.0, 0.06])
def test_the_seam_goes_past_the_holes_of_a_side(wide):
    """Without holes both rims start at a sharp end of the ellipse; with one at each end they
    start beside them (ABC 2562: a seam through a letter cut its edge in three)."""
    fs = _side()
    u = np.arange(N_RIM) / N_RIM
    rims = [fs.evaluate(u, np.full(N_RIM, (z + 1.0) / 14.0)) for z in (0.0, HIGH)]
    a = 2.0 * np.pi * np.arange(16) / 16
    holes = [fs.evaluate(np.mod(at + wide * np.cos(a), 1.0), 0.5 + 0.15 * np.sin(a))
             for at in (0.0, 0.5)]  # fmt: skip
    V = np.concatenate(rims + holes)
    first = np.cumsum([0, N_RIM, N_RIM, 16])
    loops = []
    for k, n in enumerate((N_RIM, N_RIM, 16, 16)[: 4 if wide else 2]):
        loops.append([([*range(first[k], first[k] + n), int(first[k])], k + 1)])
    up = np.array([0.0, 0.0, 1.0])
    fits = {0: ("bspline", {"surface": fs}), 1: ("plane", {"n": -up, "d": 0.0}),
            2: ("plane", {"n": up, "d": HIGH})}  # fmt: skip
    surf = {r: make_surface(k, g, V) for r, (k, g) in fits.items()}
    starts = rim_starts(V, {0: loops, 1: [], 2: []}, fits, surf, {},
                        lambda s, rs, p: on_surfaces([s[r] for r in rs], p))  # fmt: skip
    assert len(starts) == 2
    at = fs.closest(np.array(list(starts.values())))[0][:, 0]
    assert abs((at[0] - at[1] + 0.5) % 1.0 - 0.5) < 1e-6
    beside = np.abs((2.0 * at + 0.5) % 1.0 - 0.5) / 2.0  # from the nearer sharp end
    if wide:
        assert beside.min() > wide
        assert beside.max() < wide + 1.5 / N_RIM
    else:
        assert beside.max() < 1e-3
