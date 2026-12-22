"""The misfits of all regions tell the noise of a mesh and the regions that are no faces."""

from __future__ import annotations

import numpy as np

from reshape.recon.misfit import SOUND_MM, misfit

TAU = 0.05


def _tiles(n: int, noise: float, bent: int = 0, seed: int = 0):
    """``n`` planar tiles of 6 x 6 vertices, the first ``bent`` of them curved by 0.02 mm."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6))
    V, T, L = [], [], []
    for k in range(n):
        z = noise * rng.standard_normal(x.shape) + (0.08 * (x - 0.5) ** 2 if k < bent else 0.0)
        V.append(np.column_stack([x.ravel() + 2 * k, y.ravel(), z.ravel()]))
        for i in range(5):
            for j in range(5):
                a = 36 * k + 6 * i + j
                T += [[a, a + 1, a + 7], [a, a + 7, a + 6]]
                L += [k, k]
    fits = {k: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": float(V[k][:, 2].mean())})
            for k in range(n)}  # fmt: skip
    return np.vstack(V), np.array(T), np.array(L), fits


def test_the_noise_is_the_spread_of_the_vertices():
    m = misfit(*_tiles(12, 0.004), TAU)
    assert 0.003 < m.noise < 0.0045
    assert all(m.sound(r) for r in range(12))


def test_on_an_exact_mesh_a_region_that_misses_its_vertices_stands_out():
    m = misfit(*_tiles(12, 0.0, bent=3), TAU)
    assert m.noise < 1e-5
    assert m.accuracy == SOUND_MM
    assert [r for r in range(12) if not m.sound(r)] == [0, 1, 2]
    assert m.worst[0] < TAU  # within the fit tolerance all the same


def test_many_stand_ins_do_not_pass_for_noise():
    m = misfit(*_tiles(12, 0.0, bent=8), TAU)
    assert m.noise < 1e-5
    assert sum(m.sound(r) for r in range(12)) == 4


def test_on_a_noisy_mesh_the_same_misfit_says_nothing():
    m = misfit(*_tiles(12, 0.004, bent=3), TAU)
    assert all(m.sound(r) for r in range(12))


def test_regions_without_an_analytic_surface_are_left_out():
    V, T, L, fits = _tiles(3, 0.0)
    fits[1] = ("bspline", {})
    m = misfit(V, T, L, fits, TAU)
    assert set(m.sigma) == {0, 2}
    assert not m.sound(1)
    assert misfit(V, T, L, {}, TAU).noise < 1e-5
