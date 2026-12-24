"""A round groove between two creases, on a mesh with a few strips across it. The outer strips touch
the creases: the half of their quads there has no smooth edge that tells its chord error. And the
strips of V-grooves and chamfers, which lie on a sphere as exactly as on a cone."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from reshape.mesh.stl import mesh_sagitta
from reshape.recon import fits as F
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.reconstruct import chord_cap
from reshape.recon.regions import _Ctx, _shown, find_regions


def _grooved_disc(strips: int, around: int, r: float):
    """A disc (radius and height 20) with a groove of radius ``r`` round the middle of its rim."""
    a = np.linspace(-0.5 * np.pi, -1.5 * np.pi, strips + 1)
    groove = np.c_[20.0 + r * np.cos(a), 10.0 + r * np.sin(a)]
    return _turned(np.vstack([[[20.0, 0.0]], groove, [[20.0, 20.0]]]), around)


def _turned(rim: np.ndarray, around: int):
    """The solid of revolution of the outline ``rim`` (radius, height), between two flat ends."""
    a = 2.0 * np.pi * np.arange(around) / around
    V = [np.c_[x * np.cos(a), x * np.sin(a), np.full(around, z)] for x, z in rim]
    V = np.vstack([*V, [[0.0, 0.0, rim[0][1]], [0.0, 0.0, rim[-1][1]]]])
    i, last = np.arange(around), (len(rim) - 1) * around
    j = np.roll(i, -1)
    T = [np.c_[np.full(around, len(V) - 2), j, i],
         np.c_[np.full(around, len(V) - 1), last + i, last + j]]  # fmt: skip
    for k in range(0, last, around):
        T += [np.c_[k + i, k + j, k + around + j], np.c_[k + i, k + around + j, k + around + i]]
    return V, np.vstack(T)


@pytest.mark.parametrize(("strips", "around", "r"), [(6, 48, 4.0), (4, 32, 4.0), (3, 48, 1.0)])
def test_a_groove_in_the_rim_of_a_disc_is_a_torus(strips, around, r):
    """It became a B-spline that went through the rim beside its edges."""
    V, T = _grooved_disc(strips, around, r)
    found = find_regions(V, T, fit_tol_mm=0.05, facet_cap_mm=chord_cap(mesh_sagitta(V, T)))
    kinds = Counter(kind for kind, _ in found.fits.values())
    assert kinds == {"torus": 1, "cylinder": 2, "plane": 2}
    torus = next(g for kind, g in found.fits.values() if kind == "torus")
    assert (torus["R"], torus["r"]) == pytest.approx((20.0, r), abs=1e-6)


def test_the_sides_of_a_v_groove_are_cones():
    """They were spheres through their two circles."""
    rim = np.array([[20.0, 0.0], [20.0, 9.0], [19.0, 10.0], [20.0, 11.0], [20.0, 20.0]])
    V, T = _turned(rim, 64)
    found = find_regions(V, T, fit_tol_mm=0.05, facet_cap_mm=chord_cap(mesh_sagitta(V, T)))
    kinds = Counter(kind for kind, _ in found.fits.values())
    assert kinds == {"cone": 2, "cylinder": 2, "plane": 2}


def _region(V: np.ndarray, T: np.ndarray, cap_mm: float):
    """``T`` as one region: its context, triangles and the sphere through its vertices."""
    ctx, tris = _Ctx(build_edge_table(V, T), cap_mm), np.arange(len(T))
    return ctx, tris, F.fit_type("sphere", *ctx.region_data(tris)[1:])


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(("rim", "kind"), [([[78.0, 0.0], [80.0, 2.0]], "cone"),
                                           ([[80.0, 2.0], [80.0, 8.0]], "cylinder")])  # fmt: skip
def test_a_noisy_strip_between_two_circles_is_what_its_lines_say(rim, kind, seed):
    """The chamfers of a disk were spheres of radius 119, and its rim of six millimetres one."""
    V, T = _turned(np.array(rim), 64)
    V = V + np.random.default_rng(seed).normal(0.0, 0.004, V.shape).clip(-0.01, 0.01)
    T = T[2 * 64 :]  # without the ends
    ctx, tris, sphere = _region(V, T, 0.15)
    assert sphere.max_resid < 0.02
    assert ctx.facet_ok("sphere", sphere.params, tris, 0.05).all()
    f = _shown(ctx, sphere, tris, 0.05)
    assert f.kind == kind
    if kind == "cone":
        assert abs(np.degrees(np.arctan(np.tan(f.params["beta"])))) == pytest.approx(45.0, abs=0.5)


@pytest.mark.parametrize("n", [2, 6])
def test_the_corner_of_three_fillets_stays_a_sphere(n):
    """An octant without a vertex inside is no strip: a cone through its few vertices says nothing,
    and none goes through many. (``n`` segments on each of its three arcs, a fan of triangles.)"""
    t = np.linspace(0.0, 0.5 * np.pi, n + 1)[:-1]
    x, y, o = np.cos(t), np.sin(t), np.zeros(n)
    V = 3.0 * np.vstack([np.c_[x, y, o], np.c_[o, x, y], np.c_[y, o, x]])
    T = np.array([[0, k, k + 1] for k in range(1, len(V) - 1)])
    ctx, tris, sphere = _region(V, T, 0.5)
    assert _shown(ctx, sphere, tris, 0.05) is sphere
