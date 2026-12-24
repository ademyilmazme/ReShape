"""A wall between two equal roundings is no curved face, however close to its vertices one is."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon import fits as F
from reshape.recon.bands import ends_given
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.sortout import _Mesh

TAU, CAP = 0.05, 0.3
STEPS = 6  # strips of a rounding
ROUND = 0.5 * np.pi * np.arange(STEPS + 1) / STEPS


def _strips(rows: np.ndarray, noise: float):
    """Two triangles between each pair of neighbouring points of the ``rows`` of a profile, and the
    number of the strip of each."""
    n, m = rows.shape[:2]
    V = rows.reshape(-1, 3) + noise * np.random.default_rng(5).standard_normal((n * m, 3))
    T, strip = [], []
    for j in range(n - 1):
        for i in range(m - 1):
            a, b = j * m + i, j * m + i + 1
            T += [[a, b, b + m], [a, b + m, a + m]]
            strip += [i, i]
    return V, np.array(T), np.array(strip)


def _extruded(profile: np.ndarray, noise: float):
    return _strips(np.array([[[x, y, z] for x, y in profile] for z in (0.0, 20.0)]), noise)


def _turned(profile: np.ndarray, noise: float, n: int = 24):
    t = 2.0 * np.pi * np.arange(n + 1) / n
    V, T, strip = _strips(np.array([[[r * np.cos(a), r * np.sin(a), z] for r, z in profile]
                                    for a in t]), noise)  # fmt: skip
    m = len(profile)
    return V[:-m], T % (n * m), strip  # the last row is the first one


def _fits(mesh, labels, kinds):
    out = {}
    for r, kind in kinds.items():
        _, P, FN, TC, VN = mesh.ctx.region_data(np.flatnonzero(labels == r))
        f = F.fit_type(kind, P, FN, TC, VN)
        assert f is not None
        assert f.max_resid < 0.5 * TAU  # as good as any by its vertices
        out[r] = (kind, f.params)
    return out


def _run(V, T, labels, kinds):
    table = build_edge_table(V, T)
    mesh = _Mesh(table, np.zeros(len(table.edges), bool), CAP)
    fits = _fits(mesh, labels, kinds)
    return (*ends_given(mesh, labels, fits, TAU), fits)


def _ends(width: float, r: float) -> np.ndarray:
    """A wall of ``width`` between two roundings of radius ``r``."""
    left = np.c_[-0.5 * width - r * np.cos(ROUND), r * (np.sin(ROUND) - 1.0)]
    return np.r_[left, np.c_[-left[::-1, 0], left[::-1, 1]]]


WALL = STEPS  # its strip: those before it are one rounding, those after it the other


def _mixed(strip: np.ndarray) -> np.ndarray:
    """Regions 0 and 2: the roundings without their last strip; 1: the wall and these strips."""
    return np.where(strip < WALL - 1, 0, np.where(strip > WALL + 1, 2, 1))


@pytest.mark.parametrize("noise", [0.0, 0.004])
def test_a_flat_wall_between_two_roundings_is_a_plane_again(noise):
    V, T, strip = _extruded(_ends(14.0, 5.5), noise)
    kinds = {0: "cylinder", 1: "cylinder", 2: "cylinder"}
    labels, fits, changed, before = _run(V, T, _mixed(strip), kinds)
    assert changed == [1]
    assert before[1][1]["R"] > 20.0  # flat, but 0.2 mm over the wall
    middle = np.array([[0.0, 0.0, 10.0]])
    assert abs(F.residuals(*before[1], middle)[0]) > 0.2
    assert fits[1][0] == "plane"
    assert abs(F.residuals(*fits[1], middle)[0]) < 0.01
    assert (labels == np.where(strip < WALL, 0, np.where(strip > WALL, 2, 1))).all()


@pytest.mark.parametrize("noise", [0.0, 0.002])
def test_a_land_between_two_fillets_is_a_cylinder_again(noise):
    profile = _ends(8.0, 2.0)  # along the axis, and the distance from a shaft of radius 10
    V, T, strip = _turned(np.c_[10.0 - profile[:, 1], profile[:, 0]], noise)
    kinds = {0: "torus", 1: "torus", 2: "torus"}
    labels, fits, changed, before = _run(V, T, _mixed(strip), kinds)
    assert changed == [1]
    assert abs(F.residuals(*before[1], np.array([[10.0, 0.0, 0.0]]))[0]) > 0.1
    assert fits[1][0] == "cylinder"
    assert fits[1][1]["R"] == pytest.approx(10.0, abs=0.01)
    assert (labels == np.where(strip < WALL, 0, np.where(strip > WALL, 2, 1))).all()


@pytest.mark.parametrize("noise", [0.0, 0.004])
def test_true_roundings_keep_their_strips(noise):
    """A rounding of three strips between two planes, and of more: without its outer strips it is
    no simpler, or they are not on the planes."""
    for steps in (3, 12):
        a = 0.5 * np.pi * np.arange(steps + 1) / steps
        arc = 5.5 * np.c_[np.sin(a), np.cos(a) - 1.0]
        V, T, strip = _extruded(np.r_[[[-9.0, 0.0]], arc, [[5.5, -15.0]]], noise)
        labels = np.where(strip == 0, 0, np.where(strip > steps, 2, 1))
        new, fits, changed, before = _run(V, T, labels, {0: "plane", 1: "cylinder", 2: "plane"})
        assert not changed
        assert (new == labels).all()
        assert fits[1] is before[1]
