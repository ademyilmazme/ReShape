"""Fitted surfaces that touch or share a corner are adjusted together (report 39, priority 4)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon import fits as F
from reshape.recon.harmonize import fit_of, frame_of, harmonize
from reshape.recon.misfit import misfit

TAU = 0.05


def _swept(profile: np.ndarray, kinds: list[int], rows: int = 5, depth: float = 20.0):
    """A profile ``(n, 2)`` in the xz plane swept along y; ``kinds``: a label per segment."""
    n = len(profile)
    y = np.linspace(0.0, depth, rows)
    V = np.array([[x, b, z] for b in y for x, z in profile])
    T, L = [], []
    for j in range(rows - 1):
        for i in range(n - 1):
            a, b = j * n + i, j * n + i + 1
            T += [[a, b, b + n], [a, b + n, a + n]]
            L += [kinds[i]] * 2
    return V, np.array(T), np.array(L)


def _rounded(step_deg: float = 11.25, bend_deg: float = 90.0):
    """Plane z = 5, a fillet of radius 5 about (0, 0), and the plane it runs out into."""
    a = np.radians(90.0 - np.arange(0.0, bend_deg + 1e-9, step_deg))
    arc = 5.0 * np.column_stack([np.cos(a), np.sin(a)])
    out = np.array([np.sin(a[-1]), -np.cos(a[-1])])
    P = np.vstack([[-12.0, 5.0], [-6.0, 5.0], arc, arc[-1] + 6 * out, arc[-1] + 12 * out])
    return _swept(P, [0, 0] + [1] * (len(arc) - 1) + [2, 2])


def _fitted(V, T, L) -> dict:
    kind = {0: "plane", 1: "cylinder", 2: "plane"}
    out = {}
    for r, k in kind.items():
        t = V[T[L == r]]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        f = F.fit_type(k, V[np.unique(T[L == r])], n / np.linalg.norm(n, axis=1)[:, None],
                       t.mean(axis=1), _normals(V, T)[np.unique(T[L == r])])  # fmt: skip
        out[r] = (k, f.params)
    return out


def _normals(V, T):
    n = np.zeros_like(V)
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for k in range(3):
        np.add.at(n, T[:, k], f)
    return n / np.linalg.norm(n, axis=1)[:, None]


def _gap(fits) -> float:
    """Distance of the fillet's axis from each plane, against its radius."""
    g = fits[1][1]
    return max(abs(abs(float(fits[r][1]["n"] @ g["p0"]) - fits[r][1]["d"]) - g["R"])
               for r in (0, 2))  # fmt: skip


@pytest.mark.parametrize(("kind", "params"), [
    ("plane", {"n": np.array([0.6, 0.0, 0.8]), "d": 3.0}),
    ("sphere", {"c": np.array([1.0, 2.0, 3.0]), "R": 4.0}),
    ("cylinder", {"p0": np.array([1.0, 2.0, 3.0]), "a": np.array([0.0, 0.6, 0.8]), "R": 4.0}),
    ("cone", {"apex": np.array([1.0, 2.0, 3.0]), "a": np.array([0.0, 0.6, 0.8]), "beta": 0.4}),
    ("torus", {"c": np.array([1.0, 2.0, 3.0]), "a": np.array([0.0, 0.6, 0.8]), "R": 9.0, "r": 2.0}),
])  # fmt: skip
def test_a_fit_and_its_frame_are_the_same_surface(kind, params):
    P = np.random.default_rng(1).uniform(-10.0, 10.0, (40, 3))
    back = fit_of(kind, frame_of(kind, params), params)
    assert np.allclose(np.abs(F.residuals(kind, back, P)), np.abs(F.residuals(kind, params, P)))


def test_a_fillet_fitted_to_noisy_points_touches_both_planes():
    V, T, L = _rounded()
    V = V + 0.004 * _normals(V, T) * np.random.default_rng(2).standard_normal(len(V))[:, None]
    fits = _fitted(V, T, L)
    before = _gap(fits)
    assert before > 1e-3
    out, info = harmonize(V, T, L, fits, tau_mm=TAU)
    assert info["tangent_curves"] == 2
    assert info["surfaces"] == 3
    assert info["conflicts"] == []
    assert _gap(out) < 2e-6
    assert [k for k, _ in out.values()] == ["plane", "cylinder", "plane"]
    assert info["change_max_mm"] < 0.02
    m, n = misfit(V, T, L, fits, TAU), misfit(V, T, L, out, TAU)
    for r in out:  # what the noise leaves open, no more
        assert n.square[r] <= m.square[r] + 25.0 * m.sigma[r] ** 2


def test_surfaces_their_vertices_lie_on_are_not_moved():
    V, T, L = _rounded()
    fits = _fitted(V, T, L)
    out, info = harmonize(V, T, L, fits, tau_mm=TAU)
    assert info["tangent_curves"] == 2
    assert _gap(out) < 1e-6
    for r in fits:
        P = V[np.unique(T[L == r])]
        assert np.abs(F.residuals(*out[r], P)).max() < 1e-6


def test_an_edge_the_mesh_shows_exactly_is_no_tangency():
    # the arc ends 4 degrees before it is parallel to the second plane: 0.012 mm apart there
    V, T, L = _swept(np.vstack([
        [[-12.0, 5.0], [-6.0, 5.0]],
        5.0 * np.column_stack([np.sin(np.radians(np.linspace(0, 86, 9))),
                               np.cos(np.radians(np.linspace(0, 86, 9)))]),
        [[4.98782, -6.0]]]), [0, 0] + [1] * 8 + [2])  # fmt: skip
    fits = _fitted(V, T, L)
    out, info = harmonize(V, T, L, fits, tau_mm=TAU)
    assert [c["kind"] for c in info["conflicts"]] == ["tangency"]
    assert set(info["conflicts"][0]["regions"]) == {1, 2}
    for r in fits:
        P = V[np.unique(T[L == r])]
        assert np.abs(F.residuals(*out[r], P)).max() < 1e-6


def test_four_planes_fitted_apart_meet_in_the_corner_they_share():
    rng = np.random.default_rng(5)
    k = 8
    rim = np.radians(np.arange(4) * 90.0 + 45.0)
    V, T, L = [np.array([0.0, 0.0, 5.0])], [], []  # a pyramid's tip and four flanks
    for q in range(4):
        a, b = rim[q], rim[(q + 1) % 4]
        for s in np.linspace(0.25, 1.0, k):
            for t in np.linspace(0.0, 1.0, k):
                p = (1 - t) * np.array([np.cos(a), np.sin(a)]) + t * np.array(
                    [np.cos(b), np.sin(b)]
                )
                V.append(np.array([*(10 * s * p), 5.0 - 5.0 * s]))
        first = 1 + q * k * k
        T += [[0, first + t, first + t + 1] for t in range(k - 1)]
        L += [q] * (k - 1)
        for i in range(k - 1):
            for t in range(k - 1):
                c = first + i * k + t
                T += [[c, c + k, c + k + 1], [c, c + k + 1, c + 1]]
                L += [q] * 2
    V, T, L = np.array(V), np.array(T), np.array(L)
    V[1:] += 0.003 * rng.standard_normal((len(V) - 1, 3))
    fits = {}
    for q in range(4):
        P = V[np.unique(T[L == q])]
        n = np.linalg.svd(P - P.mean(axis=0))[2][2]
        fits[q] = ("plane", {"n": n, "d": float(n @ P.mean(axis=0))})

    def corner(f) -> float:
        A = np.array([g["n"] for _, g in f.values()])
        d = np.array([g["d"] for _, g in f.values()])
        return float(np.abs(A @ np.linalg.lstsq(A, d, rcond=None)[0] - d).max())

    assert corner(fits) > 1e-5
    out, info = harmonize(V, T, L, fits, tau_mm=TAU)
    assert info["corners"] == 1
    assert corner(out) < 2e-6
