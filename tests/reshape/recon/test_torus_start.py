"""Where the fit of a torus to a few facets starts (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon.fits import _torus_from, _torus_of_normals, fit_torus
from reshape.recon.meshctx import MeshCtx, middles
from reshape.recon.meshgraph import build_edge_table

R, r = 10.0, 3.0


def test_the_middle_of_a_triangle():
    acute = np.array([[0.0, 0.0, 1.0], [4.0, 0.0, 1.0], [1.0, 3.0, 1.0]])
    right = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]])
    obtuse = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    at = middles(np.array([acute, right, obtuse]))
    assert np.ptp(np.linalg.norm(acute - at[0], axis=1)) < 1e-12
    assert np.allclose(at[1], [0.0, 1.5, 2.0], rtol=0, atol=1e-12)
    assert np.allclose(at[2], [3.0, 0.0, 0.0], rtol=0, atol=1e-12)
    pressed = np.array([[acute[0], acute[0], acute[1]], [acute[0]] * 3])  # without area
    assert np.isfinite(middles(pressed)).all()


def test_a_facet_on_a_sphere_has_the_normal_of_its_middle():
    rng = np.random.default_rng(0)
    c = np.array([1.0, -2.0, 0.5])
    a = rng.normal(size=(200, 1, 3))
    t = a / np.linalg.norm(a, axis=2, keepdims=True) + 0.1 * rng.normal(size=(200, 3, 3))
    t = c + 5.0 * t / np.linalg.norm(t, axis=2, keepdims=True)
    longest = np.sort(((t - t[:, [1, 2, 0]]) ** 2).sum(axis=2), axis=1)
    t = t[longest[:, 2] < longest[:, 0] + longest[:, 1]]  # not the obtuse ones
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]

    def turned(x: np.ndarray) -> np.ndarray:
        out = (x - c) / np.linalg.norm(x - c, axis=1)[:, None]
        return np.degrees(np.arccos(np.clip(np.abs((n * out).sum(axis=1)), 0.0, 1.0)))

    assert len(t) > 30
    assert turned(middles(t)).max() < 1e-5
    assert np.median(turned(t.mean(axis=1))) > 0.1


def _patches(n: int, seed: int, scale: float = 1.0):
    """``n`` patches of 2 x 3 cells (12 facets), as tessellations cut them, on a torus that lies
    askew: (vertices, triangles) and the torus' centre and axis."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    for _ in range(n):
        du, dv = np.radians(rng.uniform(5.0, 20.0, 2))
        u = rng.uniform(0.0, 2.0 * np.pi) + du * np.arange(4)
        v = rng.uniform(0.0, 2.0 * np.pi) + dv * np.arange(3)
        U, W = np.meshgrid(u, v, indexing="ij")
        rho = R + r * np.cos(W)
        P = np.stack([rho * np.cos(U), rho * np.sin(U), r * np.sin(W)], axis=2).reshape(-1, 3)
        T = []
        for i in range(3):
            for j in range(2):
                a, b, c, d = 3 * i + j, 3 * i + j + 1, 3 * i + j + 4, 3 * i + j + 3
                T += [[a, d, c], [a, c, b]] if rng.random() < 0.5 else [[a, d, b], [b, d, c]]
        yield scale * (P @ Q.T) + 7.0, np.array(T), Q[:, 2]


@pytest.mark.parametrize("scale", [1.0, 0.01])
def test_twelve_facets_lead_to_their_torus(scale):
    """From the vertices' normals, one-sided at the border of so small a patch, few did."""
    found, old = 0, 0
    n = 60
    for V, T, axis in _patches(n, 3, scale):
        ctx = MeshCtx(build_edge_table(V, T))
        _, P, FN, TC, VN = ctx.region_data(np.arange(len(T)))
        f = fit_torus(P, FN, TC, VN)
        if f is not None and f.max_resid <= 1e-6 * scale:
            assert abs(f.params["R"] / scale - R) < 1e-2
            assert abs(f.params["r"] / scale - r) < 1e-2
            assert abs(f.params["a"] @ axis) > 1.0 - 1e-6
            found += 1
        start = _torus_of_normals(P, P, VN)
        g = None if start is None else _torus_from(P, *start)
        old += g is not None and g.max_resid <= 1e-6 * scale
    assert found >= 0.9 * n
    assert old <= 0.5 * found
