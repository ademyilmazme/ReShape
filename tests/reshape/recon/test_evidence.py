# ruff: noqa: PT018
"""Data-side boundary evidence (report 36, priority 1): known transitions on extruded profiles
at several resolutions, including an anisotropic one."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon.evidence import chain_evidence
from reshape.recon.meshgraph import build_edge_table

R = 5.0
PROFILES = {
    "fillet": lambda x: np.where(x < 0, 0.0, R - np.sqrt(np.maximum(R * R - x * x, 0.0))),
    "crease": lambda x: np.where(x < 0, 0.0, np.tan(np.radians(20.0)) * x),
    "cubic": lambda x: 0.05 * x**2 + 0.004 * x**3,
    "sine": lambda x: 3.0 * np.sin(x / 4.0),
}


def _grid(f, hx, hy, x0=-3.0, x1=3.0, length=10.0):
    """An extrusion of ``z = f(x)`` along y, cut into two regions at ``x = 0``."""
    xs = np.unique(np.concatenate([np.arange(0.0, x0 - 1e-9, -hx)[::-1],
                                   np.arange(0.0, x1 + 1e-9, hx)]))  # fmt: skip
    ys = np.arange(0.0, length + 1e-9, hy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), f(X.ravel())])
    ny = len(ys)
    T = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            T += [(a, b, c), (a, c, d)]
    T = np.array(T)
    return V, T, (V[T].mean(axis=1)[:, 0] > 0).astype(np.int64)


def _verdict(name, hx, hy):
    V, T, lab = _grid(PROFILES[name], hx, hy)
    t = build_edge_table(V, T)
    (e,) = chain_evidence(V, T, lab, t.tri, t.edges)
    return e


@pytest.mark.parametrize("spacing", [(0.25, 0.25), (0.5, 0.5), (0.3, 3.0)])
def test_a_tangent_fillet_and_a_crease_are_supported_at_every_resolution(spacing):
    fillet = _verdict("fillet", *spacing)
    assert fillet.verdict == "supported_g1"
    assert fillet.curvature_jump == pytest.approx(1.0 / R, rel=0.1)  # the curvature jump 1/R
    crease = _verdict("crease", *spacing)
    assert crease.verdict == "supported_g0" and crease.slope_jump_deg == pytest.approx(20, abs=1)


@pytest.mark.parametrize("spacing", [(0.25, 0.25), (0.5, 0.5), (0.3, 3.0)])
@pytest.mark.parametrize("name", ["cubic", "sine"])
def test_a_smooth_surface_cut_anywhere_is_not_supported(name, spacing):
    """Curvature varies (a blade), but continuously: no boundary, whatever tiles cut it."""
    assert _verdict(name, *spacing).verdict == "not_supported"


def test_structure_the_smooth_model_cannot_explain_is_unresolved_not_smooth():
    """A crease two spacings off the region boundary: neither model explains the strip within
    the resolution, which is no evidence for continuation."""
    V, T, _ = _grid(PROFILES["crease"], 0.25, 0.25)
    lab = (V[T].mean(axis=1)[:, 0] > -1.0).astype(np.int64)  # the regions cut 1 mm off
    t = build_edge_table(V, T)
    (e,) = chain_evidence(V, T, lab, t.tri, t.edges, resolution_mm=0.005)
    assert e.verdict != "not_supported"
