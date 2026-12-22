"""An attempt to build a network reports every region it fails on, and keeps its points."""

from __future__ import annotations

import numpy as np
import trimesh

from reshape.kernel import tangency
from reshape.kernel.build import analytic_solid
from reshape.recon.reconstruct import neighbour_regions


def _cube():
    """A subdivided cube of side 10, a region per side, its planes."""
    m = trimesh.creation.box((10.0, 10.0, 10.0)).subdivide().subdivide()
    n = np.asarray(m.face_normals).round(6)
    dirs, labels = np.unique(n, axis=0, return_inverse=True)
    fits = {r: ("plane", {"n": d, "d": 5.0}) for r, d in enumerate(dirs)}
    return np.asarray(m.vertices), np.asarray(m.faces), labels.reshape(-1), fits


def test_every_region_that_cannot_be_built_is_reported():
    V, T, labels, fits = _cube()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is not None
    assert "failed_regions" not in info
    # two opposite sides on spheres that hold none of their points
    for r in (0, 5):
        n = fits[r][1]["n"]
        fits[r] = ("sphere", {"c": 5.0 * n, "R": 1.0})
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is None
    assert {0, 5} <= set(info["failed_regions"])
    assert info["failed_region"] == min(info["failed_regions"])


def test_the_next_attempt_moves_no_point_again(monkeypatch):
    V, T, labels, fits = _cube()
    calls = []
    real = tangency.on_surfaces
    monkeypatch.setattr(tangency, "on_surfaces",
                        lambda surfs, p: calls.append(len(surfs)) or real(surfs, p))  # fmt: skip
    moved = tangency.Moved()
    a, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    first = len(calls)
    b, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert a is not None
    assert b is not None
    assert len(calls) == first > 0
    # another surface of one side: only the points on it are computed again
    fits[0] = ("plane", dict(fits[0][1]))
    analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert first < len(calls) < 2 * first


def test_neighbour_regions():
    _V, T, labels, fits = _cube()
    beside = neighbour_regions(T, labels)
    opposite = {r: q for r in fits for q in fits
                if np.allclose(fits[r][1]["n"], -fits[q][1]["n"])}  # fmt: skip
    assert all(beside[r] == set(fits) - {r, opposite[r]} for r in fits)
