"""Segmentation budgets count fitting work, not seconds (1.4): CPU load changes runtime only."""

from __future__ import annotations

import time

import numpy as np
from rsbench import occ_utils as ou
from rsbench.synth.generate import generate_part

from reshape.recon import workclock
from reshape.recon.regions import find_regions


def _mesh():
    m = ou.tessellate(generate_part("block_fillets", 0).shape, 0.05, 0.5)
    return np.asarray(m.vertices, float), m.triangles


def test_a_slow_machine_gives_the_same_regions(monkeypatch):
    V, T = _mesh()
    first = find_regions(V, T, fit_tol_mm=0.025)
    # a wall clock that runs a thousand times faster (a loaded machine) changes nothing
    real = time.perf_counter
    monkeypatch.setattr(time, "perf_counter", lambda: 1000.0 * real())
    second = find_regions(V, T, fit_tol_mm=0.025)
    assert np.array_equal(first.labels, second.labels)
    assert first.types == second.types


def test_fits_spend_work():
    V, T = _mesh()
    before = workclock.now()
    find_regions(V, T, fit_tol_mm=0.025)
    assert workclock.now() > before
