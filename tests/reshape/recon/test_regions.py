"""The regions' surfaces as they are accepted (``recon/regions``; report 42)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon import regions as R
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.segment import FREEFORM

TOL = 0.05


def folded(n: int = 4, sag: float = 0.0):
    """Two sheets of ``n`` by ``n`` squares that meet at a right angle, ``sag`` mm deep in the
    middle, and the region of each triangle."""
    x, y = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij")
    dent = sag * np.sin(np.pi * x / n) * np.sin(np.pi * y / n)
    flat = np.stack([x, y, dent], axis=2).reshape(-1, 3)
    up = np.stack([x, dent, y], axis=2).reshape(-1, 3)
    V = np.r_[flat, up[(y > 0).ravel()]]
    at = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    stands = np.c_[at[:, 0], len(flat) + np.arange((n + 1) * n).reshape(n + 1, n)]
    T = []
    for q, turned in ((at, False), (stands, True)):
        a, b, c, d = q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]
        t = np.r_[np.c_[a.ravel(), b.ravel(), c.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]]
        T.append(t[:, ::-1] if turned else t)
    return V, np.concatenate(T), np.repeat([0, 1], 2 * n * n)


def accepted(V, T, labels):
    table = build_edge_table(V, T)
    return R._accepted({0: None, 1: None}, {0: FREEFORM, 1: FREEFORM}, table, labels, TOL, 0.01)


def test_what_a_split_left_over_gets_a_surface_of_its_own_in_a_large_mesh(monkeypatch):
    V, T, labels = folded()
    fits, free, _errors = accepted(V, T, labels)
    assert not fits  # (the second network of an ordinary mesh looks for one)
    assert free == [0, 1]

    monkeypatch.setattr(R, "MOST_FACETS", len(T) - 1)
    fits, free, errors = accepted(V, T, labels)
    assert not free
    assert [fits[r][0] for r in (0, 1)] == ["plane", "plane"]
    assert max(e[0] for e in errors.values()) < 1e-9


def test_a_piece_that_no_surface_holds_stays_without_one(monkeypatch):
    monkeypatch.setattr(R, "MOST_FACETS", 0)
    V, T, labels = folded(8, sag=1.0)
    V = V + np.random.default_rng(1).normal(0.0, 0.2, V.shape)
    fits, free, _errors = accepted(V, T, labels)
    assert not fits
    assert free == [0, 1]


@pytest.mark.parametrize("budget", [0.0, 0.5])
def test_the_search_ends_with_its_work_budget(monkeypatch, budget):
    monkeypatch.setattr(R, "MOST_FACETS", 0)
    monkeypatch.setattr(R, "WORK_BUDGET", budget)
    V, T, labels = folded()
    fits, free, _errors = accepted(V, T, labels)
    assert len(free) == (2 if budget == 0.0 else 1)
    assert len(fits) == 2 - len(free)
