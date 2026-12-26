"""A wall's surface that goes back and forth between the vertices of the mesh is ironed there
(report 42)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from reshape.recon import sections
from reshape.recon.bsurface import C0, PERIODIC, FreeformSurface
from reshape.recon.freeform import FreeformResult
from reshape.recon.pleats import ironed, pleats

FINE = 2e-4  # knots this far apart (0.01 mm of the wall) in a place


def _wall(at: float = 0.3, *, b: float = 4.0, closure: str = PERIODIC) -> FreeformSurface:
    """A wall 10 mm high over an ellipse (half axes 10 and ``b``), 40 knots round it and ten more
    close together about the parameter ``at``."""
    u = np.r_[np.linspace(0.0, 1.0, 40, endpoint=False), at + FINE * np.arange(-5, 6)]
    u = np.unique(np.round(np.mod(u, 1.0) if closure == PERIODIC else np.r_[u, 0.0], 9))
    if closure == PERIODIC:
        knots = np.r_[u[-3:] - 1.0, u, u[:4] + 1.0]
    else:
        knots = np.r_[np.zeros(4), u[1:], np.ones(4)]
    v = np.r_[np.zeros(4), np.linspace(0.0, 1.0, 9)[1:-1], np.ones(4)]
    gu, gv = ((k[1:-3] + k[2:-2] + k[3:-1]) / 3.0 for k in (knots, v))
    a = 2.0 * np.pi * gu
    P = np.stack([np.broadcast_to(x[:, None], (len(gu), len(gv))) for x in
                  (10.0 * np.cos(a), b * np.sin(a))] + [np.tile(10.0 * gv, (len(gu), 1))],
                 axis=-1)  # fmt: skip
    if closure == C0:
        P[-1] = P[0]
    s = np.linspace(0.0, 1.0, 81)
    uv = np.stack(np.meshgrid(s, s[::8], indexing="ij"), -1).reshape(-1, 2)
    surf = FreeformSurface(P, knots, v, np.zeros((len(uv), 3)), uv, "sections", closure=closure)
    return replace(surf, seed_xyz=surf.evaluate(*uv.T), cache={})


def _pleated(surf: FreeformSurface, at: float = 0.3, by: float = 0.02,
             out: float = 0.0) -> FreeformSurface:  # fmt: skip
    """Two poles beside ``at``, a tenth of the distance apart, are moved ``by`` each past the
    other, and ``out`` of the wall, at two of the heights."""
    P, n = surf.poles.copy(), len(surf.poles) - 3 * (surf.closure == PERIODIC)
    i = int(np.searchsorted(surf.uknots, at, side="right")) - 3
    way = P[(i + 2) % n, 5] - P[(i - 1) % n, 5]
    way *= by / np.linalg.norm(way)
    for k, sign in ((i, 1.0), (i + 1, -1.0)):
        P[k % n, 5:7] += sign * way + out * np.cross(way, [0.0, 0.0, 1.0 / by])
    if surf.closure == PERIODIC:
        P[-3:] = P[:3]
    return replace(surf, poles=P, cache={})


@pytest.mark.parametrize("closure", [PERIODIC, C0])
@pytest.mark.parametrize("at", [0.3, 0.55])
def test_poles_that_go_back_and_forth_are_ironed_and_no_others(at, closure):
    clean = _wall(at, closure=closure)
    assert not len(pleats(clean, 0.0, 1.0)[0])
    assert ironed(clean, 0.0, 1.0) is None
    surf = _pleated(clean, at)
    u, v = pleats(surf, 0.0, 1.0)
    assert len(u)
    assert np.abs(u - at).max() < 5 * FINE
    assert np.abs(v - 0.45).max() < 0.35
    got = ironed(surf, 0.0, 1.0)
    assert not len(pleats(got, 0.0, 1.0)[0])
    moved = np.linalg.norm(got.poles - surf.poles, axis=2)
    assert 0.0 < moved.max() < 0.05
    i, j = np.nonzero(moved)
    assert np.ptp(i) < 12  # of 53 round the wall
    assert j.min() >= 1
    w = np.linspace(0.0, 1.0, 400)
    a, b = np.meshgrid(at + 10 * FINE * (w - 0.5), w[::8])
    off = np.linalg.norm(got.evaluate(a.ravel(), b.ravel()) - clean.evaluate(a.ravel(), b.ravel()),
                         axis=1)  # fmt: skip
    assert off.max() < 0.03


def test_a_pleat_at_the_seam_of_a_periodic_wall_is_found_and_the_wall_stays_closed():
    surf = _pleated(_wall(0.0), 0.0)
    assert len(pleats(surf, 0.0, 1.0)[0])
    got = ironed(surf, 0.0, 1.0)
    assert not len(pleats(got, 0.0, 1.0)[0])
    assert np.array_equal(got.poles[-3:], got.poles[:3])


def test_the_seam_of_an_open_wall_stays_where_it_is():
    clean = _wall(5 * FINE, closure=C0)
    surf = _pleated(clean, 2 * FINE)
    assert len(pleats(surf, 0.0, 1.0)[0])
    got = ironed(surf, 0.0, 1.0)
    assert np.array_equal(got.poles[[0, -1]], surf.poles[[0, -1]])
    assert not np.array_equal(got.poles, surf.poles)


@pytest.mark.parametrize("b", [0.05, 0.4])
def test_the_nose_of_a_thin_wall_is_no_pleat(b):
    """Its normal turns by 180 degrees between two or three samples, but not back."""
    assert not len(pleats(_wall(b=b), 0.0, 1.0)[0])


@pytest.mark.parametrize(("target", "taken"), [(0.03, True), (1e-3, False)])
def test_a_fit_is_ironed_only_as_far_as_its_vertices_allow(target, taken):
    """The vertices are on the surface with the pleat, which stands 0.01 mm out of the wall."""
    surf = _pleated(_wall(), out=0.01)
    u, v = np.r_[np.linspace(0.0, 1.0, 40), 0.3 + FINE * np.arange(-5, 6)], np.linspace(0, 1, 41)
    a, b = (x.ravel() for x in np.meshgrid(u, v))
    P, tri = surf.evaluate(a, b), np.arange(3 * (len(a) // 3)).reshape(-1, 3)
    res = FreeformResult(surf, 1e-9, 1e-9, (50, 8), None, np.zeros((len(tri), 2)))
    got = sections._without_pleats(res, P, tri, np.arange(len(P)), target, 0.0, 1.0)
    assert (got is not res) is taken
    if taken:
        assert not len(pleats(got.surface, 0.0, 1.0)[0])
        assert 1e-4 < got.max_resid <= target
        assert np.abs(got.surface.distance(P)).max() <= target
        assert got.tri_uv.shape == (len(tri), 2)


def test_a_wall_by_sections_is_delivered_without_its_pleats(monkeypatch):
    """The fit is asked for pleats in the range of the wall, and what comes back is judged."""
    from test_sections import _band

    a = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    P, tri, topo = _band(np.c_[10.0 * np.cos(a), 6.0 * np.sin(a)], 6, lambda x, y, h: np.c_[
        x, y, np.full(len(x), 8.0 * h)])  # fmt: skip
    seen = []

    def watch(res, P, tri, _firm, target, v0, v1):
        seen.append((target, v0, v1))
        return res

    monkeypatch.setattr(sections, "_without_pleats", watch)
    res = sections.fit_sections(P, tri, *topo, 0.05)
    assert res is not None
    ((target, v0, v1),) = seen
    v = res.surface.closest(P)[0][:, 1]
    assert target == pytest.approx(0.025)
    assert v0 == pytest.approx(v.min(), abs=1e-3)
    assert v1 == pytest.approx(v.max(), abs=1e-3)
