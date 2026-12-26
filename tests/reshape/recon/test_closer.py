"""Freeform surfaces of a fine, exact mesh are as close to their facets as the mesh can tell."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from reshape.recon import closer as C
from reshape.recon.freeform import fit_freeform
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.sortout import sort_out
from reshape.recon.tube import cut_path, fit_tube, parametrise_tube, tube_topology

TAU, AIM = 0.05, 0.01


def _ground(x, y):
    """Waves that end at y = 2: from there on every line along y is straight."""
    return 0.25 * np.sin(1.4 * x) * np.exp(-(((np.minimum(y, 2.0) - 1.0) / 0.8) ** 2))


def _patch(height=_ground):
    """Rows 0.1 mm apart up to y = 2, then one row of facets 1 mm long, as flat ground has them
    beside a hole: a vertex at either end and none between."""
    x, y = np.linspace(0.0, 4.0, 41), np.r_[np.arange(0.0, 2.05, 0.1), 3.0]
    V = np.array([[a, b, height(a, b)] for b in y for a in x])
    T, n = [], len(x)
    for j in range(len(y) - 1):
        for a in range(j * n, j * n + n - 1):
            T += [[a, a + 1, a + 1 + n], [a, a + 1 + n, a + n]]
    return V, np.array(T)


def _on_facets(V, T, n=12):
    i, j = (k.ravel() for k in np.meshgrid(np.arange(n + 1), np.arange(n + 1)))
    w = np.stack([i, j, n - i - j], 1)[i + j <= n] / n
    return np.einsum("mk,fki->fmi", w, V[T]).reshape(-1, 3)


def _off(surface, X) -> float:
    return float(np.abs(surface.distance(X)).max())


def test_a_surface_does_not_bulge_between_the_corners_of_long_facets():
    V, T = _patch()
    surface = fit_freeform(V, T, TAU).surface
    X = _on_facets(V, T)
    assert _off(surface, V) < 0.005  # its vertices say that all is well
    assert _off(surface, X) > 0.03
    fits, done = C.closer(V, T, np.zeros(len(T), int), {0: ("bspline", {"surface": surface})},
                          tau_mm=TAU, cap_mm=0.005)  # fmt: skip
    new = fits[0][1]["surface"]
    assert _off(new, X) < 1.1 * AIM
    assert done[0]["before_mm"] > 0.025  # (at three points in a span)
    assert done[0]["now_mm"] <= AIM
    # few knots, where they are needed
    assert new.poles[..., 0].size < 2 * surface.poles[..., 0].size


@pytest.mark.parametrize("cap", [None, 0.02])
def test_a_coarse_mesh_cannot_tell(cap):
    """The facets of a mesh whose chords are 0.02 mm off the part are no better than that."""
    V, T = _patch()
    fits = {0: ("bspline", {"surface": fit_freeform(V, T, TAU).surface})}
    out, done = C.closer(V, T, np.zeros(len(T), int), fits, tau_mm=TAU, cap_mm=cap)
    assert out[0] is fits[0]
    assert done == []


def test_other_regions_keep_their_surfaces():
    V, T = _patch()
    near = fit_freeform(V, T, TAU, target_share=0.02).surface
    swept = SimpleNamespace(swept=True)
    fits = {0: ("bspline", {"surface": near}), 1: ("bspline", {"surface": swept}),
            2: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": 0.0}),
            3: ("bspline", {"surface": near, "split": 4})}  # fmt: skip
    labels = np.zeros(len(T), int)
    labels[:3] = 1, 2, 3
    before = C.refined(near, V, T, 10.0 * AIM)
    assert before[1] == []  # close enough: no fit at all
    out, _done = C.closer(V, T, labels, fits, tau_mm=TAU, cap_mm=0.005)
    assert all(out[r] is fits[r] for r in (1, 2, 3))


def test_the_facets_give_a_point_wherever_the_net_has_none():
    """A net with ten spans along a facet with a vertex at either end."""
    V, T = _patch()
    surface = fit_freeform(V, T, TAU).surface
    region = C._Region(surface, V, T, AIM, 1e-4)
    uv = V[:, :2] / [4.0, 3.0]
    net = np.arange(1, 10) / 10.0, np.r_[np.arange(1, 5) / 6.0, 2.0 / 3.0 + np.arange(1, 10) / 30.0]
    X, at, facet = region.between(net, uv)
    cells = np.r_[C._cells(net, uv), C._cells(net, at)]
    assert len(np.unique(C._cells(net, at))) == len(at)  # one each ...
    assert not np.isin(C._cells(net, at), C._cells(net, uv)).any()  # ... where no vertex is
    assert len(np.unique(cells)) > 0.95 * 9 * 10 * 14
    assert at[:, 1].min() > 0.6  # between the long rows alone
    np.testing.assert_allclose(X[:, :2] / [4.0, 3.0], at, atol=1e-12)
    n = np.cross(V[T[facet, 1]] - V[T[facet, 0]], V[T[facet, 2]] - V[T[facet, 0]])
    off = np.einsum("ij,ij->i", X - V[T[facet, 0]], n) / np.linalg.norm(n, axis=1)
    assert np.abs(off).max() < 1e-12  # on the facet named


def _tube(n=48):
    """A slightly oval tube, z = 0 to 3 in rows 0.1 mm apart, and one row of facets 1 mm long."""
    a, z = np.arange(n) * 2.0 * np.pi / n, np.r_[np.arange(0.0, 3.05, 0.1), 4.0]
    r = 1.0 + 0.05 * np.cos(2.0 * a)[None, :] * np.exp(-((np.minimum(z, 3.0) - 1.5) ** 2))[:, None]
    V = np.stack([r * np.cos(a), r * np.sin(a), np.broadcast_to(z[:, None], r.shape)], 2)
    T = []
    for j in range(len(z) - 1):
        for i in range(n):
            p, q = j * n + i, j * n + (i + 1) % n
            T += [[p, q, q + n], [p, q + n, p + n]]
    return V.reshape(-1, 3), np.array(T)


def test_a_facet_across_the_seam_of_a_closed_surface_is_not_halfway_round():
    V, T = _tube()
    low, high, holes = tube_topology(V, T)
    par = parametrise_tube(V, T, low, high, holes, cut_path(V, T, low, high, holes))
    surface = fit_tube(V, par, TAU, "periodic").surface
    region = C._Region(surface, V, T, AIM, 1e-4)
    uv = surface.closest(V)[0]
    net = C._inner(surface.uknots), np.linspace(0.0, 1.0, 40)[1:-1]
    X, at, _facet = region.between(net, uv)
    assert len(X) > 100
    assert np.linalg.norm(surface.evaluate(at[:, 0], at[:, 1]) - X, axis=1).max() < 0.1


def test_a_step_that_folds_gives_way_to_the_one_before(monkeypatch):
    V, T = _patch()
    surface = fit_freeform(V, T, TAU).surface
    _was, steps = C.refined(surface, V, T, AIM)
    assert len(steps) == 2
    monkeypatch.setattr(C, "refined", lambda *_a: (0.03, steps))
    bad = {id(steps[-1][1])}
    monkeypatch.setattr(C, "_folds", lambda s, _P, _aim: int(id(s) in bad))
    got, note = C._better(surface, V, T, AIM, TAU)
    assert got is steps[0][1]
    assert note["folded"] == 1
    bad.add(id(steps[0][1]))
    got, note = C._better(surface, V, T, AIM, TAU)
    assert got is None
    assert note["folded"] == 2 * len(C.SMOOTH)
    bad.add(id(surface))  # (a surface that folds as it is may give way to one that does as well)
    assert C._better(surface, V, T, AIM, TAU)[0] is steps[-1][1]


def test_facets_that_face_the_other_way_are_counted_if_they_have_a_direction():
    V, T = _patch(lambda x, y: 0.0 * x)
    surface = fit_freeform(V, T, TAU).surface
    assert C._turned(surface, V[T], 0.02) == 0.0
    t = V[T].copy()
    t[7] = t[7][::-1]
    assert C._turned(surface, t, 0.02) == pytest.approx(0.005)
    t[7, :, 1] = t[7, 0, 1] + 0.1 * (t[7, :, 1] - t[7, 0, 1])  # a needle 0.01 mm high
    assert C._turned(surface, t, 0.02) == 0.0


def _with_a_floor(noise: float):
    """The patch, and a floor below it whose vertices show how exact the mesh is."""
    V, T = _patch()
    F, S = _patch(lambda x, y: 0.0 * x - 5.0)
    F[:, 2] += noise * np.random.default_rng(1).standard_normal(len(F))
    labels = np.repeat([0, 1], [len(T), len(S)])
    fits = {0: ("bspline", {"surface": fit_freeform(V, T, TAU).surface}),
            1: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": -5.0})}  # fmt: skip
    return np.r_[V, F], np.r_[T, S + len(V)], labels, fits


@pytest.mark.parametrize(("noise", "exact"), [(0.0, True), (0.003, False)])
def test_the_sorting_ends_with_it_where_the_points_are_exact(noise, exact):
    V, T, labels, fits = _with_a_floor(noise)
    table = build_edge_table(V, T)
    sharp = np.zeros(len(table.edges), bool)
    _labels, out, info = sort_out(V, T, table, sharp, labels, fits, tau_mm=TAU, cap_mm=0.005,
                                  sew_mm=0.01, join=lambda _l, _r: None)  # fmt: skip
    assert info["exact"] is exact
    assert [d["region"] for d in info["closer"]] == [0] * exact
    X = _on_facets(V, T[labels == 0])
    assert (_off(out[0][1]["surface"], X) < 1.1 * AIM) == exact
