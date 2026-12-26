"""Freeform regions of coarse meshes (report 39): surfaces held to the few facets they leave,
groups with the scraps false creases cut off them, and strips that close to a tube."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from reshape.recon.bsurface import FreeformSurface
from reshape.recon.freeform import fit_freeform
from reshape.recon.groupspline import freeform_fit, held, tube_fit, with_scraps
from reshape.recon.holdfacets import hold_facets
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.segment import SegParams
from reshape.recon.sortout import sort_out, torn


def _sheet(nx: int = 9, ny: int = 21):
    """A flat grid of long triangles: 5 mm along x, 0.5 mm along y."""
    x, y = np.meshgrid(5.0 * np.arange(nx), 0.5 * np.arange(ny), indexing="ij")
    V = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    T = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b = i * ny + j, (i + 1) * ny + j
            T += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V, np.array(T)


def _wavy(V: np.ndarray, T: np.ndarray, height: float):
    """A surface through the vertices of ``_sheet`` that rises between two rows of them."""
    fine = np.array([[x, y] for x in np.linspace(0.0, 40.0, 81) for y in np.linspace(0, 10, 41)])
    bump = np.where((fine[:, 0] > 10) & (fine[:, 0] < 15), np.sin(np.pi * fine[:, 0] / 5) ** 2, 0)
    z = height * bump * np.exp(-((fine[:, 1] - 5.0) ** 2))
    tri = [[a, a + 41, a + 42] for a in range(80 * 41) if a % 41 < 40]
    tri += [[a, a + 42, a + 1] for a in range(80 * 41) if a % 41 < 40]
    res = fit_freeform(np.column_stack([fine, z]), np.array(tri), 1e-3)
    uv = res.surface.closest(V)[0]
    return replace(res.surface, seed_xyz=V, seed_uv=uv, cache={})


def test_a_surface_that_waves_between_the_vertices_is_held_to_the_facets_there():
    V, T = _sheet()
    wavy = _wavy(V, T, 0.3)
    limit = np.full(len(T), 0.1)
    middles = 0.5 * (V[T[:, 0]] + V[T[:, 1]])
    before = np.abs(wavy.distance(middles))
    assert before.max() > 0.25
    assert (before > 0.1).sum() < 0.05 * len(T)
    got = hold_facets(wavy, V, T, limit, 0.01)
    assert np.abs(got.distance(middles)).max() <= 0.1
    assert np.abs(got.distance(V)).max() <= 0.01
    far = np.column_stack([np.linspace(25.0, 40.0, 50), np.full(50, 5.0), np.zeros(50)])
    moved = got.evaluate(*wavy.closest(far)[0].T) - wavy.evaluate(*wavy.closest(far)[0].T)
    assert np.linalg.norm(moved, axis=1).max() < 0.005  # two rows of vertices away


def test_no_surface_leaves_its_vertices_for_the_facets():
    """The facets of an arc are off by their chord error: a surface through the vertices cannot
    come closer to all of them."""
    a = np.linspace(0.0, 1.5, 7)
    V = np.array([[10.0 * np.cos(t), y, 10.0 * np.sin(t)] for t in a for y in range(6)])
    T = []
    for i in range(6):
        for j in range(5):
            p, q = i * 6 + j, (i + 1) * 6 + j
            T += [[p, q, q + 1], [p, q + 1, p + 1]]
    T = np.array(T)
    res = fit_freeform(V, T, 0.01)
    assert res.max_resid < 0.01
    assert hold_facets(res.surface, V, T, np.full(len(T), 0.02), 0.001) is None


def test_a_surface_that_leaves_many_facets_is_not_held():
    V, T = _sheet()
    ctx = MeshCtx(build_edge_table(V, T), 0.01)
    res = fit_freeform(V, T, 0.05)
    tris = np.arange(len(T))
    few = held(ctx, tris, replace(res, surface=_wavy(V, T, 0.3)), 0.05)
    assert few is not None
    assert ctx.facet_ok("bspline", {"surface": few.surface}, tris, 0.05).all()
    s = res.surface
    poles = s.poles.copy()
    poles[..., 2] += 0.4 * (-1.0) ** np.arange(len(poles))[:, None]
    assert held(ctx, tris, replace(res, surface=replace(s, poles=poles, cache={})), 0.05) is None


def _tube(n: int = 40, rows: int = 12, r: float = 6.0):
    """A bent elliptic tube with flat ends; per triangle: 0 side, 1 and 2 the ends."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    V, T, face = [], [], []
    for k in range(rows + 1):
        s = k / rows
        x, y = r * np.cos(a) + 3.0 * s * s, (0.6 + 0.2 * s) * r * np.sin(a)
        V += np.column_stack([x, y, np.full(n, 30.0 * s)]).tolist()
    for k in range(rows):
        for i in range(n):
            p, q = k * n + i, k * n + (i + 1) % n
            T += [[p, q, q + n], [p, q + n, p + n]]
            face += [0, 0]
    top = rows * n
    for i in range(1, n - 1):
        T += [[0, i + 1, i], [top, top + i, top + i + 1]]
        face += [1, 2]
    return np.array(V), np.array(T), np.array(face)


def test_a_group_takes_back_the_scraps_that_false_creases_cut_off_it():
    V, T, face = _tube()
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.1)
    side = np.flatnonzero(face == 0)
    scrap = side[[5, 6, 7, 160, 161, 402, 640, 641, 642, 643]]
    piece = np.where(face == 0, 0, face)  # the group, its ends ...
    for k, t in enumerate(scrap.tolist()):
        piece[t] = 3 + k  # ... and one triangle each
    group = np.flatnonzero(piece == 0)
    none = np.zeros(len(T), bool)
    whole = with_scraps(ctx, table, group, piece, none)
    assert np.array_equal(whole, side)  # the ends meet it at right angles
    fixed = none.copy()
    fixed[scrap[0]] = True
    assert np.array_equal(with_scraps(ctx, table, group, piece, fixed),
                          np.setdiff1d(side, scrap[:1]))  # fmt: skip
    assert with_scraps(ctx, table, side, np.where(face == 0, 0, face), none) is None


def test_scraps_are_a_small_part_of_the_group():
    V, T, face = _tube()
    table = build_edge_table(V, T)
    piece = face.copy()
    side = np.flatnonzero(face == 0)
    piece[side[: len(side) // 4]] = 3  # a quarter of the side is a face of its own
    group = np.flatnonzero(piece == 0)
    assert with_scraps(MeshCtx(table, 0.1), table, group, piece, np.zeros(len(T), bool)) is None


def test_a_strip_that_closes_to_a_tube_gets_a_closed_surface():
    """A strip round the tube has an open surface. With the triangles between its ends the region
    is a tube, and no face on the open surface is bounded by its two rims."""
    V, T, face = _tube()
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.1)
    params = SegParams(tau_mm=0.05, facet_cap_mm=0.1)
    side = np.flatnonzero(face == 0)
    i = side // 2 % 40  # the column of quads
    strip = side[i > 0]
    fit, _res = freeform_fit(ctx, table, strip, np.zeros(0, int), params)
    assert not fit.params["surface"].closed
    assert not torn(V, T[strip], fit.params)
    assert torn(V, T[side], fit.params)
    closed = tube_fit(ctx, table, side, params)[0]
    assert not torn(V, T[side], closed.params)

    labels = face.astype(np.int64)
    fits = {0: ("bspline", fit.params), 1: ("plane", {"n": np.array([0.0, 0.0, -1.0]), "d": 0.0}),
            2: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": 30.0})}  # fmt: skip
    asked = []

    def join(labels, r):
        asked.append((r, int((labels == r).sum())))
        return "bspline", closed.params

    _l, out, info = sort_out(V, T, table, table.alpha > 1.0, labels, fits, tau_mm=0.05,
                             cap_mm=0.1, sew_mm=0.01, join=join)  # fmt: skip
    assert asked == [(0, len(side))]
    assert info["closed"] == [0]
    assert out[0][1]["surface"].closed


def test_a_hole_does_not_tear_an_open_surface():
    V, T = _sheet(12, 21)
    c = V[T].mean(axis=1)
    ring = T[(np.abs(c[:, 0] - 27.0) > 6.0) | (np.abs(c[:, 1] - 5.0) > 2.0)]
    uv = V[:, :2] / [55.0, 10.0]
    g = np.linspace(0.0, 1.0, 4)
    poles = np.array([[[55.0 * a, 10.0 * b, 0.0] for b in g] for a in g])
    knots = np.repeat([0.0, 1.0], 4)
    flat = FreeformSurface(poles, knots, knots, V, uv, "pca")
    assert not torn(V, ring, {"surface": flat})
