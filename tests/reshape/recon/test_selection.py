# ruff: noqa: PT018
"""The global network selection (report 36, priorities 2 and 3) on exact meshes: an artificial
split of one surface and an unfitted leftover are rejoined; a genuine tangent boundary stays."""

from __future__ import annotations

import numpy as np

from reshape.recon import fits as F
from reshape.recon import workclock
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.segment import FREEFORM, SegParams, _Ctx
from reshape.recon.selection import select_network

TAU = 0.05


def _sheet(z_of, xs, ys):
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), z_of(X.ravel())])
    ny = len(ys)
    T = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            T += [(a, b, c), (a, c, d)]
    return V, np.array(T)


def _cylinder_patch(r=8.0, n=40, ny=12):
    """A quarter of a cylinder of radius ``r`` about the y axis (vertices exactly on it)."""
    th = np.linspace(-0.8, 0.8, n)
    ys = np.linspace(0.0, 20.0, ny)
    TH, Y = np.meshgrid(th, ys, indexing="ij")
    V = np.column_stack([r * np.sin(TH.ravel()), Y.ravel(), r * np.cos(TH.ravel())])
    _, T = _sheet(lambda x: x, th, ys)
    return V, T


def _run(V, T, labels, types):
    table = build_edge_table(V, T)
    ctx = _Ctx(table, None)
    params = SegParams(tau_mm=TAU)
    fits = {}
    for r, kind in types.items():
        if kind == FREEFORM:
            fits[r] = None
            continue
        tris = np.flatnonzero(labels == r)
        _, P, FN, TC, VN = ctx.region_data(tris)
        fits[r] = F.fit_type(kind, P, FN, TC, VN, ctx.weights(tris))
    sharp = np.zeros(len(table.edges), bool)
    return select_network(ctx, table, labels, types, fits, params, sharp,
                          workclock.now() + 2000.0)  # fmt: skip


def test_an_artificial_split_of_one_cylinder_is_rejoined_as_that_cylinder():
    V, T = _cylinder_patch()
    labels = (V[T].mean(axis=1)[:, 0] > 0.3).astype(np.int64)  # cut off-centre
    new, types, fits, info = _run(V, T, labels, {0: "cylinder", 1: "cylinder"})
    assert len(types) == 1 and types[0] == "cylinder"
    assert abs(fits[0].params["R"] - 8.0) < 1e-6 and fits[0].max_resid < 1e-6
    assert info["bits_after"] < info["bits_before"]


def test_an_unfitted_leftover_is_absorbed_by_the_face_it_lies_on():
    V, T = _cylinder_patch()
    labels = (V[T].mean(axis=1)[:, 0] > 4.0).astype(np.int64)
    new, types, fits, _ = _run(V, T, labels, {0: "cylinder", 1: FREEFORM})
    assert list(types.values()) == ["cylinder"]


def test_a_genuine_tangent_fillet_keeps_its_boundary():
    R = 5.0
    xs = np.unique(np.concatenate([np.arange(-4.0, 0.0, 0.25), np.arange(0.0, 3.01, 0.25)]))
    V, T = _sheet(lambda x: np.where(x < 0, 0.0, R - np.sqrt(np.maximum(R * R - x * x, 0.0))),
                  xs, np.arange(0.0, 10.01, 0.25))  # fmt: skip
    labels = (V[T].mean(axis=1)[:, 0] > 0).astype(np.int64)
    new, types, _fits, info = _run(V, T, labels, {0: "plane", 1: "cylinder"})
    assert sorted(types.values()) == ["cylinder", "plane"]
    assert info["evidence"].get("supported_g1", 0) == 1


def test_a_coarse_fillet_strip_is_the_rolling_ball_blend_of_its_identified_faces():
    # floor (z = 0, x > 2), fillet of radius 2 with one inner row (two triangle rows), wall
    # (x = 0, z > 2): the strip has no fit of its own; its neighbours leave its radius free
    from reshape.recon.selection import _blends

    r = 2.0
    arc = np.linspace(1.5 * np.pi, np.pi, 3)
    x = np.r_[10.0, 7.0, r + r * np.cos(arc), 0.0, 0.0]
    z = np.r_[0.0, 0.0, r + r * np.sin(arc), 5.0, 9.0]
    ys = np.linspace(0.0, 12.0, 5)
    V = np.array([(a, y, b) for a, b in zip(x, z, strict=True) for y in ys])
    _, T = _sheet(lambda q: q, np.arange(len(x), dtype=float), ys)
    row = np.arange(len(T)) // (2 * (len(ys) - 1))
    labels = np.where(row < 2, 0, np.where(row < 4, 1, 2)).astype(np.int64)
    ctx = _Ctx(build_edge_table(V, T), None)
    types, fits = {0: "plane", 1: FREEFORM, 2: "plane"}, {1: None}
    for k in (0, 2):
        tris = np.flatnonzero(labels == k)
        _, P, FN, TC, VN = ctx.region_data(tris)
        fits[k] = F.fit_type("plane", P, FN, TC, VN, ctx.weights(tris))
    n = _blends(ctx, labels, types, fits, {0, 2}, {(0, 1): 1.0, (1, 2): 1.0},
                SegParams(tau_mm=TAU))  # fmt: skip
    assert n == 1
    assert types[1] == "cylinder"
    assert abs(fits[1].params["R"] - r) < 1e-6
    # without identified neighbours on both sides there is no hypothesis
    types2, fits2 = {0: "plane", 1: FREEFORM, 2: "plane"}, {**fits, 1: None}
    assert _blends(ctx, labels, types2, fits2, {0}, {(0, 1): 1.0, (1, 2): 1.0},
                   SegParams(tau_mm=TAU)) == 0  # fmt: skip


def test_the_two_halves_of_a_wrapped_spline_still_name_each_other_after_the_selection():
    from types import SimpleNamespace

    V, T = _sheet(lambda x: 0.0 * x, np.linspace(0.0, 10.0, 9), np.linspace(0.0, 10.0, 9))
    labels = np.where(V[T].mean(axis=1)[:, 0] > 5.0, 9, 5).astype(np.int64)
    surf = SimpleNamespace(edf=16.0, poles=np.zeros((4, 4, 3)))
    fits = {r: F.Fit("bspline", {"surface": surf, "split": {"u": 0.5, "twin": t, "side": s}},
                     0.01, 0.01) for r, t, s in ((5, 9, -1), (9, 5, 1))}  # fmt: skip
    table = build_edge_table(V, T)
    new, _types, out, info = select_network(
        _Ctx(table, None), table, labels, {5: "bspline", 9: "bspline"}, fits,
        SegParams(tau_mm=TAU), np.zeros(len(table.edges), bool), workclock.now() + 2000.0,
    )  # fmt: skip
    assert not info["changed"]
    a, b = (int(new[labels == r][0]) for r in (5, 9))
    assert out[a].params["split"]["twin"] == b
    assert out[b].params["split"]["twin"] == a
