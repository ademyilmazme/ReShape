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
