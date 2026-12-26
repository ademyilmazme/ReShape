"""Which neighbour a few triangles are joined to (report 39)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from reshape.recon import fits as F
from reshape.recon.merge import merge_across, merge_regions
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table

R = 20.0
PARAMS = SimpleNamespace(tau_mm=0.05, facet_check=True)


def _plate():
    """A plane that runs into a cylinder of radius 20, the two tangent along the y axis. A needle of
    the cylinder's mesh, its short side on that axis, belongs to neither region yet."""
    a = np.radians(np.arange(0.0, 30.1, 3.0))
    y = np.linspace(0.0, 10.0, 6)
    flat = [[-8.0, v, 0.0] for v in y] + [[0.0, v, 0.0] for v in y]
    bent = [[R * np.sin(t), v, R * np.cos(t) - R] for t in a[1:] for v in y]
    V = np.array([*flat, *bent, [0.0, 0.01, 0.0]])
    T, region = [], []
    for k in range(len(a)):
        for j in range(len(y) - 1):
            p, q = 6 * k + j, 6 * (k + 1) + j
            T += [[p, q, q + 1], [p, q + 1, p + 1]]
            region += [min(k, 1)] * 2
    # the first cell beyond the axis, from (0, 0) and (0, 0.01) on
    i = T.index([6, 12, 13])
    needle, tip = len(V) - 1, 12
    T[i], T[i + 1] = [needle, tip, 13], [needle, 13, 7]
    T.append([6, tip, needle])
    region.append(2)
    T[T.index([0, 6, 7])] = [0, needle, 7]
    T.append([0, 6, needle])
    region.append(0)
    return V, np.array(T), np.array(region)


def test_a_needle_goes_to_the_face_it_is_on_and_not_to_the_plane_beside_it():
    V, T, region = _plate()
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.05)
    assert len(table.edges) == (3 * len(T) - 2 * (11 + 5)) / 2  # closed but for the outer border
    fits, types = {}, {0: "plane", 1: "cylinder", 2: "plane"}
    for r, kind in types.items():
        _, P, FN, TC, VN = ctx.region_data(np.flatnonzero(region == r))
        fits[r] = F.fit_type(kind, P, FN, TC, VN)
    needle = np.unique(T[region == 2])
    off = {r: np.abs(F.residuals(types[r], fits[r].params, V[needle])).max() for r in (0, 1)}
    assert off[1] < 1e-6 < off[0] < PARAMS.tau_mm  # both hold it
    labels, new, _fits, n = merge_across(ctx, table, region, types, fits, PARAMS, np.inf, {})
    assert n == 1
    where = labels[region == 2][0]
    assert new[where] == "cylinder"
    assert (labels[region == 1] == where).all()


def _kinked(off: float = 0.0015):
    """A flat strip and a wall of radius 20 that meets it at 3 degrees along the y axis, its
    vertices ``off`` the cylinder one way and the other. The wall's first row, 0.02 mm wide, is a
    region of its own: 40 slivers that are within 0.001 mm of the plane."""
    a = np.radians(np.r_[3.0, 3.0 + 0.057, np.arange(6.0, 40.0, 3.0)])
    y = np.linspace(0.0, 4.0, 21)
    n, sign = len(y), np.where(np.arange(len(y)) % 2, 1.0, -1.0)
    x = [np.full(n, -1.0), np.zeros(n)]
    z = [np.zeros(n), np.zeros(n)]
    for k, t in enumerate(a[1:]):
        r = R + off * sign * (-1.0) ** k
        x.append(r * np.sin(t) - R * np.sin(a[0]))
        z.append(r * np.cos(t) - R * np.cos(a[0]))
    V = np.stack([np.ravel(x), np.tile(y, len(x)), np.ravel(z)], axis=1)
    T, region = [], []
    for k in range(len(x) - 1):
        p = n * k + np.arange(n - 1)
        T += [np.c_[p, p + n, p + n + 1], np.c_[p, p + n + 1, p + 1]]
        region += [np.full(2 * (n - 1), {0: 0, 1: 2}.get(k, 1))]
    return V, np.concatenate(T), np.concatenate(region)


def test_slivers_of_a_wall_do_not_go_to_the_exact_plane_that_it_meets_at_a_small_angle():
    V, T, region = _kinked()
    ctx = MeshCtx(build_edge_table(V, T), 0.05)
    fits, types = {}, {0: "plane", 1: "cylinder", 2: "plane"}
    for r, kind in types.items():
        _, P, FN, TC, VN = ctx.region_data(np.flatnonzero(region == r))
        fits[r] = F.fit_type(kind, P, FN, TC, VN)
    slivers = V[np.unique(T[region == 2])]
    off = {r: np.abs(F.residuals(types[r], fits[r].params, slivers)).max() for r in (0, 1)}
    assert 1e-3 < off[0] < 3e-3  # both hold them, the wall as well as its own triangles
    assert off[1] < fits[1].max_resid < 3e-3
    ctx.exact_mm[region == 0] = 1e-4
    labels, new, _fits, _n = merge_across(ctx, ctx.table, region, types, fits, PARAMS, np.inf, {})
    assert len(np.unique(labels)) == 2
    assert (labels[region > 0] == labels[region == 1][0]).all()
    assert new[int(labels[region == 1][0])] == "cylinder"


def test_pieces_of_one_plane_are_joined_and_those_of_two_are_not():
    x, y = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    T = np.array([t for i in range(3) for j in range(2)
                  for t in ([3 * i + j, 3 * i + j + 3, 3 * i + j + 4],
                            [3 * i + j, 3 * i + j + 4, 3 * i + j + 1])])  # fmt: skip
    for lift, left in ((0.0, 1), (1.0, 2)):
        z = np.where(x > 2.0, lift, 0.0)
        ctx = MeshCtx(build_edge_table(np.stack([x, y, z], axis=2).reshape(-1, 3), T), 0.05)
        parts = [(np.arange(4 * k, 4 * k + 4), "plane", None) for k in range(3)]
        assert len(merge_regions(ctx, list(parts), PARAMS, np.inf)) == left
