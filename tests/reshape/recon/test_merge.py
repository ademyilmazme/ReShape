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
    labels, new, _fits, n = merge_across(ctx, table, region, types, fits, PARAMS, np.inf, set())
    assert n == 1
    where = labels[region == 2][0]
    assert new[where] == "cylinder"
    assert (labels[region == 1] == where).all()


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
