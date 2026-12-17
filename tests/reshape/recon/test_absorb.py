"""Regions without a fit given one (1.3, ``recon.absorb``): pieces of a narrow strip fitted
together, a sliver taken by the neighbour whose surface holds it."""

from __future__ import annotations

import time

import numpy as np

from reshape.recon.absorb import absorb_free
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.segment import SegParams, _Ctx


def _band(n: int = 24, radius: float = 2.0, height: float = 0.5):
    """The side of a closed cylinder (n quads round, two rows: three circles, which no sphere
    holds), its two end disks as fans. Side triangles first."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = np.c_[radius * np.cos(t), radius * np.sin(t)]
    V = np.r_[np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, 0.5 * height)],
              np.c_[ring, np.full(n, height)], [[0, 0, 0]], [[0, 0, height]]]  # fmt: skip
    side = []
    for row in range(2):
        o = row * n
        for i in range(n):
            j = (i + 1) % n
            side += [[o + i, o + j, o + n + j], [o + i, o + n + j, o + n + i]]
    bottom = [[3 * n, j, i] for i, j in ((i, (i + 1) % n) for i in range(n))]
    top = [[3 * n + 1, 2 * n + i, 2 * n + j] for i, j in ((i, (i + 1) % n) for i in range(n))]
    return V.astype(float), np.array(side + bottom + top)


def test_the_pieces_of_a_narrow_strip_are_one_cylinder():
    V, T = _band()
    table = build_edge_table(V, T)
    params = SegParams(tau_mm=0.025, facet_cap_mm=0.2)
    ctx = _Ctx(table, params.facet_cap_mm)
    n_side = 96
    labels = np.r_[np.arange(n_side) // 2, np.full(24, 48), np.full(24, 49)]  # 48 quads
    kinds = {k: "freeform" for k in range(48)} | {48: "plane", 49: "plane"}
    fits = {k: None for k in range(48)}
    from reshape.recon import fits as F

    for k in (48, 49):
        _, P, FN, TC, VN = ctx.region_data(np.flatnonzero(labels == k))
        fits[k] = F.fit_type("plane", P, FN, TC, VN)
    lab, kinds2, _fits2, n = absorb_free(ctx, table, labels, kinds, fits, params,
                                         time.perf_counter() + 60.0)  # fmt: skip
    assert n == 47
    side = np.unique(lab[:n_side])
    assert len(side) == 1
    assert kinds2[int(side[0])] == "cylinder"
    assert set(np.unique(lab[n_side:])) == {48, 49}  # the end disks keep their planes
