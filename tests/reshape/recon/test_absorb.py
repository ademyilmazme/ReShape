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


def _wave_with_a_hole():
    """A smooth sheet no analytic surface holds, a patch in its middle cut out as a region of its
    own (as an exact face is): the rest has no surface."""
    from reshape.recon import fits as F

    x, y = np.linspace(0.0, 10.0, 25), np.linspace(0.0, 8.0, 21)
    X, Y = np.meshgrid(x, y, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), (0.4 * np.sin(0.7 * X) * np.cos(0.5 * Y)).ravel()])
    T = []
    for i in range(24):
        for j in range(20):
            a, b, c, d = i * 21 + j, (i + 1) * 21 + j, (i + 1) * 21 + j + 1, i * 21 + j + 1
            T += [(a, b, c), (a, c, d)]
    T = np.array(T)
    c = V[T].mean(axis=1)
    labels = ((np.abs(c[:, 0] - 5.0) > 1.5) | (np.abs(c[:, 1] - 4.0) > 1.2)).astype(np.int64)
    piece = F.Fit("cylinder", {"a": np.array([1.0, 0, 0]), "p0": np.zeros(3), "R": 1.0}, 0.0, 0.0)
    return V, T, labels, {0: "cylinder", 1: "freeform"}, {0: piece, 1: None}


def _reunited(V, T, labels, types, fits, smooth=None, fit=None):
    from reshape.recon import workclock
    from reshape.recon.absorb import reunite
    from reshape.recon.segment import _freeform

    table = build_edge_table(V, T)
    params = SegParams(tau_mm=0.02, facet_cap_mm=0.05, freeform_fit=True)
    none = np.zeros(table.n_edges, bool)
    smooth = ~none if smooth is None else smooth(table)
    return reunite(_Ctx(table, params.facet_cap_mm), table, labels, types, fits, params, none,
                   smooth, fit or _freeform, workclock.now() + 1000.0)  # fmt: skip


def test_a_smooth_group_without_its_exact_faces_surface_is_fitted_as_a_whole():
    V, T, labels, types, fits = _wave_with_a_hole()
    lab, kinds, fits2, n = _reunited(V, T, labels, types, fits)
    assert n == 1
    assert kinds == {0: "bspline"}
    assert not lab.any()
    assert np.abs(fits2[0].params["surface"].distance(V)).max() <= 0.02
    assert types == {0: "cylinder", 1: "freeform"}  # the first network's, untouched


def test_only_a_group_with_an_unfitted_region_and_a_fitting_surface_is_reunited():
    V, T, labels, types, fits = _wave_with_a_hole()
    # every region has its surface: nothing to repair
    done = {0: fits[0], 1: fits[0]}
    assert _reunited(V, T, labels, {0: "cylinder", 1: "cylinder"}, done)[3] == 0
    # the two regions are separate smooth groups
    apart = _reunited(V, T, labels, types, fits,
                      lambda t: labels[t.tri[:, 0]] == labels[t.tri[:, 1]])  # fmt: skip
    assert apart[3] == 0
    np.testing.assert_array_equal(apart[0], labels)
    # no surface holds the whole within the tolerance: nothing is forced
    refused = _reunited(V, T, labels, types, fits, fit=lambda *_a: None)
    assert refused[3] == 0
    assert refused[1] == types
