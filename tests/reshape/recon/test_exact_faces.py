"""Exact faces on a mesh whose vertices are only as near them as the part's edges are, and what
later passes may do with an exact face (report 39)."""

from __future__ import annotations

import numpy as np

from reshape.recon import workclock
from reshape.recon.exactsplit import LEVELS, LOOSE, _Search, exact_faces
from reshape.recon.fits import fit_type
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.regions import find_regions
from reshape.recon.segment import SegParams

TAU = 0.05


def _prism(profile: np.ndarray, rows: int, depth: float):
    """The closed triangle mesh of a convex polygon ``(n, 2)`` swept along y."""
    n = len(profile)
    V = [[x, y, z] for y in np.linspace(0.0, depth, rows) for x, z in profile]
    T, seg = [], []
    for j in range(rows - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            T += [[a, b + n, b], [a, a + n, b + n]]
            seg += [i, i]
    for i in range(1, n - 1):  # the two ends
        T += [[0, i, i + 1], [(rows - 1) * n, (rows - 1) * n + i + 1, (rows - 1) * n + i]]
        seg += [n, n + 1]
    return np.array(V, float), np.array(T), np.array(seg)


def _rounded_bar(off: float):
    """A bar with one edge rounded (radius 3, 12 steps); the fillet's vertices ``off`` mm away."""
    a = np.radians(np.linspace(0.0, 90.0, 13))
    r = 3.0 + off * np.r_[0.0, np.random.default_rng(4).uniform(-1.0, 1.0, 11), 0.0]
    arc = np.column_stack([7.0 + r * np.cos(a), 7.0 + r * np.sin(a)])
    P = np.vstack([[[0.0, 0.0], [10.0, 0.0]], arc, [[0.0, 10.0]]])
    V, T, seg = _prism(P[::-1], 2, 30.0)
    n = len(P)
    face = np.array([0 if i == 0 else 1 if i <= 12 else i for i in range(n)] + [n, n + 1])
    return V, T, face[seg]


def _exact(V, T):
    table = build_edge_table(V, T)
    faces, left, band = exact_faces(MeshCtx(table, 0.05), table, np.arange(len(T)),
                                    SegParams(tau_mm=TAU, facet_cap_mm=0.05),
                                    workclock.now() + 3000.0)  # fmt: skip
    return faces, left, band


def test_a_fillet_whose_vertices_are_a_ten_thousandth_off_is_one_face():
    V, T, face = _rounded_bar(1e-4)
    faces, left, band = _exact(V, T)
    assert not len(left)
    got = {kind: tris for tris, kind, _f in faces if kind != "plane"}
    assert list(got) == ["cylinder"]
    assert np.array_equal(np.sort(got["cylinder"]), np.flatnonzero(face == 1))
    assert np.allclose(band[face == 1], LOOSE * TAU)
    assert np.allclose(band[face == 0], LEVELS[0] * TAU)  # the planes beside it are exact


def test_an_exact_fillet_is_found_at_the_fine_band_as_before():
    V, T, face = _rounded_bar(0.0)
    faces, left, band = _exact(V, T)
    assert not len(left)
    assert np.allclose(band, LEVELS[0] * TAU)
    assert sorted(k for _t, k, _f in faces) == ["cylinder"] + ["plane"] * 6


def test_the_crest_of_a_wave_is_no_loosely_exact_cylinder():
    """Eight strips where an extruded curve is bent most are within 2e-4 mm of a cylinder. Taken
    for a face they cut the wall in two (test_a_freeform_face_becomes_a_bspline_face)."""
    x = np.linspace(-1.5, 1.5, 41)
    P = np.vstack([[[-1.5, 0.0], [1.5, 0.0]], np.column_stack([x, 5.0 + np.cos(x)])[::-1]])
    V, T, seg = _prism(P[::-1], 2, 30.0)
    table = build_edge_table(V, T)
    s = _Search(MeshCtx(table, 0.05), table, np.arange(len(T)),
                SegParams(tau_mm=TAU, facet_cap_mm=0.05))  # fmt: skip
    reg = np.flatnonzero(np.isin(seg, np.arange(16, 24)))  # about x = 0
    fit = fit_type("cylinder", *s.ctx.region_data(reg)[1:], s.ctx.weights(reg))
    assert 2.5e-5 < fit.max_resid < 2.5e-4  # a loose face by its residual
    s.take(reg, fit)
    s.planes_between_faces(2.5e-5)
    assert all(kind == "plane" for _r, kind, _f in s.faces)
    assert len(s.faces) == 5


RIDGE = 0.035  # mm: well within the tolerance


def _roof():
    """A bar 40 mm long and 4 mm wide whose top is two planes that meet in its middle."""
    P = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 10.0], [20.0, 10.0 + RIDGE], [0.0, 10.0]])
    return _prism(P[::-1], 2, 4.0)


def test_a_surface_that_takes_over_an_exact_face_has_to_be_as_exact():
    V, T, seg = _roof()
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.05)
    top = np.flatnonzero((V[T][:, :, 2] >= 10.0 - 1e-9).all(axis=1) & (np.abs(ctx.fn[:, 1]) < 0.5))
    assert len(np.unique(seg[top])) == 2
    joint = {"n": np.array([0.0, 0.0, 1.0]), "d": 10.0 + 0.5 * RIDGE}
    assert ctx.facet_ok("plane", joint, top, TAU).all()
    ctx.exact_mm[top] = 1e-4
    assert not ctx.facet_ok("plane", joint, top, TAU).any()
    # its own surface still holds it, and a freeform surface is not judged by it
    half = top[seg[top] == seg[top[0]]]
    n = ctx.fn[half[0]]
    own = {"n": n, "d": float(n @ V[T[half[0], 0]])}
    assert ctx.facet_ok("plane", own, half, TAU).all()


def test_two_planes_that_nearly_continue_each_other_stay_two_faces():
    V, T, seg = _roof()
    reg = find_regions(V, T, fit_tol_mm=TAU, facet_cap_mm=0.05)
    assert reg.free == []
    assert {k for k, _g in reg.fits.values()} == {"plane"}
    assert len(np.unique(reg.labels)) == 7  # one fewer when the merge was judged by the tolerance
    for s in np.unique(seg):
        assert len(np.unique(reg.labels[seg == s])) == 1
