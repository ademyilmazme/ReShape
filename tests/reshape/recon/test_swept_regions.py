"""Swept faces as regions of a part (``recon.groupspline.swept_fit``): the vertices of a turned or
extruded face vouch for it, its coarse facets do not speak against it."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from reshape.core.errors import Cancelled
from reshape.recon import fits as F
from reshape.recon import groupspline
from reshape.recon.groupspline import freeform_fit, swept_fit
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.meshlimit import evident
from reshape.recon.reconstruct import reconstruct
from reshape.recon.regions import find_regions
from reshape.recon.segment import SegParams

TOL, LONG, DEEP = 0.05, 60.0, 25.0


def _wave(x):
    return 20.0 + 3.0 * np.sin(0.21 * x) + 0.002 * x * x


def _part(n: int):
    """A block with a wavy top, its long triangles as a CAD system makes them; per triangle its
    face: 0 the top, 1 the bottom, 2 and 3 the walls, 4 and 5 the ends."""
    x = np.linspace(0.0, LONG, n)
    low, high = np.c_[x, 0.0 * x], np.c_[x, _wave(x)]
    V = np.vstack([np.c_[p, np.full(n, z)] for z in (0.0, DEEP) for p in (low, high)])
    a, b, c, d = (k * n + np.arange(n) for k in range(4))  # low and high in front, and behind
    T, face = [], []

    def quads(k, p, q, r, s):
        T.extend([np.c_[p, q, r], np.c_[p, r, s]])
        face.append(np.full(2 * len(p), k))

    quads(0, b[:-1], d[:-1], d[1:], b[1:])
    quads(1, a[:-1], a[1:], c[1:], c[:-1])
    quads(2, a[:1], c[:1], d[:1], b[:1])
    quads(3, a[-1:], b[-1:], d[-1:], c[-1:])
    quads(4, a[:-1], b[:-1], b[1:], a[1:])
    quads(5, c[:-1], c[1:], d[1:], d[:-1])
    return V, np.concatenate(T), np.concatenate(face)


def test_the_mesh_is_a_closed_part():
    V, T, _face = _part(25)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all()
    C = V[T]
    volume = float(np.einsum("ij,ij->i", C[:, 0], np.cross(C[:, 1], C[:, 2])).sum()) / 6.0
    assert volume == pytest.approx(DEEP * LONG * _wave(np.linspace(0, LONG, 4001)).mean(), rel=5e-3)


def test_the_coarse_facets_of_an_extruded_face_do_not_speak_against_it():
    V, T, face = _part(25)
    top = np.flatnonzero(face == 0)
    ctx = MeshCtx(build_edge_table(V, T), 0.02)  # (a mesh finer elsewhere)
    fit, res = swept_fit(ctx, top, SegParams(tau_mm=TOL))
    s = fit.params["surface"]
    assert s.method == "extruded"
    assert fit.max_resid < 1e-3
    x = np.linspace(0.0, LONG, 500)
    assert np.abs(s.distance(np.c_[x, _wave(x), np.full(500, 9.0)])).max() < 0.005
    off = F.facet_distance("bspline", fit.params, V, T[top], accept_mm=0.0)
    assert off.max() > 0.02 + TOL  # farther than the mesh's chord error allows
    assert ctx.facet_ok("bspline", fit.params, top, TOL).all()
    assert ctx.holds_locally(fit, top, TOL)
    free = {"surface": replace(s, method="lscm", cache={})}
    assert not free["surface"].swept
    assert evident("bspline", fit.params, V[np.unique(T[top])], TOL)
    assert not evident("bspline", free, V[np.unique(T[top])], TOL)


def test_a_surface_that_leaves_its_facets_is_refused_though_it_is_swept():
    V, T, face = _part(25)
    top = np.flatnonzero(face == 0)
    ctx = MeshCtx(build_edge_table(V, T), 0.02)
    fit, _res = swept_fit(ctx, top, SegParams(tau_mm=TOL))
    s = fit.params["surface"]
    poles = s.poles.copy()
    poles[len(poles) // 2, :, 1] += 2.5
    assert not ctx.facet_ok(
        "bspline", {"surface": replace(s, poles=poles, cache={})}, top, TOL
    ).all()


def test_a_part_with_a_wavy_top_has_six_faces():
    V, T, _face = _part(25)
    solid, info, _model = reconstruct(V, T, fit_tol_mm=TOL, sew_tol_mm=0.005, facet_cap_mm=0.02)
    assert info["level"] == "analytic_freeform", info.get("fallback_reason")
    assert Counter(solid.index.surface_type_counts()) == {"plane": 5, "bspline": 1}
    assert info["analytic_build"]["edge_gap_mm"] < 1e-3


def _raising(error):
    def fit(*_args, **_options):
        raise error

    return fit


def test_a_fit_that_fails_leaves_its_facets_and_the_run_goes_on(monkeypatch):
    monkeypatch.setattr(groupspline, "fit_swept", _raising(ValueError("no such knots")))
    monkeypatch.setattr("reshape.recon.freeform.fit_freeform", _raising(ZeroDivisionError()))
    V, T, face = _part(25)
    r = find_regions(V, T, fit_tol_mm=TOL, facet_cap_mm=0.02)
    assert (r.labels >= 0).all()
    walls = np.unique(r.labels[face > 0])
    assert {r.fits[k][0] for k in walls.tolist() if k in r.fits} == {"plane"}
    assert "swept_fit: ValueError: no such knots" in r.seg["fit_errors"]
    assert any(x.startswith("freeform_fit: ZeroDivisionError") for x in r.seg["fit_errors"])


@pytest.mark.parametrize("error", [Cancelled.create("CANCELLED.REQUESTED", "stop"), MemoryError()])
def test_a_cancelled_run_stops_in_a_fit_as_well(error, monkeypatch):
    monkeypatch.setattr(groupspline, "fit_swept", _raising(error))
    V, T, face = _part(25)
    table, top = build_edge_table(V, T), np.flatnonzero(face == 0)
    ctx, params = MeshCtx(table, 0.02), SegParams(tau_mm=TOL)
    with pytest.raises(type(error)):
        swept_fit(ctx, top, params)
    with pytest.raises(type(error)):
        freeform_fit(ctx, table, top, np.zeros(0, int), params)
