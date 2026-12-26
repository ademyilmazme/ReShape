"""A freeform face follows the edge it shares, and the edge is the one the mesh tells of
(report 39, priorities 1 to 3)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

from reshape.kernel import analyzer_report, build
from reshape.kernel.certify import boundary_spans
from reshape.kernel.network import shape_edges
from reshape.recon import fits as F
from reshape.recon import reconstruct as RR
from reshape.recon.bsurface import FreeformSurface
from reshape.recon.follow import BUDGET_SHARE, follow, strays
from reshape.recon.misfit import misfit
from reshape.recon.reconstruct import checked_solid
from reshape.surfnet.diagnose import Kind, assembly_stages

TAU = 0.05
BUDGET = BUDGET_SHARE * TAU
ANGLE = np.radians(40.0)  # between the normals of the top and of the front face
STEP = 3.0  # of the mesh, along the wave


def height(x):
    return 10.0 + 0.6 * np.sin(np.asarray(x) / 5.0)


def front(z):
    """y of the sloping front face at height ``z``."""
    return (z - 10.0) / np.tan(ANGLE)


def block(noise: float = 0.0):
    """``(V, T, labels)`` of a block with a wavy top (region 0), whose vertices lie on the part."""
    x = np.arange(0.0, 30.0 + 1e-9, STEP)
    w = np.linspace(0.0, 1.0, 6)
    z = height(x)
    y0 = front(z)
    top = np.stack([np.repeat(x, 6), (y0[:, None] + w * (20.0 - y0[:, None])).ravel(),
                    np.repeat(z, 6)], axis=1)  # fmt: skip
    n = len(x)
    low = np.concatenate([np.stack([x, np.full(n, y), np.zeros(n)], axis=1)
                          for y in (front(0.0), 20.0)])  # fmt: skip
    V = np.r_[top, low]
    a, b = np.arange(n) * 6, np.arange(n) * 6 + 5  # top border along the front, the back
    c, d = 6 * n + np.arange(n), 7 * n + np.arange(n)  # and the bottom's

    def strip(p, q):
        return [t for i in range(n - 1) for t in ((p[i], p[i + 1], q[i + 1]),
                                                  (p[i], q[i + 1], q[i]))]  # fmt: skip

    parts = [[t for j in range(5) for t in strip(a + j, a + j + 1)], strip(c, a), strip(b, d),
             strip(d, c)]  # fmt: skip
    for i, turn in ((0, 1), (n - 1, -1)):  # the two ends, fans from the front's lower corner
        rim = [*range(a[i], b[i] + 1), d[i]]
        parts.append([(c[i], p, q)[::turn] for p, q in zip(rim[:-1], rim[1:], strict=True)])
    T = np.array([t for p in parts for t in p])
    labels = np.repeat(np.arange(6), [len(p) for p in parts])
    t = V[T]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        T = T[:, ::-1]
    return V + noise * np.random.default_rng(0).normal(size=V.shape), T, labels


def network(wave: float, V, T, labels):
    """The regions' surfaces; the top is right at the vertices and up to ``wave`` off between."""
    u, v = np.linspace(0.0, 1.0, 129), np.linspace(0.0, 1.0, 9)
    x, y = -1.0 + 32.0 * u, -2.0 + 23.0 * v
    z = height(x) + wave * np.sin(np.pi * x / STEP)
    X = np.stack(np.broadcast_arrays(x[:, None], y[None], z[:, None]), axis=-1)
    su = make_interp_spline(u, X, k=3)
    sv = make_interp_spline(v, np.moveaxis(su.c, 1, 0), k=3)
    P = V[np.unique(T[labels == 0])]
    uv = np.stack([(P[:, 0] + 1.0) / 32.0, (P[:, 1] + 2.0) / 23.0], axis=1)
    fits = {0: ("bspline", {"surface": FreeformSurface(
        np.moveaxis(sv.c, 1, 0), su.t, sv.t, P, uv, "pca")})}  # fmt: skip
    for r in range(1, 6):
        f = F.fit_plane(V[np.unique(T[labels == r])])
        fits[r] = (f.kind, f.params)
    return fits


def gaps(handle):
    uses, left = boundary_spans(handle, max_pieces=20_000)
    assert not left
    return uses


def solid(mesh, fits, **kw):
    return checked_solid(*mesh, fits, [], fit_tol_mm=TAU, sew_tol_mm=1e-3, facet_cap_mm=0.05,
                         **kw)  # fmt: skip


def test_the_face_follows_the_edge_the_vertices_tell_of():
    mesh = block()
    fits = network(0.04, *mesh)
    handle, info, kept, free = solid(mesh, fits)
    assert handle is not None, info
    assert not free
    assert analyzer_report(handle).valid
    done = info["followed"]
    assert done["used"]
    assert done["skeleton"] == "the mesh's"
    assert done["edge_gap_before_mm"] > 2.0 * BUDGET
    assert max(u.bound.upper_mm for u in gaps(handle)) <= BUDGET
    assert info["edge_gap_mm"] < done["edge_gap_before_mm"]
    # every edge beside the top is that of the part as far as a cubic through its vertices is
    # (3e-3 mm), not the intersection of the two surfaces (0.06 mm beside it)
    for e in shape_edges(handle).values():
        P = e.evaluate(np.linspace(e.a, e.b, 101))
        if len(e.faces) == 2 and np.ptp(P[:, 0]) > 25.0 and P[:, 2].min() > 5.0:
            assert np.abs(P[:, 2] - height(P[:, 0])).max() < 4e-3
    # the planes are what they were, and the vertices of the top as close to it as before
    assert all(kept[r] is fits[r] for r in range(1, 6))
    P = mesh[0][np.unique(mesh[1][mesh[2] == 0])]
    assert np.abs(kept[0][1]["surface"].closest(P)[1]).max() < BUDGET


@pytest.mark.parametrize(("off", "gap"), [(0.04, False), (0.16, True)])
def test_a_large_network_is_built_again_only_for_a_gap(monkeypatch, off, gap):
    mesh = block()
    monkeypatch.setattr(build, "MANY", 0)
    looked = []
    real = RR.examine
    monkeypatch.setattr(RR, "examine", lambda *a: looked.append(real(*a)) or looked[-1])
    _handle, info, _kept, _free = solid(mesh, network(off, *mesh), most=0)
    assert looked[0].failed is None
    assert bool(looked[0].loose) is gap
    assert ("followed" in info) is gap


def test_a_face_within_its_budget_stays():
    mesh = block()
    fits = network(0.002, *mesh)
    handle, info, kept, _ = solid(mesh, fits)
    assert handle is not None
    assert "followed" not in info
    assert kept[0] is fits[0]


def test_on_a_noisy_mesh_the_skeleton_is_that_of_the_surfaces():
    """An edge through vertices that are 0.01 mm off would carry their noise."""
    mesh = block(noise=0.01)
    fits = network(0.04, *mesh)
    assert not misfit(*mesh, fits, TAU).exact
    assert misfit(*block(), network(0.04, *block()), TAU).exact
    handle, info, _, _ = solid(mesh, fits)
    assert handle is not None
    assert info["followed"]["skeleton"] == "the solid's"


@pytest.mark.parametrize("when", ["the skeleton", "the solid on it"])
def test_the_solids_own_skeleton_is_next_when_the_meshs_builds_nothing(monkeypatch, when):
    """The mesh's edges can cross where two surfaces hardly meet (Fusion 133389, coarse)."""
    mesh = block()
    real = RR.arrangement_solid

    def build(*a, moved, **k):
        kept = bool(moved.kept_edges)
        if moved.by_mesh and kept == (when == "the solid on it"):
            raise ValueError("not this one")
        return real(*a, moved=moved, **k)

    monkeypatch.setattr(RR, "arrangement_solid", build)
    handle, info, _, _ = solid(mesh, network(0.04, *mesh))
    assert handle is not None
    done = info["followed"]
    assert [x["skeleton"] for x in done["before"]] == ["the mesh's"]
    assert "not this one" in done["before"][0]["refused"]
    assert done["skeleton"] == "the solid's"
    assert done["used"]
    assert max(u.bound.upper_mm for u in gaps(handle)) <= BUDGET


def test_the_first_solid_stays_when_no_other_can_be_built(monkeypatch):
    mesh = block()
    fits, real = network(0.04, *mesh), RR.arrangement_solid

    def build(*a, moved, **k):
        if moved.by_mesh or moved.kept_edges:
            raise ValueError("not this one")
        return real(*a, moved=moved, **k)

    monkeypatch.setattr(RR, "arrangement_solid", build)
    handle, info, kept, free = solid(mesh, fits)
    assert handle is not None
    assert not free
    assert not info["followed"]["used"]
    assert all(kept[r] is fits[r] for r in fits)
    assert info["edge_gap_mm"] == info["followed"]["edge_gap_before_mm"] > BUDGET


@pytest.mark.parametrize(("wave", "taken"), [(0.04, False), (0.19, True)])
def test_a_small_gap_is_not_closed_by_leaving_the_mesh(monkeypatch, wave, taken):
    """The corrected solid is made to be 0.05 mm farther from the mesh: it is taken only where the
    first one has a gap above the target."""
    mesh = block()
    real, seen = RR.examine, []

    def farther(*a, **k):
        seen.append(real(*a, **k))
        if len(seen) > 1 and seen[-1].failed is None:
            seen[-1].measured["mesh_distance_mm"] += 0.05
        return seen[-1]

    monkeypatch.setattr(RR, "examine", farther)
    handle, info, _fits, free = solid(mesh, network(wave, *mesh))
    assert handle is not None
    assert not free
    assert info["followed"]["used"] is taken
    if not taken:
        assert "from the mesh, not" in info["followed"]["refused"]


def test_the_report_of_a_solid_that_came_back_with_its_gap(monkeypatch):
    """Giving up region 0 for its gap gives no solid: the first one is delivered, and the notes say
    to which attempt they belong."""
    mesh, real, made = block(), RR.arrangement_solid, []

    def once(*a, **k):
        made.append(1)
        if len(made) > 1:
            raise ValueError("not this one")
        return real(*a, **k)

    monkeypatch.setattr(RR, "strays", lambda *_a, **_k: [])  # no correction to the edges
    monkeypatch.setattr(RR, "arrangement_solid", once)
    handle, info, fits, free = solid(mesh, network(0.19, *mesh))
    assert handle is not None
    assert 0 in fits
    assert not free
    assert info["edge_gap_mm"] > 2.0 * TAU
    assert info["attempt"] == 0
    assert "not this one" in info["ended_with"]
    stages = {s.name: s for s in assembly_stages(info, target_mm=2.0 * TAU)}
    assert [(f.entity, f.kind) for f in stages["faces"].open()] == [("R0", Kind.FITTING)]
    assert "not this one" in stages["solid"].open()[0].detail


def test_what_strays_is_told_by_the_bounds():
    mesh = block()
    fits = network(0.04, *mesh)
    handle, _, _, _ = checked_solid(*mesh, network(0.0, *mesh), [], fit_tol_mm=TAU, sew_tol_mm=1e-3)
    uses = gaps(handle)
    assert strays(handle, uses, *mesh, fits, TAU) == []  # its faces hold their edges
    new, notes = follow(handle, uses, *mesh, fits, tol_mm=TAU)
    assert new is fits
    assert notes == []


def test_the_edges_of_a_shape_as_numbers():
    mesh = block()
    handle, _, _, _ = solid(mesh, network(0.0, *mesh))
    edges = shape_edges(handle)
    assert len(edges) == len(handle.index.edges) == 12
    from reshape.kernel import vertex_positions

    corner = vertex_positions(handle)
    for e in edges.values():
        assert len(e.faces) == 2
        ends = e.evaluate([e.a, e.b])
        assert ends == pytest.approx(corner[[e.v0, e.v1]], abs=1e-6)
