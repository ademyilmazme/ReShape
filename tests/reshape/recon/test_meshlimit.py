"""Estimated chord error of a mesh (``recon.meshlimit``, report 38) on shapes whose true error is
known in closed form."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from reshape.recon.edges import INTERIOR, SHARP
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.meshlimit import evident, mesh_limit


def _cylinder(n: int, radius: float = 10.0, height: float = 30.0):
    """A closed cylinder of ``n`` strips; region 0 is the side, 1 and 2 the caps."""
    a = 2 * np.pi * np.arange(n) / n
    ring = np.column_stack([radius * np.cos(a), radius * np.sin(a)])
    low, high = np.column_stack([ring, np.zeros(n)]), np.column_stack([ring, np.full(n, height)])
    V = np.vstack([low, high, [[0, 0, 0], [0, 0, height]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    side = np.vstack([np.column_stack([i, j, j + n]), np.column_stack([i, j + n, i + n])])
    low = np.column_stack([j, i, np.full(n, 2 * n)])
    top = np.column_stack([i + n, j + n, np.full(n, 2 * n + 1)])
    return V, np.vstack([side, low, top]), np.repeat([0, 1, 2], [2 * n, n, n])


def _limit(V, T, labels, fits=None, sharp_deg: float = 60.0, **kw):
    table = build_edge_table(V, T)
    edge = np.where(np.degrees(table.alpha) >= sharp_deg, SHARP, INTERIOR)
    return mesh_limit(table, edge, labels, fits or {}, 0.05, **kw)


@pytest.mark.parametrize("n", [8, 12, 24, 48])
def test_a_cylinder_without_a_fit_has_the_sagitta_of_its_strips(n):
    V, T, labels = _cylinder(n)
    e = _limit(V, T, labels).facet_mm
    sagitta = 10.0 * (1 - np.cos(np.pi / n))
    assert e[labels == 0].max() == pytest.approx(sagitta, rel=0.08)
    # a flat cap ends on the chords of the rim, never farther off than those
    assert e[labels > 0].max() <= 1.1 * sagitta


@pytest.mark.parametrize("subdivisions", [2, 3])
def test_a_sphere_without_a_fit(subdivisions):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=10.0)
    V, T = np.asarray(m.vertices), np.asarray(m.faces)
    true = 10.0 - np.linalg.norm(V[T].mean(axis=1), axis=1).min()
    e = _limit(V, T, np.zeros(len(T), int)).facet_mm
    assert e.max() == pytest.approx(true, rel=0.15)


@pytest.mark.parametrize(("n", "vouched"), [(12, False), (20, False), (24, True), (48, True)])
def test_a_fitted_cylinder_gives_the_error_exactly_and_is_evident(n, vouched):
    """Not from strips that turn by more than 15 degrees: a bar of 12 sides has the same mesh, and
    is as far from the cylinder as the strips are."""
    V, T, labels = _cylinder(n)
    fits = {0: ("cylinder", {"a": np.array([0.0, 0, 1]), "p0": np.zeros(3), "R": 10.0})}
    out = _limit(V, T, labels, fits)
    assert (out.evident[labels == 0] == vouched).all()
    assert not out.evident[labels > 0].any()
    assert out.facet_mm.max() == pytest.approx(10.0 * (1 - np.cos(np.pi / n)), rel=1e-6)


def test_noise_is_not_read_as_curvature():
    V, T, labels = _cylinder(96)
    rng = np.random.default_rng(1)
    clean = _limit(V, T, labels).facet_mm.max()
    noisy = _limit(V + rng.normal(scale=1e-3, size=V.shape), T, labels).facet_mm.max()
    assert noisy < clean + 0.05


@pytest.mark.parametrize("sides", [4, 6])
def test_flat_faces_between_creases_have_no_chord_error(sides):
    """A square bar and a hexagonal one (its 60 degree edges are creases), turned in space."""
    V, T, _ = _cylinder(sides)
    q = trimesh.transformations.random_rotation_matrix(rand=np.array([0.3, 0.6, 0.1]))[:3, :3]
    assert _limit(V @ q.T, T, np.arange(len(T))).facet_mm.max() < 1e-6


def test_a_confirmed_crease_bounds_the_curved_side():
    """An octagonal bar: with its edges confirmed as creases it is flat, else a cylinder."""
    V, T, _ = _cylinder(8)
    labels = np.concatenate([np.tile(np.arange(8), 2), np.full(8, 8), np.full(8, 9)])
    assert _limit(V, T, labels, sharp_deg=40.0).facet_mm.max() < 1e-6
    assert _limit(V, T, labels).facet_mm.max() > 0.5


def test_few_vertices_do_not_vouch_for_a_surface():
    n = {"n": np.array([0.0, 0, 1]), "d": 0.0}
    quad = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    assert not evident("plane", n, quad, 0.05)
    more = np.vstack([quad, [[2.0, 0, 0], [2, 1, 0]]])
    assert evident("plane", n, more, 0.05)
    # within the tolerance only: more vertices are asked for, in a closed solid as well
    off = more + np.array([0, 0, 0.03])
    assert not evident("plane", n, off, 0.05)
    assert evident("plane", n, np.vstack([off, off + [5.0, 0, 0]]), 0.05)
    assert not evident("bspline", {}, more, 0.05)


def _strips(n: int):
    """A bar of ``n`` flat sides, each a region with its plane; the caps too."""
    V, T, _ = _cylinder(n)
    labels = np.concatenate([np.tile(np.arange(n), 2), np.full(n, n), np.full(n, n + 1)])
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    fits = {k: ("plane", {"n": np.array([np.cos(a[k]), np.sin(a[k]), 0.0]),
                          "d": 10.0 * np.cos(np.pi / n)}) for k in range(n)}  # fmt: skip
    fits[n] = ("plane", {"n": np.array([0, 0, -1.0]), "d": 0.0})
    fits[n + 1] = ("plane", {"n": np.array([0, 0, 1.0]), "d": 30.0})
    return V, T, labels, fits


def test_flat_strips_around_an_axis_are_not_taken_for_flat_faces():
    """A solid of 16 planes fits a mesh of 16 strips exactly; so does a cylinder."""
    V, T, labels, fits = _strips(16)
    for closed in (False, True):
        out = _limit(V, T, labels, fits, closed=closed)
        assert out.facet_mm.max() == pytest.approx(10.0 * (1 - np.cos(np.pi / 16)), rel=0.08)
    # confirmed creases between them: the sides of a bar
    assert _limit(V, T, labels, fits, sharp_deg=20.0, closed=True).facet_mm.max() < 1e-6


def test_a_chamfer_of_a_closed_solid_is_a_flat_face():
    """One 45 degree strip between two sides: its four vertices are no evidence of a curved
    face, where the solid of the planes closes."""
    p = np.array([[0.0, 0], [20, 0], [20, 7], [17, 10], [0, 10]])
    m = trimesh.convex.convex_hull(np.vstack([np.insert(p, 2, z, axis=1) for z in (0.0, 5.0)]))
    V, T = np.asarray(m.vertices), np.asarray(m.faces)
    n = np.round(m.face_normals, 6)
    planes, labels = np.unique(n, axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    d = [float((V[T[labels == k][0, 0]] * planes[k]).sum()) for k in range(len(planes))]
    fits = {k: ("plane", {"n": q, "d": d[k]}) for k, q in enumerate(planes)}
    assert _limit(V, T, labels, fits, closed=True).facet_mm.max() < 1e-5
    assert _limit(V, T, labels, fits).facet_mm.max() > 0.1  # alone it might be a fillet


def test_the_summary_counts_the_area_above_the_target():
    V, T, labels = _cylinder(12)
    out = _limit(V, T, labels)
    s = out.summary(0.1, {"standard": 0.05, "coarse": 0.1, "loose": 10.0})
    side = out.area[labels == 0].sum() / out.area.sum()
    assert s["area_share_above_target"] >= side - 1e-9
    assert s["tiers_exceeded"] == ["coarse", "standard"]
    none = out.summary(0.1, {}, np.zeros(len(T), bool))
    assert none["max_mm"] == 0.0
    assert none["facets"] == 0
