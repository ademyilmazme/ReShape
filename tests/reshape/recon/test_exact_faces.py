"""Exact faces on a mesh whose vertices are only as near them as the part's edges are, and what
later passes may do with an exact face (report 39)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from scipy.spatial import cKDTree

from reshape.kernel import ShapeHandle, analyzer_report, tessellate, vertex_positions
from reshape.mesh.stl import read_stl
from reshape.recon import exactsplit, workclock
from reshape.recon.exactsplit import LEVELS, LOOSE, _Search, exact_faces
from reshape.recon.fits import fit_type, residuals
from reshape.recon.meshctx import MeshCtx, on_two_lines
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.reconstruct import checked_solid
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


def _rounded_bar(off: float, seed: int = 4):
    """A bar with one edge rounded (radius 3, 12 steps); the fillet's vertices ``off`` mm away."""
    a = np.radians(np.linspace(0.0, 90.0, 13))
    r = 3.0 + off * np.r_[0.0, np.random.default_rng(seed).uniform(-1.0, 1.0, 11), 0.0]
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


@pytest.mark.parametrize("seed", [11, 13, 28])
def test_two_lines_of_a_fillet_that_are_exact_make_no_plane_of_it(seed):
    V, T, face = _rounded_bar(1e-4, seed)
    faces, _left, _band = _exact(V, T)
    for tris, kind, fit in faces:
        off = np.abs(residuals(kind, fit.params, V[np.unique(T[tris])])).max()
        assert off <= max(fit.max_resid, 1e-12)  # (what it says of all of its vertices)
        assert off <= LOOSE * TAU
        assert (kind == "plane") == (face[tris[0]] != 1)


def test_an_exact_fillet_is_found_at_the_fine_band_as_before():
    V, T, face = _rounded_bar(0.0)
    faces, left, band = _exact(V, T)
    assert not len(left)
    assert np.allclose(band, LEVELS[0] * TAU)
    assert sorted(k for _t, k, _f in faces) == ["cylinder"] + ["plane"] * 6


def test_the_slivers_of_a_plane_are_on_it():
    """At its rim, a thousandth of a millimetre wide: the rounding of the corners turns them by half
    a degree, no planar facet has them, and they were left over, or hung on the face beside."""
    V, T, _face = _rounded_bar(0.0)
    end = np.flatnonzero((np.abs(V[T][:, :, 1]) < 1e-9).all(axis=1))
    k = next(int(t) for t in end if np.ptp(V[T[t]], axis=0).max() > 5.0)
    a, b, c = V[T[k]]
    e = (b - a) / np.linalg.norm(b - a)
    way = (c - a) - ((c - a) @ e) * e
    p = 0.5 * (a + b) + 1e-3 * way / np.linalg.norm(way) + [0.0, 8e-6, 0.0]
    i, n = T[k], len(V)
    V = np.vstack([V, p])
    T = np.vstack([np.delete(T, k, axis=0), [[i[0], i[1], n], [i[1], i[2], n], [i[2], i[0], n]]])
    assert MeshCtx(build_edge_table(V, T), 0.05).facet_ids(np.arange(len(T)))[-3] not in (
        MeshCtx(build_edge_table(V, T), 0.05).facet_ids(np.arange(len(T)))[:-3])  # fmt: skip
    faces, left, band = _exact(V, T)
    assert not len(left)
    assert np.isfinite(band).all()
    whole = [tris for tris, kind, _f in faces if len(T) - 3 in tris and kind == "plane"]
    assert len(whole) == 1
    assert len(whole[0]) == len(end) + 2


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


def _pin(flat: float, r: float, n: int = 24, rows: int = 6):
    """A round pin (radius ``flat + r``, 10 mm long) whose upper end is rounded with radius ``r``
    round a flat disc of radius ``flat``; per triangle: 0 bottom, 1 side, 2 rounding, 3 disc."""
    b = np.linspace(0.0, 0.5 * np.pi, rows + 1)
    return _turned_pin([(flat + r * np.cos(t), 10.0 + r * np.sin(t)) for t in b], n)


def _turned_pin(end, n: int):
    """A pin whose upper end has the circles ``(radius, z)`` of ``end`` from its rim to the disc."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rings = [(end[0][0], 0.0), *end]
    V = [[rho * np.cos(t), rho * np.sin(t), z] for rho, z in rings for t in a]
    T, face = [], []
    for k in range(len(rings) - 1):
        for i in range(n):
            p, q = k * n + i, k * n + (i + 1) % n
            T += [[p, q, q + n], [p, q + n, p + n]]
            face += [min(k + 1, 2)] * 2
    top = (len(rings) - 1) * n
    for i in range(1, n - 1):
        T += [[0, i + 1, i], [top, top + i, top + i + 1]]
        face += [0, 3]
    return np.array(V), np.array(T), np.array(face)


def test_the_disc_at_the_end_of_a_pin_is_no_part_of_the_rounding():
    """Its circle and the next one are exactly on a sphere, and all circles on the torus."""
    V, T, face = _pin(0.5, 1.5)
    faces, left, _ = _exact(V, T)
    assert not len(left)
    assert sorted(kind for _t, kind, _f in faces) == ["cylinder", "plane", "plane", "torus"]
    for tris, _kind, _f in faces:
        k = face[tris[0]]
        assert np.array_equal(np.sort(tris), np.flatnonzero(face == k))


def test_a_facet_of_many_vertices_is_a_plane_whatever_goes_on_from_it():
    """A disc of 24 vertices that a freeform dome goes on from at a shallow angle: no curved face
    and no crease holds its rim, but no strip of a curved face has so many corners."""
    x = np.linspace(10.0, 3.0, 12)
    dome = [(r, 10.0 + 4.0 * (1.0 - (r / 10.0) ** 2.6) ** 0.4) for r in x]
    V, T, face = _turned_pin(dome, 24)
    slope = np.degrees(np.arctan2(dome[-1][1] - dome[-2][1], dome[-2][0] - dome[-1][0]))
    assert slope < 15.0
    faces, _left, _ = _exact(V, T)
    disc = [kind for tris, kind, _f in faces if np.isin(np.flatnonzero(face == 3), tris).all()]
    assert disc == ["plane"]


def test_no_later_pass_gives_the_disc_to_the_rounding_either():
    """Its vertices are exactly on the torus; closed over its axis, that is no face of it."""
    V, T, face = _pin(0.5, 1.5)
    reg = find_regions(V, T, fit_tol_mm=TAU, facet_cap_mm=0.05)
    disc = np.unique(reg.labels[face == 3])
    assert len(disc) == 1
    assert (reg.labels == disc[0]).sum() == (face == 3).sum()
    assert reg.fits[int(disc[0])][0] == "plane"
    assert reg.fits[int(reg.labels[face == 2][0])][0] == "torus"


@pytest.mark.slow
def test_noise_makes_no_flats():
    """Of the facets of a noisy cone a tenth lie in one plane with others by chance: they stay on
    the cone."""
    n, rows = 120, 4
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rings = [(40.0 - 2.5 * k, 2.0 * k) for k in range(rows + 1)]
    V = np.array([[r * np.cos(t), r * np.sin(t), z] for r, z in rings for t in a])
    T = []
    for k in range(rows):
        for i in range(n):
            p, q = k * n + i, k * n + (i + 1) % n
            T += [[p, q, q + n], [p, q + n, p + n]]
    side, top = len(T), rows * n
    for i in range(1, n - 1):
        T += [[0, i + 1, i], [top, top + i, top + i + 1]]
    V = V + 0.002 * np.random.default_rng(0).standard_normal(V.shape)
    reg = find_regions(V, np.array(T), fit_tol_mm=TAU, facet_cap_mm=0.05)
    on = np.unique(reg.labels[:side])
    assert len(on) == 1
    assert reg.fits[int(on[0])][0] == "cone"


def test_points_on_two_lines():
    x = np.linspace(0.0, 5.0, 6)
    a, b = np.column_stack([x, 0 * x, 0 * x]), np.column_stack([x, 0 * x + 1, 0 * x])
    slanted = np.column_stack([x, 1.0 + 0.3 * x, 0 * x])
    ring = np.radians(np.arange(5) * 72.0)
    for other in (b, slanted, a[:1] + [0, 1, 0]):
        both = np.vstack([a, other])
        for shift in range(3):  # whatever the first three points are
            assert on_two_lines(np.roll(both, shift, axis=0), 1e-6)
    assert on_two_lines(np.vstack([b[:2], a]), 1e-6)
    assert not on_two_lines(np.column_stack([np.cos(ring), np.sin(ring), 0 * ring]), 1e-6)
    assert not on_two_lines(np.vstack([a, b, [[2.0, 0.5, 0.0]]]), 1e-6)


@pytest.mark.parametrize(("centre", "kind"), [(0.0, "sphere"), (6.0, "torus")])
def test_the_row_of_a_sphere_is_a_sphere_with_its_neighbours(centre, kind):
    """The row on both sides of the equator, of a sphere as of a torus, is exactly a cylinder. With
    its next rows it was tried as a torus only, which held those of a sphere with a major radius
    of 0, and has no face (ABC 2556)."""
    a, u = np.radians(np.arange(-37.5, 38.0, 15.0)), np.radians(np.arange(0.0, 360.0, 15.0))
    n = len(u)
    V = np.array([[(centre + 5.0 * np.cos(b)) * np.cos(t), (centre + 5.0 * np.cos(b)) * np.sin(t),
                   5.0 * np.sin(b)] for b in a for t in u])  # fmt: skip
    T = np.array([t for k in range(5) for i in range(n) for t in (
        [k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n],
        [k * n + i, (k + 1) * n + (i + 1) % n, (k + 1) * n + i])])  # fmt: skip
    table = build_edge_table(V, T)
    params = SegParams(tau_mm=TAU, facet_cap_mm=0.05)
    s = _Search(MeshCtx(table, 0.05), table, np.arange(len(T)), params)
    fine = dataclasses.replace(params, tau_mm=LEVELS[0] * TAU)
    row = np.arange(2 * 2 * n, 3 * 2 * n)
    _, P, FN, TC, VN = s.ctx.region_data(row)
    cylinder = fit_type("cylinder", P, FN, TC, VN)
    assert cylinder.max_resid < 1e-9
    wide, fit = s.torus_of_row(row, cylinder, fine)
    assert len(wide) == 3 * len(row)
    assert fit.kind == kind
    assert abs(fit.params["R"] - (centre or 5.0)) < 1e-6


def _box(radii: tuple[float, float, float], angle: float, path: Path):
    """A box with all its edges rounded, with one radius per direction, as an STL holds it:
    ``(vertices, triangles, face of each triangle)``."""
    box = BRepPrimAPI_MakeBox(30.0, 22.0, 14.0).Shape()
    mk, ex, seen = BRepFilletAPI_MakeFillet(box), TopExp_Explorer(box, TopAbs_EDGE), set()
    while ex.More():
        e = topods.Edge(ex.Current())
        ex.Next()
        c = BRepAdaptor_Curve(e)
        a, b = (np.array(c.Value(t).Coord()) for t in (c.FirstParameter(), c.LastParameter()))
        if tuple(np.round(a + b, 6)) not in seen:
            seen.add(tuple(np.round(a + b, 6)))
            mk.Add(radii[int(np.abs(b - a).argmax())], e)
    mesh = tessellate(ShapeHandle.from_shape(mk.Shape(), "box"), 0.05, angle)
    trimesh.Trimesh(mesh.vertices, mesh.triangles, process=False).export(path)
    stl = read_stl(path, 1.0)
    at = cKDTree(mesh.vertices[mesh.triangles].mean(axis=1))
    of = np.asarray(mesh.face_index)[at.query(stl.vertices[stl.triangles].mean(axis=1))[1]]
    return stl.vertices, stl.triangles, of


@pytest.mark.parametrize("angle", [0.1, 0.35])
def test_the_faces_of_a_box_with_rounded_edges(angle, tmp_path):
    V, T, of = _box((3.0, 3.0, 3.0), angle, tmp_path / "box.stl")
    faces, left, _band = _exact(V, T)
    assert len(left) <= 8  # the triangle at the pole of a corner is a facet of its own
    kinds = [k for _t, k, _f in faces]
    assert [kinds.count(k) for k in ("plane", "cylinder", "sphere", "torus")] == [6, 12, 8, 0]
    for tris, _k, _f in faces:
        assert len(np.unique(of[tris])) == 1


@pytest.mark.slow
def test_a_box_with_edges_of_three_radii(tmp_path):
    """The corners are no spheres, and leave the cylinders beside them so slowly that some of
    their facets are on these as well. The cylinders were refused for them, the planes with them,
    and everything became two B-splines, 0.3 mm off the part. And where a plane, a cylinder and
    the B-spline of a corner are tangent, the three surfaces do not say where they meet: the
    corners slid along the contact by up to 0.1 mm, and the outlines crossed themselves."""
    V, T, of = _box((3.0, 2.0, 1.5), 0.35, tmp_path / "box.stl")
    r = find_regions(V, T, fit_tol_mm=TAU, facet_cap_mm=0.24)
    kinds = [r.fits[q][0] for q in np.unique(r.labels).tolist()]
    assert [kinds.count(k) for k in ("plane", "cylinder", "bspline")] == [6, 12, 8]
    for q in np.unique(r.labels).tolist():
        n = np.bincount(of[r.labels == q])
        assert n.sum() - n.max() <= 2
        assert n.max() >= (of == n.argmax()).sum() - 2
    solid, info, kept, free = checked_solid(V, T, r.labels, r.fits, r.free, fit_tol_mm=TAU,
                                            sew_tol_mm=0.01, facet_cap_mm=0.24)  # fmt: skip
    assert solid is not None
    assert not free
    assert len(solid.index.faces) == len(kept) == 26
    assert analyzer_report(solid).valid
    assert info["edge_gap_mm"] <= 0.25 * TAU
    # every corner of the solid is a point of the mesh, but for the width of a contact: so far
    # beside it a plane and the largest cylinder are still within 1e-4 mm of each other
    corner = vertex_positions(solid)
    assert cKDTree(V).query(corner)[0].max() < np.sqrt(2.0 * 3.0 * 1e-4)


@pytest.mark.parametrize("degrees", [0.1, 0.25, 0.5, 2.0])
def test_a_slightly_conical_face_is_a_cone(degrees):
    """A torus with a tube of 91 m to 4.5 km holds a few of its facets as well."""
    top = 15.2 - 9.8 * np.tan(np.radians(degrees))
    m = tessellate(ShapeHandle.from_shape(BRepPrimAPI_MakeCone(15.2, top, 9.8).Shape(), "cone"),
                   0.1, 0.35)  # fmt: skip
    V, at = np.unique(np.asarray(m.vertices, np.float32), axis=0, return_inverse=True)
    r = find_regions(V.astype(float), at.ravel()[m.triangles], fit_tol_mm=TAU, facet_cap_mm=0.12)
    kinds = [r.fits[k][0] for k in np.unique(r.labels).tolist()]
    assert sorted(kinds) == ["cone", "plane", "plane"]
    beta = next(f["beta"] for kind, f in r.fits.values() if kind == "cone")
    assert np.degrees(abs(beta)) == pytest.approx(degrees, abs=1e-3)


def test_the_faces_of_a_rounded_box_are_found_in_a_large_mesh_as_well(tmp_path, monkeypatch):
    """All of it is one smooth patch, and its largest triangles are on no curved face."""
    V, T, of = _box((3.0, 3.0, 3.0), 0.2, tmp_path / "box.stl")
    small = {(kind, tris.tobytes()) for tris, kind, _f in _exact(V, T)[0]}
    monkeypatch.setattr(exactsplit, "LARGE_MESH", 100)
    faces, left, _band = _exact(V, T)
    assert {(kind, tris.tobytes()) for tris, kind, _f in faces} == small
    assert len({int(of[tris[0]]) for tris, _k, _f in faces}) == 26
    assert len(left) == 0


@pytest.mark.parametrize("large", [False, True])
def test_faces_smaller_than_their_seeds_do_not_keep_the_search_of_a_large_mesh_going(
        monkeypatch, large):  # fmt: skip
    """In the free-form skin of a blade every tenth seed found a slice of some facets: 200 of
    them on 3000 of its 1.8 million triangles, in six minutes."""
    a = np.radians(np.arange(0.0, 360.0, 1.0))
    V, T, _seg = _prism(np.column_stack([10.0 * np.cos(a), 6.0 * np.sin(a)]), 2, 30.0)
    table = build_edge_table(V, T)
    monkeypatch.setattr(exactsplit, "LARGE_MESH", 100 if large else 10**6)
    s = _Search(MeshCtx(table, 0.05), table, np.arange(len(T)),
                SegParams(tau_mm=TAU, facet_cap_mm=0.05))  # fmt: skip
    seeds = []
    s.curved = lambda seed, *_a: (seeds.append(seed) or np.array([seed]),
                                  SimpleNamespace(kind="cylinder"))  # fmt: skip
    s.settle = lambda _tau: None
    s.curved_faces(LEVELS[0] * TAU, 4, 4, np.random.default_rng(0), np.inf)
    n = len(np.unique(s.facet))
    assert n > 300
    if large:
        assert len(seeds) <= exactsplit.IDLE_ROUNDS * exactsplit.SEEDS
    else:
        assert len(seeds) == n
