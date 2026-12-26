"""Regions that are no faces of the part are sorted out on a mesh exact enough to tell."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from reshape.recon import fits as F
from reshape.recon.freeform import fit_freeform
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.sortout import _flat, _Mesh, one_piece, sort_out

TAU, ROWS, DEPTH = 0.05, 4, 6.0


def _swept(profile: np.ndarray, noise: float = 0.0):
    """A profile ``(n, 2)`` in the xz plane swept along y, two triangles per segment and row."""
    n = len(profile)
    V = np.array([[x, b, z] for b in np.linspace(0.0, DEPTH, ROWS) for x, z in profile])
    V += noise * np.random.default_rng(3).standard_normal(V.shape)
    T, seg = [], []
    for j in range(ROWS - 1):
        for i in range(n - 1):
            a, b = j * n + i, j * n + i + 1
            T += [[a, b, b + n], [a, b + n, a + n]]
            seg += [i, i]
    return V, np.array(T), np.array(seg)


def _fit(kind: str, V, T, tris) -> tuple[str, dict]:
    t = V[T[tris]]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, T[tris][:, k], fn)
    at = np.unique(T[tris])
    unit = [n / np.linalg.norm(n, axis=1)[:, None] for n in (fn, vn[at])]
    f = F.fit_type(kind, V[at], unit[0], t.mean(axis=1), unit[1])
    assert f is not None
    return kind, f.params


def _run(V, T, labels, fits, join=lambda _labels, _r: None):
    table = build_edge_table(V, T)
    sharp = np.zeros(len(table.edges), bool)
    return sort_out(V, T, table, sharp, labels, fits, tau_mm=TAU, cap_mm=0.05, sew_mm=0.01,
                    join=join)  # fmt: skip


# plane z = 2, a quarter circle of radius 2 in 6 steps, plane x = 2
ANGLE = np.radians(90.0 - 15.0 * np.arange(7))
ARC = 2.0 * np.column_stack([np.cos(ANGLE), np.sin(ANGLE)])
ROUNDED = np.vstack([[[-6.0, 2.0], [-3.0, 2.0]], ARC, [[2.0, -3.0], [2.0, -6.0]]])
TRUE = np.array([0, 0, 1, 1, 1, 1, 1, 1, 2, 2])  # face per segment


def test_a_region_across_two_faces_is_taken_apart():
    V, T, seg = _swept(ROUNDED)
    mixed = np.array([0, 0, 1, 1, 1, 1, 3, 3, 3, 2])  # the end of the fillet and a strip of a plane
    labels = mixed[seg]
    kinds = {0: "plane", 1: "cylinder", 2: "plane", 3: "cylinder"}
    fits = {r: _fit(k, V, T, labels == r) for r, k in kinds.items()}
    P = V[np.unique(T[labels == 3])]
    assert 1e-3 < np.abs(F.residuals(*fits[3], P)).max()
    got, out, info = _run(V, T, labels, fits)
    assert info["unsound"] == 1
    assert info["triangles_given"] == int((labels == 3).sum())
    assert np.array_equal(got, TRUE[seg])
    assert sorted(out) == [0, 1, 2]
    assert out[1] is fits[1]  # a sound surface does not change


@pytest.mark.parametrize("beside", ["bspline", "plane"])
@pytest.mark.parametrize(("off", "goes"), [(0.0, True), (0.01, False)])
def test_a_stray_goes_to_the_surface_next_to_it(beside, off, goes):
    """Four triangles of the face behind an edge of 40 degrees, in the region in front of it. Its
    surface is up to 0.026 mm off them, within the tolerance, and so its border made a hook."""
    x, s = np.linspace(-6.0, 0.0, 13), np.array([0.02, 0.04, 0.06, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    slope = np.radians(40.0)
    bent = 0.03 * s**2 if beside == "bspline" else 0.0
    V, T, seg = _swept(np.vstack([np.column_stack([x, 0.1 * np.sin(0.8 * x)]),
                                  np.column_stack([s * np.cos(slope), s * np.sin(slope) + bent])]))
    true = (seg >= 12).astype(int)
    fits = {}
    for r in (0, 1):
        tris = T[true == r]
        at, local = np.unique(tris, return_inverse=True)
        surface = fit_freeform(V[at], local.reshape(-1, 3), 1e-3).surface
        fits[r] = ("bspline", {"surface": surface})
    if beside == "plane":
        fits[1] = _fit("plane", V, T, true == 1)
    # the other face is a little beside its surface
    V[np.unique(T[true == 1])] += off * np.array([-np.sin(slope), 0.0, np.cos(slope)])
    labels = true.copy()
    middle = np.arange(len(T)) // (2 * (seg.max() + 1)) == 1  # the second of three rows
    labels[middle & ((seg == 12) | (seg == 13))] = 0
    got, _out, info = _run(V, T, labels, fits)
    assert info["strays"] == (4 if goes else 0)
    assert np.array_equal(got, true if goes else labels)


def test_what_no_neighbour_holds_is_a_face_of_its_own():
    V, T, seg = _swept(ROUNDED)
    mixed = np.array([0, 0, 1, 1, 1, 1, 1, 1, 3, 3])
    mixed[7] = 3  # a strip of the fillet and all of the second plane
    labels = mixed[seg]
    fits = {0: _fit("plane", V, T, labels == 0), 1: _fit("cylinder", V, T, labels == 1),
            3: _fit("plane", V, T, labels == 3)}  # fmt: skip
    got, out, info = _run(V, T, labels, fits)
    assert (info["triangles_given"], info["exact_faces"]) == (2 * (ROWS - 1), 1)
    assert np.array_equal(got == 1, TRUE[seg] == 1)
    r = int(got[seg == 9][0])
    assert np.array_equal(got == r, TRUE[seg] == 2)
    assert out[r][0] == "plane"
    assert np.abs(F.residuals(*out[r], V[np.unique(T[got == r])])).max() < 1e-9


def test_stand_ins_for_one_freeform_face_are_joined_and_only_when_one_surface_holds_them():
    x = np.linspace(0.0, 6.0, 13)
    wave = np.column_stack([x, 0.15 * np.sin(1.1 * x)])
    V, T, seg = _swept(np.vstack([wave, [[6.0, -4.0], [6.0, -7.0], [6.0, -10.0]]]))
    face = np.array([0] * 4 + [1] * 4 + [2] * 4 + [3] * 3)
    labels = face[seg]
    fits = {r: _fit("cylinder", V, T, labels == r) for r in range(3)}
    fits[3] = _fit("plane", V, T, labels == 3)
    asked = []

    def join(trial, r):
        asked.append(np.flatnonzero(trial == r))
        return "bspline", {"surface": SimpleNamespace(closed=True)}

    got, out, info = _run(V, T, labels, fits, join)
    assert info["unsound"] == 3
    assert len(asked) == 1
    assert np.array_equal(asked[0], np.flatnonzero(labels < 3))
    assert info["joined"] == [{"regions": 3, "triangles": int((labels < 3).sum())}]
    assert len(np.unique(got[labels < 3])) == 1
    assert out[int(got[0])][0] == "bspline"
    # refused: every region keeps the surface it had
    got, out, info = _run(V, T, labels, fits)
    assert np.array_equal(got, labels)
    assert all(out[r] is fits[r] for r in fits)


def test_a_mesh_whose_noise_hides_the_difference_is_left_alone():
    V, T, seg = _swept(ROUNDED, noise=0.01)
    labels = np.array([0, 0, 1, 1, 1, 1, 3, 3, 3, 2])[seg]
    kinds = {0: "plane", 1: "cylinder", 2: "plane", 3: "cylinder"}
    fits = {r: _fit(k, V, T, labels == r) for r, k in kinds.items()}
    got, out, _info = _run(V, T, labels, fits)
    assert np.array_equal(got, labels)
    assert all(out[r] is fits[r] for r in fits)


def test_a_region_cut_in_two_by_its_neighbours_gets_two_numbers():
    # a stand-in on both sides of a strip that lies on the sound plane below it
    x = np.array([-9.0, -6.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    z = np.array([0.0, 0.0, 0.0, 0.012, 0.0, 0.0, 0.0, 0.012, 0.0])
    V, T, seg = _swept(np.column_stack([x, z]))
    labels = np.array([0, 0, 1, 1, 1, 1, 1, 1])[seg]
    fits = {0: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": 0.0}),
            1: ("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": 0.004})}  # fmt: skip
    got, out, _info = _run(V, T, labels, fits)
    table = build_edge_table(V, T)
    for r in np.unique(got):
        tris = set(np.flatnonzero(got == r).tolist())
        todo, seen = [min(tris)], {min(tris)}
        while todo:
            t = todo.pop()
            for a, b in table.tri[(table.tri == t).any(axis=1)]:
                q = int(a + b - t)
                if q in tris and q not in seen:
                    seen.add(q)
                    todo.append(q)
        assert seen == tris, f"region {r} is in parts"
    assert set(np.unique(got).tolist()) == set(out)


def test_facets_of_a_tube_that_are_exactly_planes_join_it():
    # two triangles are a plane whatever they were cut from: too few to be a face beside it
    x = np.linspace(0.0, 6.0, 13)
    wave = np.column_stack([x, 0.15 * np.sin(1.1 * x)])
    V, T, seg = _swept(np.vstack([wave, [[6.0, -4.0], [6.0, -7.0], [6.0, -10.0]]]))
    V[:, 2] += 0.005 * V[:, 1] ** 2  # curved both ways: only single facets are planes
    labels = np.array([0] * 6 + [2] * 6 + [4] * 3)[seg]
    middle = np.arange(len(T)) // (2 * (seg.max() + 1)) == 1  # the second of three rows
    labels[middle & (seg == 5)], labels[middle & (seg == 6)] = 1, 3
    kinds = {0: "cylinder", 1: "plane", 2: "cylinder", 3: "plane", 4: "plane"}
    fits = {r: _fit(k, V, T, labels == r) for r, k in kinds.items()}
    asked = []

    def join(trial, r):
        asked.append(np.flatnonzero(trial == r))
        return "bspline", {"surface": SimpleNamespace(closed=True)}

    got, _out, info = _run(V, T, labels, fits, join)
    tube = np.flatnonzero(seg < 12)
    assert len(asked) == 1
    assert np.array_equal(asked[0], tube)
    assert info["joined"] == [{"regions": 4, "triangles": len(tube)}]
    assert len(np.unique(got[tube])) == 1
    # refused with them, the rest is tried without them; refused again, all stay as they were
    asked.clear()
    got, out, info = _run(V, T, labels, fits, lambda t, r: join(t, r) and None)
    assert [len(a) for a in asked] == [len(tube), len(tube) - 4]
    assert np.array_equal(got, labels)
    assert all(out[r] is fits[r] for r in fits)


def _pieces(V, T, labels, fits):
    table = build_edge_table(V, T)
    return one_piece(_Mesh(table, np.zeros(len(table.edges), bool), 0.05), labels, fits)


def test_a_region_is_one_piece_across_its_edges():
    """Two squares of one region that meet in a vertex are two regions on the same surface; what
    is left on both sides of them is in two pieces as well."""
    V, T, seg = _swept(np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]))
    row = np.arange(len(T)) // (2 * 3)
    labels = np.zeros(len(T), int)
    labels[(row == 0) & (seg == 0) | (row == 1) & (seg == 1)] = 1  # joined at a corner
    labels[(row == 2) & (seg == 2)] = 2
    plane = _fit("plane", V, T, labels == 0)
    out, fits = _pieces(V, T, labels, {0: plane, 1: plane})  # (no surface for region 2)
    assert set(np.unique(out).tolist()) == set(range(5))
    one, other = (np.unique(out[(row == k) & (seg == k)]).tolist() for k in (0, 1))
    assert len(one) == len(other) == 1
    assert one != other
    assert fits[one[0]] is fits[other[0]] is plane
    assert sorted(fits) == [0, 1, 3, 4]
    assert np.array_equal(out == 2, labels == 2)


def test_the_halves_of_a_wrapped_surface_are_not_parted():
    """They refer to each other by their numbers."""
    V, T, seg = _swept(np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]))
    labels = (seg == 1).astype(int)
    k, g = _fit("plane", V, T, labels == 0)
    half = (k, {**g, "split": {"u": 0.5, "twin": 1, "side": 1}})
    out, fits = _pieces(V, T, labels, {0: half, 1: (k, g)})
    assert np.array_equal(out, labels)
    assert fits[0] is half


@pytest.mark.parametrize(("height", "flat"), [(0.003, True), (0.008, False)])
def test_a_flat_side_with_the_first_row_of_a_rounding_is_a_plane(height, flat):
    # the flat 4 mm wide goes over into a rounding of radius 1, which rises by ``height`` here
    x = np.linspace(0.0, np.sqrt(2.0 * height), 9)
    profile = np.r_[[[y, 0.0] for y in np.linspace(-4.0, 0.0, 9)], np.c_[x, x**2 / 2.0][1:]]
    V, T, _seg = _swept(profile)
    labels = np.zeros(len(T), np.int64)
    fits = {0: ("bspline", {"surface": fit_freeform(V, T, 0.05).surface})}
    _labels, out, info = _run(V, T, labels, fits)
    assert info["flat"] == [0] * flat
    assert out[0][0] == ("plane" if flat else "bspline")
    if flat:  # the plane is that of the flat, however many vertices are in the rounding
        assert abs(out[0][1]["n"][2]) > 1.0 - 1e-9
        assert F.residuals(*out[0], V).max() < 1.05 * height


def test_a_sheet_folded_onto_itself_is_no_plane():
    # two sides 0.002 mm apart, joined round the edge: one plane holds the vertices, no face on it
    profile = np.array([[-4.0, 0.0], [-2.0, 0.0], [0.0, 0.0], [0.001, 0.001], [0.0, 0.002],
                        [-2.0, 0.002], [-4.0, 0.002]])  # fmt: skip
    V, T, _seg = _swept(profile)
    table = build_edge_table(V, T)
    fits = {0: ("bspline", {"surface": None})}
    assert _flat(_Mesh(table, np.zeros(len(table.edges), bool), None), {0: np.arange(len(T))},
                 fits, 0.05) == []  # fmt: skip
