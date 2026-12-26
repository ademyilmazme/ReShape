"""Coordinated network changes (report 36, priorities 2 and 7): a sliver across two faces goes
to the faces that hold it; a face of its own does not."""

from __future__ import annotations

import numpy as np

from reshape.recon import repair
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.reconstruct import failure_class
from reshape.recon.repair import Repair, dissolve

FLOOR = ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0})
WALL = ("plane", {"n": np.array([1.0, 0, 0]), "d": 0.0})
TAU = 0.05


def _corner(chamfer: float):
    """A floor and a wall meeting along y, 8 x 6 cells, with a chamfer between them."""
    x = np.r_[np.linspace(8.0, 2.0, 4), chamfer, 0.0, np.zeros(4)]
    z = np.r_[np.zeros(4), 0.0, chamfer, np.linspace(2.0, 8.0, 4)]
    ys = np.linspace(0.0, 6.0, 7)
    V = np.array([(a, y, b) for a, b in zip(x, z, strict=True) for y in ys])
    T, n = [], len(ys)
    for i in range(len(x) - 1):
        for j in range(n - 1):
            a, b = i * n + j, (i + 1) * n + j
            T += [(a, b, b + 1), (a, b + 1, a + 1)]
    T = np.array(T)
    return V, T, np.arange(len(T)) // (2 * (n - 1)), build_edge_table(V, T).tri


def test_a_sliver_across_an_edge_goes_to_the_two_faces_that_hold_it():
    V, T, row, pairs = _corner(0.02)  # floor rows 0-3, the 0.02 mm chamfer row 4, wall rows 5-8
    labels = np.where(row < 3, 0, np.where(row > 5, 1, 2))  # region 2: rows 3 to 5
    out = dissolve(V, T, pairs, labels, {0: FLOOR, 1: WALL}, 2, TAU, 0.01)
    assert out is not None
    assert set(np.unique(out)) == {0, 1}
    assert (out[row == 3] == 0).all()
    assert (out[row == 5] == 1).all()


def test_a_face_its_neighbours_do_not_hold_stays_whole():
    V, T, row, pairs = _corner(0.5)  # a genuine 0.5 mm chamfer
    labels = np.where(row < 4, 0, np.where(row > 4, 1, 2))
    assert dissolve(V, T, pairs, labels, {0: FLOOR, 1: WALL}, 2, TAU, 0.01) is None
    # nor into a region that may not grow
    labels = np.where(row < 3, 0, np.where(row > 4, 1, 2))
    assert dissolve(V, T, pairs, labels, {1: WALL}, 2, TAU, 0.01) is None


def test_a_failure_is_incompatible_only_when_proven():
    assert failure_class("KernelError: Standard_Failure") == "numerical"
    assert failure_class("face of region 3: area is not the region's") == "unresolved"
    assert failure_class("KernelError: Standard_Failure", proven=True) == "incompatible"
    for reason, name in (("its edge ref:E1 lies 0.162 mm from its surface", "off_edges"),
                         ("its face lies 0.874 mm from the mesh (at most 0.563 mm)", "off_mesh"),
                         ("the solid does not reach 3 of its triangles", "off_mesh"),
                         ("realization: F3: not on its curve", "realization"),
                         ("its face cannot be tessellated", "numerical")):  # fmt: skip
        assert failure_class(reason) == name


def test_small_planar_faces_at_45_degrees_are_faces_and_the_quads_of_an_arc_are_not():
    from reshape.recon.meshctx import MeshCtx
    from reshape.recon.segment import SegParams, planar_faces

    def strip(turns_deg):
        """Quads 4 wide and 10 long, each turned from the last."""
        a = np.radians(np.cumsum([0.0, *turns_deg]))
        x, z = np.r_[0.0, np.cumsum(4.0 * np.cos(a))], np.r_[0.0, np.cumsum(4.0 * np.sin(a))]
        V = np.array([(p, y, q) for p, q in zip(x, z, strict=True) for y in (0.0, 10.0)])
        T = np.array([t for i in range(len(a)) for t in
                      ((2 * i, 2 * i + 2, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 1))])  # fmt: skip
        table = build_edge_table(V, T)
        return MeshCtx(table, 0.01), table, np.arange(len(T))

    faces = planar_faces(*strip([45.0, 45.0]), SegParams(tau_mm=TAU))
    assert [len(f[0]) for f in faces] == [2, 2, 2]
    assert {f[1] for f in faces} == {"plane"}
    assert planar_faces(*strip([15.0] * 5), SegParams(tau_mm=TAU)) is None


def _extrusion(xy, ys=(0.0, 10.0)):
    """The facets of a profile ``xy`` extruded along y, with vertices at ``ys``."""
    n = len(ys)
    V = np.array([(p, y, q) for p, q in xy for y in ys])
    T = [t for i in range(len(xy) - 1) for j in range(n - 1)
         for a, b in [(i * n + j, (i + 1) * n + j)] for t in ((a, b, b + 1), (a, b + 1, a + 1))]
    return V, np.array(T)


def _exact(V, T):
    from reshape.recon import workclock
    from reshape.recon.exactsplit import exact_faces
    from reshape.recon.meshctx import MeshCtx
    from reshape.recon.segment import SegParams

    table = build_edge_table(V, T)
    faces, left, _band = exact_faces(MeshCtx(table, 0.05), table, np.arange(len(T)),
                                     SegParams(tau_mm=TAU), workclock.now() + 3000.0)  # fmt: skip
    return faces, left


def test_a_chain_of_tangent_planes_and_arcs_is_its_faces():
    # plane, quarter arc of radius 3, plane, quarter arc back, plane: all tangent
    a = np.linspace(0.0, 0.5 * np.pi, 8)
    arc1 = np.column_stack([10.0 + 3.0 * np.sin(a), 3.0 - 3.0 * np.cos(a)])
    arc2 = np.column_stack([16.0 - 3.0 * np.cos(a), 9.0 + 3.0 * np.sin(a)])
    xy = np.concatenate([[[0.0, 0.0]], arc1, arc2, [[26.0, 12.0]]])
    parts, left = _exact(*_extrusion(xy))
    assert not len(left)
    kinds = [k for _r, k, _f in parts]
    assert sorted(kinds) == ["cylinder", "cylinder", "plane", "plane", "plane"]
    assert all(abs(f.params["R"] - 3.0) < 1e-6 for _r, k, f in parts if k == "cylinder")


def test_an_extruded_wave_is_not_cut_into_cylinders():
    x = np.linspace(0.0, 40.0, 60)
    xy = np.column_stack([x, 3.0 * np.sin(0.31 * x) + 1.2 * np.sin(0.17 * x + 1.0)])
    faces, left = _exact(*_extrusion(xy))
    assert faces == []
    # nor, meshed finely along its length, into the planes of its strips
    faces, left = _exact(*_extrusion(xy, np.linspace(0.0, 10.0, 6)))
    assert faces == []


def test_the_quadric_test_passes_the_quadrics_and_refuses_a_wave_and_a_torus():
    from reshape.recon.exactsplit import on_quadric

    rng = np.random.default_rng(0)
    u, v = rng.uniform(0.0, 0.8, (2, 20))
    sphere = 3.0 * np.column_stack([np.cos(u) * np.cos(v), np.cos(u) * np.sin(v), np.sin(u)])
    cone = np.column_stack([(2 + v) * np.cos(u), (2 + v) * np.sin(u), 1.7 * v])
    wave = np.column_stack([4 * u, 5 * v, np.sin(2.0 * u) + 0.3 * u**3])
    torus = np.column_stack([(4 + np.cos(v)) * np.cos(u), (4 + np.cos(v)) * np.sin(u), np.sin(v)])
    assert on_quadric(sphere, 1e-6)
    assert on_quadric(cone, 1e-6)
    assert not on_quadric(wave, 1e-4)
    assert not on_quadric(torus, 1e-5)


def test_a_set_of_triangles_without_a_surface_is_not_tried_twice(monkeypatch):
    changes, tried = Repair(None, None, TAU, None), []
    monkeypatch.setattr(changes, "_refit", lambda tris, tube: tried.append((len(tris), tube)))
    labels = np.repeat([0, 1], [60, 20])
    for _again in range(2):
        assert changes.refit(labels, 0) is None
    assert tried == [(60, False)]
    for _again in range(2):  # (closed round, it may have one)
        assert changes.surface(labels, 0) is None
    assert changes.refit(labels, 0) is None
    assert tried == [(60, False), (60, True)]
    labels[0] = 1  # what is taken out may be what was in the way
    changes.refit(labels, 0)
    labels[[0, 60]] = 0
    changes.refit(labels, 0)
    assert tried[2:] == [(59, False), (61, False)]


def test_the_surface_of_a_wall_is_not_fitted_again_for_a_neighbour(monkeypatch):
    changes, asked = Repair(None, None, TAU, None), []
    labels = np.repeat([0, 1, 2], [3, 9, 9])
    fits = {0: FLOOR, 1: ("bspline", {}), 2: ("cylinder", {})}
    monkeypatch.setattr(repair, "WALL", 8)
    monkeypatch.setattr(repair, "undetermined", lambda *_a: {1: 5.0, 2: 3.0})
    monkeypatch.setattr(changes, "refit", lambda new, r: asked.append(np.bincount(new).tolist()))
    assert changes.merge(None, None, labels, fits, 0, {1, 2}) is None
    assert asked == [[12, 9]]  # (with the cylinder, as large as it is)
    assert changes.merge(None, None, labels, fits, 1, {0, 2}) is None
    assert len(asked) == 1
    assert changes.surface(labels, 1) is None  # (nor is one looked for that its group had not)
    assert len(asked) == 1
