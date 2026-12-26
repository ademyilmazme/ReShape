"""A refused solid is taken apart: only the regions that carry its defect are changed, and pieces
of one surface without a boundary between them become one (report 39, priority 3)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, build, tessellate
from reshape.kernel.buildface import lost_faces
from reshape.recon.blame import faces_of_regions, off_triangles, suspects
from reshape.recon.boundary import undetermined
from reshape.recon.edges import SHARP
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.repair import Repair

TAU = 0.05


def _box(z: float = 10.0) -> ShapeHandle:
    return ShapeHandle.from_shape(BRepPrimAPI_MakeBox(20.0, 15.0, z).Shape(), "test")


def _mesh(handle: ShapeHandle):
    m = tessellate(handle, 0.1)
    return m.vertices, m.triangles, m.face_index


def test_each_region_finds_the_face_built_for_it():
    box = _box()
    V, T, labels = _mesh(box)
    order = np.array([3, 0, 5, 1, 4, 2])  # regions numbered differently from the faces
    got = faces_of_regions(box, V, T, order[labels], sorted(order.tolist()))
    assert {int(order[k]): r for r, (k, _) in got.items()} == {r: r for r in range(6)}
    assert max(off for _, off in got.values()) < 1e-9


def test_only_the_face_away_from_the_mesh_is_blamed():
    V, T, labels = _mesh(_box(10.4))  # the solid's top lies 0.4 mm below the mesh's
    built = _box(10.0)
    top = int(labels[np.argmax(V[T][:, :, 2].min(axis=1))])
    bad = suspects(built, V, T, labels, list(range(6)), 0.2)
    assert list(bad) == [top]
    assert "from the mesh" in bad[top]
    assert suspects(built, V, T, labels, list(range(6)), 0.6) != bad  # within the bound: not it


def _face(*xy):
    p = BRepBuilderAPI_MakePolygon()
    for a, b in xy:
        p.Add(gp_Pnt(a, b, 0.0))
    p.Close()
    return BRepBuilderAPI_MakeFace(p.Wire()).Face()


def test_a_face_that_was_cut_in_two_is_named():
    a, b = _face((0, 0), (4, 0), (4, 4), (0, 4)), _face((4, 0), (9, 0), (9, 4), (4, 4))
    b1, b2 = _face((4, 0), (6, 0), (6, 4), (4, 4)), _face((6, 0), (9, 0), (9, 4), (6, 4))
    assert lost_faces([a, b], [b1, a, b2]) == [1]
    assert lost_faces([a, b], [b, a]) == []


def test_the_face_that_was_cut_is_named_and_no_other_of_like_size():
    a, b = _face((0, 0), (4, 0), (4, 4), (0, 4)), _face((4, 0), (8.1, 0), (8.1, 4), (4, 4))
    a1, a2 = _face((0, 0), (2, 0), (2, 4), (0, 4)), _face((2, 0), (4, 0), (4, 4), (2, 4))
    assert lost_faces([a, b], [a1, b, a2]) == [0]
    assert lost_faces([b, a], [a1, b, a2]) == [1]
    far = _face((90, 0), (94, 0), (94, 4), (90, 4))  # as large, but not where it was
    assert lost_faces([a, b], [far, b]) == [0]
    assert lost_faces([a, b], []) == [0, 1]


def test_an_edge_that_sewing_settles_blames_no_face(monkeypatch):
    """The faces are judged as they are in the sewn shell (the mesh is said to have two of them, so
    the solid is refused). Before it an edge is not known to agree with its trimming curves: that
    is what BRepCheck finds wrong with the face, and sewing makes the edge anew."""
    V, T, labels = _mesh(_box())
    fits, bad = {}, []
    for r in range(6):
        a, b, c = V[T[labels == r][0]]
        n = np.cross(b - a, c - a) / np.linalg.norm(np.cross(b - a, c - a))
        fits[r] = ("plane", {"n": n, "d": float(n @ a)})
    pick = build.pick_face

    def picked(*args, **kwargs):
        face = pick(*args, **kwargs)
        edge = topods.Edge(TopExp_Explorer(face, TopAbs_EDGE).Current())
        BRep_Builder().SameParameter(edge, False)
        bad.extend(lost_faces([face], [face]))
        return face

    monkeypatch.setattr(build, "pick_face", picked)
    monkeypatch.setattr(build, "mesh_shells", lambda _T: 2)
    solid, info = build.analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert solid is None
    assert info["failed_regions"] == {}
    assert len(bad) == 6  # as they were made


def _dome(n: int = 24, R: float = 60.0):
    """A square cap of a sphere, split into two regions along its middle."""
    g = np.linspace(-12.0, 12.0, n + 1)
    V = np.array([(x, y, np.sqrt(R * R - x * x - y * y)) for x in g for y in g])
    T = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            T += [(a, a + n + 1, a + n + 2), (a, a + n + 2, a + 1)]
    T = np.array(T)
    return V, T, (V[T].mean(axis=1)[:, 0] > 0).astype(int)


def _sphere(R: float, dz: float = 0.0):
    return ("sphere", {"c": np.array([0.0, 0.0, dz]), "R": R})


def test_two_fits_of_one_surface_have_no_determined_boundary_and_two_faces_have():
    V, T, labels = _dome()
    near = undetermined(V, T, labels, {0: _sphere(60.0), 1: _sphere(60.6, -0.6)}, 0, TAU)
    assert set(near) == {1}
    assert 24.0 <= near[1] < 24.3  # the length of the (slightly curved) boundary
    box = _box()
    V, T, labels = _mesh(box)
    top, side = (
        int(labels[np.argmax(V[T][:, :, 2].min(axis=1))]),
        int(labels[np.argmax(V[T][:, :, 0].min(axis=1))]),
    )
    planes = {
        top: ("plane", {"n": np.array([0.0, 0, 1]), "d": 10.0}),
        side: ("plane", {"n": np.array([1.0, 0, 0]), "d": 20.0}),
    }
    assert undetermined(V, T, labels, planes, top, TAU) == {}


def test_pieces_of_one_surface_are_joined_and_only_with_the_regions_allowed():
    V, T, labels = _dome()
    table = build_edge_table(V, T)
    repair = Repair(table, np.full(len(table.tri), SHARP + 1) == SHARP, TAU, 0.01)
    fits = {0: _sphere(60.0), 1: _sphere(60.6, -0.6)}
    assert repair.merge(V, T, labels, fits, 0, set()) is None
    new, (kind, _), gone = repair.merge(V, T, labels, fits, 0, {1})
    assert kind == "bspline"
    assert gone == [1]
    assert set(np.unique(new)) == {0}


def test_a_surface_that_leaves_its_own_triangles_is_known_before_anything_is_built():
    """The vertices of a long triangle lie on the ball, its middle 0.6 mm inside it."""
    a = 0.35
    V = 10.0 * np.array([[np.cos(t) * np.cos(s), np.sin(t) * np.cos(s), np.sin(s)]
                         for t, s in ((-a, 0.0), (a, 0.0), (a, 0.02), (-a, 0.02))])  # fmt: skip
    T = np.array([[0, 1, 2], [0, 2, 3]])
    ball = ("sphere", {"c": np.zeros(3), "R": 10.0})
    assert abs(off_triangles(V, T, ball) - 10.0 * (1.0 - np.cos(a))) < 5e-3
    assert off_triangles(V, T, ("plane", {})) == 0.0


def test_the_attempts_of_one_part_are_limited(monkeypatch):
    """A solid that never comes is a stop of the computation, and says so."""
    from reshape.recon import reconstruct as R

    V, T, labels = _mesh(_box())
    fits = {r: ("plane", _plane(V, T, labels, r))
            for r in range(6)}  # fmt: skip
    built = []

    def refuse(V_, T_, labels_, fits_, **_kw):
        built.append(len(fits_))
        return None, {"labels": {"failed": "no", "failed_regions": {min(fits_): "no"}}}

    monkeypatch.setattr(R, "arrangement_solid", refuse)
    monkeypatch.setattr(R, "ATTEMPTS", (3, 3))
    h, info, _, _ = R.checked_solid(V, T, labels, fits, [], fit_tol_mm=TAU, sew_tol_mm=0.02)
    assert h is None
    assert len(built) == 3
    assert info["stopped"].startswith("work budget: 3 attempts")


def test_all_faces_that_changed_in_the_solid_are_changed_in_one_attempt(monkeypatch):
    from reshape.recon import reconstruct as R

    V, T, labels = _mesh(_box())
    fits = {r: ("plane", _plane(V, T, labels, r)) for r in range(6)}
    n = [f[1]["n"] for f in fits.values()]
    a, b = next((a, b) for a in range(6) for b in range(a) if n[a] @ n[b] < -0.5)  # (apart)
    built = []

    def refuse(_V, _T, _labels, fits_, **_kw):
        built.append(set(fits_))
        return None, {"labels": {"failed": "no", "failed_region": min(a, b),
                                 "changed_regions": {a: "no", b: "no"}}}  # fmt: skip

    monkeypatch.setattr(R, "arrangement_solid", refuse)
    monkeypatch.setattr(R, "ATTEMPTS", (2, 2))
    R.checked_solid(V, T, labels, fits, [], fit_tol_mm=TAU, sew_tol_mm=0.02)
    assert built == [set(range(6)), set(range(6)) - {a, b}]


@pytest.mark.parametrize(("many", "tries"), [(False, 2), (True, 5)])
def test_an_attempt_that_fails_for_a_few_triangles_counts_only_in_a_small_network(
    monkeypatch, many, tries
):
    """In a large one it made nothing but these. All attempts together have a limit as well."""
    from reshape.recon import reconstruct as R

    V, T, labels = _mesh(_box())
    fits = {r: ("plane", _plane(V, T, labels, r)) for r in range(6)}
    built = []

    def refuse(_V, _T, _labels, fits_, moved, **_kw):
        moved.many = many
        built.append(len(fits_))
        return None, {"labels": {"failed": "no", "failed_regions": {min(fits_): "no"}}}

    monkeypatch.setattr(R, "arrangement_solid", refuse)
    monkeypatch.setattr(R, "ATTEMPTS", (2, 5))
    monkeypatch.setattr(R, "ATTEMPT_WORK", 0)
    monkeypatch.setattr(R, "FEW", 2.0 / len(T))  # a side of the box
    h, info, _, _ = R.checked_solid(V, T, labels, fits, [], fit_tol_mm=TAU, sew_tol_mm=0.02)
    assert h is None
    assert len(built) == tries
    assert info["stopped"].startswith(f"work budget: {tries} attempts")


def test_the_region_the_solid_does_not_reach_is_blamed():
    V, T, labels = _mesh(_box())
    missed = np.r_[np.flatnonzero(labels == 3), np.flatnonzero(labels == 1)[:1]]
    found = suspects(_box(), V, T, labels, list(range(6)), 0.1, missed)
    assert list(found) == [3, 1]
    assert found[3] == f"the solid does not reach {(labels == 3).sum()} of its triangles"


def test_an_edge_off_its_face_is_the_faces_fault():
    h = _box()
    V, T, labels = _mesh(h)
    faces = [str(h.index.faces[k]) for k in (2, 5)]
    loose = {("ref:E1", faces[0]): 0.12, ("ref:E1", faces[1]): 0.3, ("ref:E4", faces[1]): 0.11}
    found = suspects(h, V, T, labels, list(range(6)), 0.1, loose=loose)
    assert list(found) == [5, 2]  # the largest gap first
    assert found[5] == "its edge ref:E1 lies 0.3 mm from its surface"


def _plane(V, T, labels, r):
    a, b, c = V[T[labels == r][0]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    return {"n": n, "d": float(n @ a)}
