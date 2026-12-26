"""An attempt to build a network reports every region it fails on, and keeps its points."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import Geom_CylindricalSurface, Geom_Plane, Geom_ToroidalSurface
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel import ShapeHandle, build, buildface, tangency
from reshape.kernel.build import analytic_solid
from reshape.kernel.facearea import integral
from reshape.recon.reconstruct import neighbour_regions


def _cube():
    """A subdivided cube of side 10, a region per side, its planes."""
    m = trimesh.creation.box((10.0, 10.0, 10.0)).subdivide().subdivide()
    n = np.asarray(m.face_normals).round(6)
    dirs, labels = np.unique(n, axis=0, return_inverse=True)
    fits = {r: ("plane", {"n": d, "d": 5.0}) for r, d in enumerate(dirs)}
    return np.asarray(m.vertices), np.asarray(m.faces), labels.reshape(-1), fits


def test_every_region_that_cannot_be_built_is_reported():
    V, T, labels, fits = _cube()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is not None
    assert "failed_regions" not in info
    # two opposite sides on spheres that hold none of their points
    for r in (0, 5):
        n = fits[r][1]["n"]
        fits[r] = ("sphere", {"c": 5.0 * n, "R": 1.0})
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is None
    assert {0, 5} <= set(info["failed_regions"])
    assert info["failed_region"] == min(info["failed_regions"])


def test_a_surface_that_cannot_be_made_is_its_regions_failure():
    V, T, labels, fits = _cube()
    fits[2] = ("cone", {"apex": np.zeros(3), "a": np.array([0.0, 0.0, 1.0]), "beta": 0.5,
                        "side": 1.0})  # (its region lies on both sides of the apex)
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is None
    assert set(info["failed_regions"]) == {2}
    assert "surface of region 2" in info["failed"]


def test_faces_that_were_made_wait_for_those_that_were_not(monkeypatch):
    """An attempt that fails is not to spend its time on the faces of the one before."""
    V, T, labels, fits = _cube()
    real, made, fails = build.pick_face, [], [True]

    def pick(surface, wires, inward, area, inside=None, region=None):
        r = int(labels[np.flatnonzero((T == region[1][0]).all(axis=1))[0]])
        made.append(r)
        if r == 3 and fails[0]:
            return None
        return real(surface, wires, inward, area, inside=inside, region=region)

    monkeypatch.setattr(build, "pick_face", pick)
    moved = tangency.Moved()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert solid is None
    assert info["failed_region"] == 3
    # with plain edges beside region 3: the faces round it are others now, that across is not
    assert sorted(made[:6]) == list(range(6))
    across = next(r for r in fits if np.allclose(fits[r][1]["n"], -fits[3][1]["n"]))
    assert across not in made[6:]
    made.clear()
    fails[0] = False
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert solid is not None
    assert made[0] == 3
    assert sorted(made) == list(range(6))


def test_the_next_attempt_moves_no_point_again(monkeypatch):
    V, T, labels, fits = _cube()
    calls = []
    real = tangency.on_surfaces
    monkeypatch.setattr(tangency, "on_surfaces",
                        lambda surfs, p: calls.append(len(surfs)) or real(surfs, p))  # fmt: skip
    moved = tangency.Moved()
    a, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    first = len(calls)
    b, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert a is not None
    assert b is not None
    assert len(calls) == first > 0
    # another surface of one side: only the points on it are computed again
    fits[0] = ("plane", dict(fits[0][1]))
    analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert first < len(calls) < 2 * first


def test_an_invalid_face_is_known_by_its_place_not_its_number(monkeypatch):
    # sewing does not keep the faces' order (ABC 2238: tori first, cylinders first in the solid)
    faces = _faces(trimesh.creation.box((10.0, 8.0, 6.0)))
    bad = faces[4]
    monkeypatch.setattr(buildface, "face_status",
                        lambda f: ("Invalid",) if f.IsSame(bad) else ())  # fmt: skip
    assert buildface.invalid_faces(faces, faces[::-1]) == [4]
    assert buildface.invalid_faces(faces, faces[:4]) == []


def _faces(box):
    from reshape.kernel.facets import faceted_solid

    h: ShapeHandle = faceted_solid(np.asarray(box.vertices), np.asarray(box.faces))
    return [h.index.face(f) for f in h.index.faces]


def test_the_faces_that_are_not_valid_get_plain_edges_and_only_once(monkeypatch):
    V, T, labels, fits = _cube()
    seen = []

    def solid(_V, _T, _labels, fits, _sew, _origin, moved):
        moved.network(fits)
        seen.append([r for r in fits if moved.plain((r,))])
        wrong = {0: [2, 3], 1: [3, 4]}.get(len(seen) - 1, [2, 4])
        return "solid", {"invalid_regions": wrong}

    monkeypatch.setattr(build, "_solid", solid)
    handle, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert seen == [[], [2, 3], [2, 3, 4]]  # the third solid's are plain already: it is returned
    assert handle == "solid"
    assert "invalid_regions" not in info


def test_a_large_network_with_a_gap_is_no_solid_and_names_the_faces_beside_it(monkeypatch):
    """One side of the cube reaches 0.05 mm too far at one of its four edges: the faces are all
    there and in one shell, which is open."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon

    V, T, labels, fits = _cube()
    up = next(r for r, (_k, g) in fits.items() if g["n"][2] > 0.5)
    right = next(r for r, (_k, g) in fits.items() if g["n"][0] > 0.5)
    real = build.pick_face

    def pick(surface, wires, inward, area, inside=None, region=None):
        if not np.allclose(V[region[1]][..., 2], 5.0):
            return real(surface, wires, inward, area, inside=inside, region=region)
        ring = BRepBuilderAPI_MakePolygon()
        for x, y in ((-5, -5), (5.05, -5), (5.05, 5), (-5, 5)):
            ring.Add(gp_Pnt(x, y, 5.0))
        ring.Close()
        return BRepBuilderAPI_MakeFace(ring.Wire()).Face()

    monkeypatch.setattr(build, "pick_face", pick)
    monkeypatch.setattr(build, "MANY", 0)
    moved = tangency.Moved()
    moved.sagitta_mm = 1e-3
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-3, moved=moved)
    assert solid is None
    assert "the shell is open" in info["failed"]
    assert {up, right} <= set(info["failed_regions"]) < set(fits)


def _patches(spans) -> list:
    """Pieces of cylinders of radius 1 and height 1, a span (radians) each, 10 mm apart."""
    return [BRepBuilderAPI_MakeFace(
        Geom_CylindricalSurface(gp_Ax3(gp_Pnt(10.0 * k, 0, 0), gp_Dir(0, 0, 1)), 1.0),
        a, b, 0.0, 1.0, 1e-7).Face() for k, (a, b) in enumerate(spans)]  # fmt: skip


def test_all_faces_that_the_repair_of_the_solid_turned_round_are_named():
    """Two small faces become the rest of their cylinders. By their areas in order alone another
    one is named, of a size between."""
    size = [0.5, 0.52, 0.54, 0.56, 0.58, 3.0]
    before = _patches([(0.0, a) for a in size])
    after = _patches([(a, 2.0 * np.pi) if k in (0, 2) else (0.0, a) for k, a in enumerate(size)])
    assert buildface.changed_face(before, before[::-1]) is None
    assert buildface.turned_faces(before, before[::-1]) == []
    assert buildface.changed_face(before, after) not in (None, 0, 2)
    assert buildface.turned_faces(before, after) == [0, 2]


def test_of_two_walls_in_one_place_the_one_that_was_turned_round_is_named():
    """The outer and the inner wall of a thin ring have one centre and nearly one area: when the
    outer one is turned round, the inner one as it is now could stand for it as well."""

    def wall(r: float, inner_half: bool, z: float = 0.0):
        a = 0.5 * np.pi if inner_half else -0.5 * np.pi
        torus = Geom_ToroidalSurface(gp_Ax3(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), 20.0, r)
        return BRepBuilderAPI_MakeFace(torus, 0.0, 2.0 * np.pi, a, a + np.pi, 1e-7).Face()

    outer, inner, moved = wall(5.0, True), wall(4.8, True, 1e-5), wall(4.8, True)
    a, b = (abs(integral(f)) for f in (outer, inner))
    assert 1.0 < a / b < 1.0 + buildface.AREA_REL
    assert buildface.turned_faces([outer, inner], [moved, outer]) == []
    # (the inner wall is a hair nearer to the place of the outer one than to its own)
    assert buildface.turned_faces([outer, inner], [moved, wall(5.0, False)]) == [0]
    assert buildface.turned_faces([inner, outer], [wall(5.0, False), moved]) == [1]


@pytest.mark.parametrize("many", [False, True])
def test_the_faces_that_changed_in_the_solid_are_named_all_at_once_in_a_large_network(
    monkeypatch, many
):
    V, T, labels, fits = _cube()
    if many:
        monkeypatch.setattr(build, "MANY", 0)
    # (the first call is that of the solid's repair)
    monkeypatch.setattr(build, "changed_face", lambda before, after: 3)
    monkeypatch.setattr(build, "turned_faces", lambda before, after: [1, 4])
    moved = tangency.Moved()
    moved.sagitta_mm = 1e-3
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-3, moved=moved)
    assert solid is None
    assert set(info["changed_regions"]) == ({1, 4} if many else {3})
    assert info["failed_region"] == min(info["changed_regions"])
    assert info["failed"] == info["changed_regions"][info["failed_region"]]
    assert "failed_regions" not in info  # (their edges are not made anew for it)


def test_neighbour_regions():
    _V, T, labels, fits = _cube()
    beside = neighbour_regions(T, labels)
    opposite = {r: q for r in fits for q in fits
                if np.allclose(fits[r][1]["n"], -fits[q][1]["n"])}  # fmt: skip
    assert all(beside[r] == set(fits) - {r, opposite[r]} for r in fits)


def test_the_skeleton_of_an_attempt_is_kept_for_the_next_ones():
    """After ``keep`` the corners and edges are taken as they are, whatever the surfaces are."""
    V, T, labels, fits = _cube()
    moved = tangency.Moved()
    a, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert a is not None
    assert len(moved.corners) == 8
    assert len(moved.edges) == 12
    moved.keep()
    corners, edges = dict(moved.corners), dict(moved.edges)
    n = fits[0][1]["n"]
    fits[0] = ("plane", {"n": n, "d": 5.0 + 1e-5})  # one side moves outwards
    b, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-3, moved=moved)
    assert b is not None
    assert all(np.array_equal(moved.corners[v], corners[v]) for v in corners)
    assert all(moved.edges[c] is edges[c] for c in edges)
    moved.keep(False)
    analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-3, moved=moved)
    out = max(float((p - corners[v]) @ n) for v, p in moved.corners.items())
    assert abs(out - 1e-5) < 1e-9


def _plane(*n: float, off: float = 0.0):
    """The plane with the normal ``n``, ``off`` mm from the origin."""
    n = np.array(n) / np.linalg.norm(n)
    return Geom_Plane(gp_Pnt(*map(float, off * n)), gp_Dir(*map(float, n)))


def test_where_the_vertices_are_exact_a_spline_does_not_place_an_edge():
    """None where it moves the vertices by more than three times what it is off them, and with
    ``by_mesh`` none at all."""
    moved = tangency.Moved()
    moved.network({0: ("plane", {}), 1: ("bspline", {}), 2: ("cylinder", {}), 3: ("bspline", {})})
    surf = {0: _plane(0.0, 0.0, 1.0), 1: _plane(0.0, 0.05, 1.0, off=0.01), 2: _plane(1.0, 0.0, 0.0),
            3: _plane(0.0, 1.0, 0.0, off=0.01)}  # fmt: skip
    p = np.zeros((1, 3))
    assert moved.placing(surf, [0, 1, 2], p) == [0, 1, 2]
    moved.sagitta_mm = 0.02
    assert moved.placing(surf, [0, 1, 2], p) == [0, 2]  # 1 is tangent to 0
    assert moved.placing(surf, [2, 3], p) == [2, 3]  # they cross
    assert moved.placing(surf, [1, 3], p) == [1, 3]
    assert moved.placing(surf, [0, 2], p) == [0, 2]
    moved.by_mesh = True
    assert moved.placing(surf, [0, 1, 2], p) == [0, 2]
    assert moved.placing(surf, [2, 3], p) == [2]
    assert moved.placing(surf, [1, 3], p) == []


@pytest.mark.parametrize(("angle", "says"), [(12.0, False), (45.0, True), (80.0, True)])
def test_a_spline_across_the_contact_of_two_faces_places_their_corner_unless_flat(angle, says):
    """A fillet on a plane, and a spline 0.01 mm off that meets their contact at an angle (Fusion
    116576: at 19 degrees the corner went 0.49 mm along the contact)."""
    a = np.radians(angle)
    axis = gp_Ax3(gp_Pnt(0.0, 0.0, 3.0), gp_Dir(0.0, 1.0, 0.0))
    surf = {0: _plane(0.0, 0.0, 1.0), 1: Geom_CylindricalSurface(axis, 3.0),
            2: _plane(0.0, np.sin(a), np.cos(a), off=0.01)}  # fmt: skip
    moved = tangency.Moved()
    moved.network({0: ("plane", {}), 1: ("cylinder", {}), 2: ("bspline", {})})
    moved.sagitta_mm = 0.02
    p = np.zeros(3)
    assert moved.placing(surf, [0, 1, 2], p[None]) == ([0, 1, 2] if says else [0, 1])
    q = moved(surf, moved.placing(surf, [0, 1, 2], p[None]), p)
    assert np.linalg.norm(q) < 0.031


def test_the_inner_vertices_of_an_edge_say_whether_a_spline_places_it():
    """A round face 0.01 mm off that leaves the plane it touches: where the two cross at 8 degrees
    it moves a vertex by 0.07 mm. The ends are corners and are asked by themselves."""
    axis = gp_Ax3(gp_Pnt(0.0, 0.0, 4.99), gp_Dir(1.0, 0.0, 0.0))
    surf = {0: _plane(0.0, 0.0, 1.0), 1: Geom_CylindricalSurface(axis, 5.0)}
    moved = tangency.Moved()
    moved.network({0: ("plane", {}), 1: ("bspline", {})})
    moved.sagitta_mm = 0.02

    def says(*degrees):
        a = np.radians(degrees)
        up = np.c_[np.zeros(len(a)), 5.0 * np.sin(a), 5.0 - 5.0 * np.cos(a)]
        return moved.placing(surf, (0, 1), up)

    assert says(2, 8, 40, 60, 80) == [0]
    assert says(2, 40, 60, 80) == [0, 1]


def test_analytic_surfaces_that_miss_the_vertices_do_not_place_them_either():
    """Two blends of SimJEB 205 moved the vertices between them by 0.70 mm. A fillet that holds the
    vertices is the part's own, and its edge is where it touches the plane."""
    surf = {0: _plane(0.0, 0.0, 1.0), 1: _plane(0.0, 0.05, 1.0, off=0.01), 2: _plane(1.0, 0.0, 0.0),
            3: Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0.0, 0.0, 5.0), gp_Dir(1.0, 0.0, 0.0)),
                                       5.0)}  # fmt: skip
    moved = tangency.Moved()
    moved.network({r: ("plane" if r != 3 else "cylinder", {}) for r in surf})
    p, beside = np.zeros((1, 3)), np.array([[0.0, 0.003, 0.0]])
    assert moved.placing(surf, [0, 1], p) == [0, 1]
    moved.sagitta_mm = 0.02
    assert np.linalg.norm(moved(surf, [0, 3], beside[0]) - beside[0]) > 0.0025
    for moved.by_mesh in (False, True):  # (there is no B-spline here)
        assert moved.placing(surf, [0, 1], p) == []
        assert moved.placing(surf, [0, 1, 2], p) == []
        assert moved.placing(surf, [0, 2], p) == [0, 2]
        assert moved.placing(surf, [0, 3], beside) == [0, 3]


def _shaft(strips: int = 4, around: int = 32):
    """A shaft of radius 10 with a fillet of radius 3 to a flange: the mesh, a region per face and
    their surfaces, as ``fits`` has them."""
    a = np.linspace(np.pi, 0.5 * np.pi, strips + 1)
    fillet = np.c_[13.0 + 3.0 * np.cos(a), 10.0 + 3.0 * np.sin(a)]
    rows = np.vstack([[[10.0, 0.0]], fillet, [[20.0, 13.0], [20.0, 18.0]]])
    region = [1, *[2] * strips, 3, 4]
    a = 2.0 * np.pi * np.arange(around) / around
    V = [np.c_[x * np.cos(a), x * np.sin(a), np.full(around, z)] for x, z in rows]
    V = np.vstack([*V, [[0.0, 0.0, 0.0], [0.0, 0.0, 18.0]]])
    i, last = np.arange(around), (len(rows) - 1) * around
    j = np.roll(i, -1)
    T = [np.c_[np.full(around, len(V) - 2), j, i],
         np.c_[np.full(around, len(V) - 1), last + i, last + j]]  # fmt: skip
    labels = [0] * around + [5] * around
    for k, r in enumerate(region):
        s = k * around
        T += [np.c_[s + i, s + j, s + around + j], np.c_[s + i, s + around + j, s + around + i]]
        labels += [r] * (2 * around)
    o, z = np.zeros(3), np.array([0.0, 0.0, 1.0])
    fits = {0: ("plane", {"n": -z, "d": 0.0}), 1: ("cylinder", {"p0": o, "a": z, "R": 10.0}),
            2: ("torus", {"c": 10.0 * z, "a": z, "R": 13.0, "r": 3.0}),
            3: ("plane", {"n": -z, "d": -13.0}), 4: ("cylinder", {"p0": o, "a": z, "R": 20.0}),
            5: ("plane", {"n": z, "d": 18.0})}  # fmt: skip
    return V, np.vstack(T), np.array(labels), fits


def test_a_closed_edge_through_the_vertices_of_the_mesh_is_closed():
    """A fillet fitted 0.01 mm beside its place cuts the flange it should touch 0.23 mm from there.
    The edges stay round the shaft where the mesh has them, and end where they began."""
    V, T, labels, fits = _shaft()
    fits[2] = "torus", {**fits[2][1], "c": np.array([0.0, 0.0, 10.01]), "R": 13.01}
    moved = tangency.Moved()
    moved.sagitta_mm = 0.05
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.02, moved=moved)
    assert solid is not None, info
    assert not moved.plain(fits)  # no face had to be given up to plain edges for it
    rings = {key: c for key, c in moved.edges.items() if len(key) > 30}
    assert len(rings) == 5
    for key, c in rings.items():
        q = V[list(key)]
        t = np.linspace(c.FirstParameter(), c.LastParameter(), 1601)
        X = np.array([c.Value(float(x)).Coord() for x in t])
        assert np.linalg.norm(X[0] - X[-1]) < 1e-9
        assert max(np.linalg.norm(X - p, axis=1).min() for p in q) < 0.03
        assert np.abs(X[:, 2] - q[0, 2]).max() < 0.011
        assert np.abs(np.hypot(X[:, 0], X[:, 1]) - np.hypot(*q[0, :2])).max() < 0.011
