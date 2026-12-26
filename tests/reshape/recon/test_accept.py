"""Whether a built solid is the meshed part (report 39): measured both ways, inside the triangles of
the mesh too, and at the edges."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.GeomAbs import GeomAbs_Circle
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, tessellate
from reshape.recon import accept
from reshape.recon import reconstruct as R
from reshape.recon.accept import (
    beyond_chords,
    chord_room,
    examine,
    mesh_area,
    mesh_distance,
    mesh_volume,
)

L, H, BOUND = 20.0, 40.0, 0.1


def _prism(points, height: float):
    w = BRepBuilderAPI_MakePolygon()
    for x, y in points:
        w.Add(gp_Pnt(float(x), float(y), 0.0))
    w.Close()
    face = BRepBuilderAPI_MakeFace(w.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape()


def _handle(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test")


def _mesh(shape):
    m = tessellate(_handle(shape), 0.01, 0.2)
    return m.vertices, m.triangles


WEDGE = [(0.0, -1.0), (L, 0.0), (0.0, 1.0)]  # a sharp edge at x = L


def test_the_part_itself_is_accepted():
    s = _prism(WEDGE, H)
    seen = examine(_handle(s), *_mesh(s), BOUND, 0.05)
    assert seen.failed is None
    assert not len(seen.missed)
    assert not seen.loose
    assert seen.measured["mesh_distance_mm"] <= 0.1 * BOUND + 1e-9
    assert seen.measured["distance_of_mesh_mm"] <= 0.1 * BOUND + 1e-9
    assert seen.measured["volume_gap_mm3"] < 1e-6
    assert seen.measured["edge_gap_mm"] < 1e-6


def test_a_solid_without_the_tip_lies_on_the_mesh_and_is_refused():
    """Cut 1 mm short: the new face is 0.1 mm high, and no point of the solid is off the mesh."""
    V, T = _mesh(_prism(WEDGE, H))
    short = _handle(_prism([(0, -1), (L - 1, -0.05), (L - 1, 0.05), (0, 1)], H))
    assert mesh_distance(short, V, T, 0.01) < BOUND
    seen = examine(short, V, T, BOUND)
    assert "the mesh is 1 mm from the analytic solid" in seen.failed
    assert seen.measured["mesh_distance_mm"] < BOUND
    x = V[T[seen.missed]][:, :, 0].max(axis=1)
    assert len(seen.missed)
    assert (x == L).all()


def test_a_bite_between_the_vertices_of_the_mesh_is_found_inside_its_triangles():
    s = _prism(WEDGE, H)
    V, T = _mesh(s)
    assert set(np.unique(V[:, 2])) == {0.0, H}  # nothing between the ends
    box = BRepPrimAPI_MakeBox(gp_Pnt(L - 1, -5, 15), gp_Pnt(L + 5, 5, 25)).Shape()
    seen = examine(_handle(BRepAlgoAPI_Cut(s, box).Shape()), V, T, BOUND)
    assert "the mesh is" in seen.failed
    assert 0.9 < seen.measured["distance_of_mesh_mm"] < 1.05


def test_a_solid_with_more_than_the_part_is_refused():
    V, T = _mesh(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    seen = examine(_handle(BRepPrimAPI_MakeBox(20.0, 10.0, 5.3).Shape()), V, T, BOUND)
    assert "the analytic solid is 0.3 mm from the mesh" in seen.failed
    assert not len(seen.missed)


def test_near_the_bound_the_exact_faces_decide():
    """The triangles of a solid are off its faces by their deflection: 0.095 mm is not 0.105 mm."""
    V, T = _mesh(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    for dz, ok in ((0.095, True), (0.099, True), (0.101, False)):
        seen = examine(_handle(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0 + dz).Shape()), V, T, BOUND)
        assert (seen.failed is None) is ok


def test_what_is_no_closed_solid_is_refused_before_it_is_measured():
    s = _handle(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    face = ShapeHandle.from_shape(s.index.face(s.index.faces[0]), "face")
    seen = examine(face, *_mesh(s.shape), BOUND)
    assert "not one closed solid" in seen.failed
    assert seen.measured == {}


def _bent_edge(bulge: float, which: int = 0) -> ShapeHandle:
    """A box one of whose edges has a parabola for its curve, ``bulge`` off the two faces beside it
    in the middle, and a tolerance that says so."""
    h = _handle(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape()).copy_for_update()
    edge = h.index.edge(h.index.edges[which])
    c, a, b = BRep_Tool.Curve(edge)
    p, q = (np.array(c.Value(t).Coord()) for t in (a, b))
    out = 0.5 * (p + q) - [10.0, 5.0, 2.5]  # away from both faces alike
    mid = 0.5 * (p + q) + 2.0 * bulge * np.sign(out) * (np.abs(out) > 1e-9)
    poles, knots = TColgp_Array1OfPnt(1, 3), TColStd_Array1OfReal(1, 2)
    mults = TColStd_Array1OfInteger(1, 2)
    for i, x in enumerate((p, mid, q)):
        poles.SetValue(i + 1, gp_Pnt(*map(float, x)))
    for i, t in enumerate((a, b)):
        knots.SetValue(i + 1, t)
        mults.SetValue(i + 1, 3)
    BRep_Builder().UpdateEdge(edge, Geom_BSplineCurve(poles, knots, mults, 2), 1.5 * bulge)
    for v in h.index.vertices:
        BRep_Builder().UpdateVertex(h.index.vertex(v), 1.5 * bulge)
    return ShapeHandle.from_shape(h.shape, "bent")


def test_an_edge_off_its_face_is_a_finding_of_its_own():
    gap = 0.08
    h = _bent_edge(gap)
    V, T = _mesh(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    seen = examine(h, V, T, 0.2, 0.05)
    assert seen.failed is None  # it is the part, with a gap
    assert seen.loose
    assert all(v > 0.05 for v in seen.loose.values())
    assert seen.measured["edge_gap_mm"] == pytest.approx(max(seen.loose.values()))
    assert seen.measured["edge_gap_mm"] == pytest.approx(gap * 2**0.5, rel=0.02)  # (off both)
    assert len(seen.loose) == 2
    assert not examine(h, V, T, 0.2, 0.2).loose
    assert not examine(h, V, T, 0.2).loose  # no limit given


@pytest.mark.parametrize("gap", [0.08, 0.3])
def test_the_edges_of_a_large_mesh_get_more_work(gap, monkeypatch):
    """The last edge is the one off its faces; it is reached when the work goes with the mesh."""
    V, T = _mesh(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    monkeypatch.setattr(accept, "SPAN_PIECES", 4)
    seen = examine(_bent_edge(gap, -1), V, T, 0.2, 0.05)
    assert not seen.loose
    assert seen.spans is None or seen.spans[1] > 0  # (it says that some were left out)
    monkeypatch.setattr(accept, "LARGE_MESH", 1)
    seen = examine(_bent_edge(gap, -1), V, T, 0.2, 0.05)
    assert len(seen.loose) == 2
    assert (seen.failed is None) == (gap < 0.2)


def test_large_meshes_are_measured_at_so_many_points(monkeypatch):
    s = BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape()
    monkeypatch.setattr(accept, "MOST_SAMPLES", 50)
    seen = examine(_handle(s), *_mesh(s), BOUND)
    assert seen.failed is None


def test_area_and_volume_of_a_mesh():
    V, T = _mesh(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    assert mesh_area(V, T) == pytest.approx(2 * (200 + 100 + 50))
    assert mesh_volume(V, T) == pytest.approx(1000.0)
    assert mesh_volume(V, T[:, ::-1]) == pytest.approx(1000.0)


# -- the assembly loop takes what it says ---------------------------------------------------------


def _box_network():
    s = _handle(BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    m = tessellate(s, 0.01, 0.2)
    V, T, labels = m.vertices, m.triangles, m.face_index
    fits = {}
    for r in range(6):
        a, b, c = V[T[labels == r][0]]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        fits[r] = ("plane", {"n": n, "d": float(n @ a)})
    return V, T, labels, fits


def _checked(V, T, labels, fits, **kw):
    return R.checked_solid(V, T, labels, fits, [], fit_tol_mm=0.05, sew_tol_mm=0.02, **kw)


def test_of_solids_that_all_have_a_gap_the_complete_one_is_the_result(monkeypatch):
    V, T, labels, fits = _box_network()
    real, asked = accept.examine, []

    def loose(handle, *a):
        seen = real(handle, *a)
        asked.append(a[-1])
        e = str(handle.index.edges[0])
        f = str(handle.index.faces[0])
        return accept.Finding({**seen.measured, "edge_gap_mm": 0.3}, None, seen.missed,
                              {(e, f): 0.3}, seen.spans)  # fmt: skip

    monkeypatch.setattr(R, "examine", loose)
    handle, info, kept, free = _checked(V, T, labels, fits)
    assert handle is not None
    assert set(asked) == {0.1}  # twice the fit tolerance
    assert len(asked) > 1  # a region was given up for it, in vain
    assert info["edge_gap_mm"] == 0.3
    assert "failed" not in info
    assert sorted(kept) == list(range(6))
    assert free == []
    assert info["demoted_regions"] == []
    notes = info["assembly_feedback"]
    assert "leaves its face" in notes[0]["solid"]
    assert [n["action"] for n in notes[1:3]] == ["kept", "demoted"]


def _without_faces(monkeypatch, *regions, refused=False):
    """No solid is built with a surface of ``regions`` (``refused``: it is, and then taken apart,
    the first of them the worst); the surfaces of each attempt."""
    build, examine, tried = R.arrangement_solid, R.examine, []

    def left():
        return {r: "no face" for r in regions if r in tried[-1]}

    def failing(V, T, labels, surfaces, **kw):
        tried.append(sorted(surfaces))
        if left() and not refused:
            return None, {"labels": {"failed": "no face", "failed_regions": left()}}
        return build(V, T, labels, surfaces, **kw)

    def seen(*a):
        got = examine(*a)
        return accept.Finding(got.measured, "it is not the part") if left() else got

    monkeypatch.setattr(R, "arrangement_solid", failing)
    if refused:
        monkeypatch.setattr(R, "examine", seen)
        monkeypatch.setattr(R, "suspects", lambda *_a: left())
    return tried


@pytest.mark.parametrize("refused", [False, True])
def test_a_wall_is_given_up_only_when_nothing_else_can_be_changed(refused, monkeypatch):
    """Its face may fail for what is wrong beside it, and it is most of the part."""
    V, T, labels, fits = _box_network()
    a, b, c = T[0]  # the first face has more triangles than the others
    V, m = np.vstack([V, V[T[0]].mean(axis=0)]), len(V)
    T = np.vstack([T[1:], [[a, b, m], [b, c, m], [c, a, m]]])
    labels = np.r_[labels[1:], [labels[0]] * 3]
    wall, small = int(labels[-1]), int(labels[0]) + 2
    monkeypatch.setattr(R, "WALL", 3)
    monkeypatch.setattr(R, "BSPLINE", "plane")  # (the surfaces of walls here)
    tried = _without_faces(monkeypatch, wall, small, refused=refused)
    handle, info, kept, _free = _checked(V, T, labels, fits)
    assert handle is not None
    assert info["demoted_regions"] == [small, wall]
    assert len(tried) == 3  # (one after the other)
    assert wall in tried[1]
    assert sorted(kept) == [r for r in range(6) if r not in (small, wall)]


def test_no_solid_is_built_when_too_many_regions_had_to_be_given_up(monkeypatch):
    V, T, labels, fits = _box_network()
    monkeypatch.setattr(R, "MOST_FACETS", 3)  # (two triangles each)
    tried = _without_faces(monkeypatch, 0, 1)
    handle, info, kept, free = _checked(V, T, labels, fits)
    assert handle is None
    assert info["flat_faces"] == 4
    assert info["failed"] == "4 triangles without a surface"
    assert sorted(free) == info["demoted_regions"] == [0, 1]
    assert len(tried) == 1  # (they do not touch: both went at once)
    assert sorted(kept) == [2, 3, 4, 5]


def test_a_large_region_on_a_simple_surface_still_gets_a_freeform_one(monkeypatch):
    """Only the surface of a wall is known to be the best that there is."""
    V, T, labels, fits = _box_network()
    monkeypatch.setattr(R, "WALL", 1)
    asked = []

    class Repair(_NoRepair):
        def refit(self, _labels, r):
            asked.append(r)
            monkeypatch.setattr(R, "arrangement_solid", real)
            return fits[r]

    real = R.arrangement_solid
    _without_faces(monkeypatch, 0)
    handle, info, kept, free = _checked(V, T, labels, fits, repair=Repair())
    assert handle is not None
    assert asked == [0]
    assert free == info["demoted_regions"] == []
    assert len(kept) == 6


def test_a_surface_that_cannot_be_made_does_not_use_up_the_attempts(monkeypatch):
    """One attempt counts, and there are two in all."""
    V, T, labels, fits = _box_network()
    monkeypatch.setattr(R, "ATTEMPT_WORK", 0)
    monkeypatch.setattr(R, "ATTEMPTS", (1, 2))
    top = V[T[labels == 0]].reshape(-1, 3).mean(axis=0)
    out = top - V.mean(axis=0)
    out /= np.linalg.norm(out)
    behind = {"apex": top - 9.0 * out, "a": -out, "beta": 0.5}  # (the face is on its other half)
    handle, info, kept, free = _checked(V, T, labels, {**fits, 0: ("cone", behind)})
    assert handle is not None
    assert free == info["demoted_regions"] == [0]
    assert sorted(kept) == [1, 2, 3, 4, 5]
    assert "behind the apex" in info["assembly_feedback"][0]["reason"]


def test_the_better_of_two_solids_with_a_gap_is_the_result(monkeypatch):
    V, T, labels, fits = _box_network()
    real, gaps = accept.examine, iter([0.3, 0.2, 0.25])

    def loose(handle, *a):
        seen, gap = real(handle, *a), next(gaps)
        return accept.Finding({**seen.measured, "edge_gap_mm": gap}, None, seen.missed,
                              {(str(handle.index.edges[0]), str(handle.index.faces[0])): gap},
                              seen.spans)  # fmt: skip

    class Repair:
        """Every change succeeds and changes nothing."""

        labels = None

        def dissolve(self, *_a):
            return None

        def merge(self, *_a):
            return None

        def refit(self, _labels, r):
            return fits[r]

    monkeypatch.setattr(R, "examine", loose)
    monkeypatch.setattr(R, "ATTEMPTS", (3, 3))
    monkeypatch.setattr(R, "LATE", 0)
    handle, info, kept, free = _checked(V, T, labels, fits, repair=Repair())
    assert handle is not None
    assert info["edge_gap_mm"] == 0.2
    assert sorted(kept) == list(range(6))
    assert free == []


def test_the_smaller_of_two_failing_regions_is_changed_first(monkeypatch):
    V, T, labels, fits = _box_network()
    size = {r: int((labels == r).sum()) for r in range(6)}
    big, small = 0, next(r for r in range(1, 6) if r in R.neighbour_regions(T, labels)[0])
    T2, labels2 = T, labels
    while (labels2 == big).sum() <= size[small]:  # the big one gets more triangles
        k = int(np.flatnonzero(labels2 == big)[0])
        c = len(V)
        V = np.r_[V, [V[T2[k]].mean(axis=0)]]
        a = T2[k]
        T2 = np.r_[np.delete(T2, k, 0), [[a[0], a[1], c], [a[1], a[2], c], [a[2], a[0], c]]]
        labels2 = np.r_[np.delete(labels2, k), [big] * 3]
    first = []

    def refuse(_V, _T, _labels, fits_, **_kw):
        first.append(sorted(fits_))
        return None, {"labels": {"failed": "no", "failed_regions": {big: "edge", small: "edge"}}}

    monkeypatch.setattr(R, "arrangement_solid", refuse)
    monkeypatch.setattr(R, "ATTEMPTS", (2, 2))
    _, info, _, _ = _checked(V, T2, labels2, fits)
    assert len(first) == 2
    assert first[1] == [r for r in range(6) if r != small]
    assert info["demoted_regions"][0] == small


# -- a coarse mesh is not the part between its vertices ------------------------------------------


R_PIN, R_ROUND, R_PIN_H = 30.0, 10.0, 25.0


def _coarse_pin():
    """A cylinder rounded at its upper edge in facets 0.4 mm off its surfaces: its mesh, the faces'
    numbers and their surfaces."""
    solid = BRepPrimAPI_MakeCylinder(R_PIN, R_PIN_H).Shape()
    fillet, ex = BRepFilletAPI_MakeFillet(solid), TopExp_Explorer(solid, TopAbs_EDGE)
    while ex.More():
        c = BRepAdaptor_Curve(topods.Edge(ex.Current()))
        if c.GetType() == GeomAbs_Circle and c.Circle().Location().Z() > 1.0:
            fillet.Add(R_ROUND, topods.Edge(ex.Current()))
            break
        ex.Next()
    h = _handle(fillet.Shape())
    m = tessellate(h, 0.4, 0.6)
    z, o = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    fits = {}
    for r in np.unique(m.face_index).tolist():
        X = m.vertices[m.triangles[m.face_index == r]].reshape(-1, 3)
        rho = np.hypot(X[:, 0], X[:, 1])
        if np.ptp(X[:, 2]) < 1e-9:
            fits[r] = ("plane", {"n": z if X[0, 2] > 1 else -z, "d": abs(float(X[0, 2]))})
        elif np.ptp(rho) < 1e-9:
            fits[r] = ("cylinder", {"p0": o, "a": z, "R": R_PIN})
        else:
            fits[r] = ("torus", {"c": z * (R_PIN_H - R_ROUND), "a": z, "R": R_PIN - R_ROUND,
                                 "r": R_ROUND})  # fmt: skip
    return m.vertices, m.triangles, m.face_index, fits


class _NoRepair:
    """Nothing can be changed but by giving a region up."""

    labels = None

    def dissolve(self, *_a):
        return None

    merge = refit = dissolve


def _of(fits, kind):
    return next(r for r, (k, _) in fits.items() if k == kind)


def test_a_surface_its_vertices_vouch_for_is_kept_in_a_mixed_solid():
    """The facets are 0.3 mm from the rounding and more: that is the mesh's error, not the
    surface's. (It was given up for them, and the solid was as wrong as the facets.)"""
    V, T, labels, fits = _coarse_pin()
    bottom = next(r for r, (k, g) in fits.items() if k == "plane" and g["d"] == 0.0)
    free = [bottom]
    known = {r: f for r, f in fits.items() if r != bottom}
    handle, info, kept, free = R.checked_solid(
        V, T, labels, known, free, fit_tol_mm=0.05, sew_tol_mm=0.02, facet_cap_mm=0.0,
        repair=_NoRepair())  # fmt: skip
    assert handle is not None
    assert sorted(kept) == sorted(known)
    assert free == [bottom]
    assert info["demoted_regions"] == []
    assert info["mesh_distance_mm"] > 0.2  # what a partial solid was allowed anywhere
    assert info["beyond_chords_share"] == 0.0


def test_a_surface_nothing_vouches_for_is_still_given_up():
    """The same rounding, a little wrong: its vertices are 0.02 to 0.04 mm off it, and few."""
    V, T, labels, fits = _coarse_pin()
    bottom = next(r for r, (k, g) in fits.items() if k == "plane" and g["d"] == 0.0)
    torus = _of(fits, "torus")
    known = {r: f for r, f in fits.items() if r != bottom}
    vouched = R.evident
    asked = []

    def few(kind, g, P, tol):
        asked.append(kind)
        return kind != "torus" and vouched(kind, g, P, tol)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R, "evident", few)
        _h, info, kept, _free = R.checked_solid(
            V, T, labels, known, [bottom], fit_tol_mm=0.05, sew_tol_mm=0.02, facet_cap_mm=0.0,
            repair=_NoRepair())  # fmt: skip
    assert "torus" in asked
    assert torus not in kept
    assert info["demoted_regions"] == [torus]
    assert info["assembly_feedback"][0]["failure"] == "mesh_chord"


def test_the_limit_is_that_of_the_place():
    V, T, labels, _fits = _box_network()
    h = _handle(BRepPrimAPI_MakeBox(20.0, 10.0, 5.3).Shape())
    top = int(labels[np.argmax(V[T][:, :, 2].min(axis=1))])
    assert examine(h, V, T, np.full(len(T), 0.35)).failed is None
    # (the sides reach 0.3 mm above the mesh as well: its nearest point is on an edge of both)
    seen = examine(h, V, T, 0.1 + chord_room(T, labels, {top: 0.25}))
    assert seen.failed is None
    assert seen.at[labels == top].max() == pytest.approx(0.3, abs=0.011)
    other = np.where(labels == top, 0.1, 0.35)
    assert "0.3 mm from the mesh (at most 0.1 mm)" in examine(h, V, T, other).failed


def test_the_room_of_a_triangle_is_that_of_the_regions_at_its_corners():
    V, T, labels, _fits = _box_network()
    room = chord_room(T, labels, {0: 0.3, 1: 0.1})
    assert (room[labels == 0] == 0.3).all()
    at0 = np.isin(T, np.unique(T[labels == 0])).any(axis=1)
    assert (room[at0] == 0.3).all()
    assert (room[~at0 & (labels == 1)] == 0.1).all()
    assert (chord_room(T, labels, {}) == 0.0).all()


def test_a_distance_is_explained_only_by_the_chords_at_its_place():
    V, T, labels, _fits = _box_network()
    area = np.array([mesh_area(V, T[[i]]) for i in range(len(T))])
    at = np.where(labels == 0, 0.3, 0.01)
    seen = accept.Finding({}, at=at)
    bound = np.full(len(T), 0.2)
    share = float(area[labels == 0].sum() / area.sum())
    none = np.zeros(len(T))
    assert beyond_chords(V, T, seen, bound, none, 0.1) == pytest.approx(share)
    assert beyond_chords(V, T, seen, bound, np.where(labels == 0, 0.3, 0.0), 0.1) == 0.0
    assert beyond_chords(V, T, seen, bound, np.where(labels == 0, 0.0, 0.3), 0.1) > 0.0
    assert beyond_chords(V, T, seen, bound, none, 0.31) == 0.0
    assert beyond_chords(V, T, accept.Finding({}), bound, none, 0.1) == 1.0  # not measured


@pytest.mark.parametrize("given", [6, 5])
def test_a_solid_gives_a_region_up_for_a_gap(given, monkeypatch):
    """One with a gap above the target is refused in the end, however complete it is: a coarse
    aerofoil of six faces, with an edge 1.13 mm from one of them, came before a partial solid
    without a gap."""
    V, T, labels, fits = _box_network()
    real, asked = accept.examine, []

    def loose(handle, *a):
        seen = real(handle, *a)
        asked.append(handle)
        if len(asked) > 1:
            return seen
        gap = {(str(handle.index.edges[0]), str(handle.index.faces[0])): 0.3}
        return accept.Finding({**seen.measured, "edge_gap_mm": 0.3}, None, seen.missed, gap,
                              seen.spans, seen.at)  # fmt: skip

    monkeypatch.setattr(R, "examine", loose)
    known = {r: f for r, f in fits.items() if r < given}
    handle, info, kept, free = R.checked_solid(V, T, labels, known, list(range(given, 6)),
                                               fit_tol_mm=0.05, sew_tol_mm=0.02)  # fmt: skip
    assert handle is not None
    assert len(asked) == 2
    assert info["edge_gap_mm"] < 1e-6
    assert len(kept) == given - 1
    assert len(free) == 7 - given


def test_a_complete_solid_gives_a_region_up_last(monkeypatch):
    """The gap is between two faces. One can be changed otherwise: neither is given up."""
    V, T, labels, fits = _box_network()
    real, seen = accept.examine, []

    def loose(handle, *a):
        got = real(handle, *a)
        seen.append(got)
        e, names = str(handle.index.edges[0]), handle.index.faces
        gap = {} if len(seen) > 1 else {(e, str(names[k])): 0.3 for k in (0, 1)}
        return accept.Finding({**got.measured, "edge_gap_mm": 0.3 if gap else 0.0}, None,
                              got.missed, gap, got.spans, got.at)  # fmt: skip

    class Repair:
        """Only the last of the two has another surface."""

        labels, asked = None, []  # noqa: RUF012

        def dissolve(self, *_a):
            return None

        def merge(self, *_a):
            return None

        def refit(self, _labels, r):
            self.asked.append(r)
            return fits[r] if len(self.asked) == 2 else None

    monkeypatch.setattr(R, "examine", loose)
    handle, info, kept, free = _checked(V, T, labels, fits, repair=Repair())
    assert handle is not None
    assert len(seen) == 2
    assert len(kept) == 6
    assert free == info["demoted_regions"] == []
