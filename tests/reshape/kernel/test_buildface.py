"""The label assembly's face acceptance on coarse regions (report 36, priority 7): the area of a
small ball's few facets and of a polygonal rim against the face they sample."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Geom import Geom_SphericalSurface
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pnt, gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_OUT, TopAbs_REVERSED

from reshape.kernel import buildface
from reshape.kernel.build import make_surface
from reshape.kernel.buildface import (
    band_face,
    changed_face,
    encloses,
    face_area,
    holds_region,
    lifted_area,
    pick_face,
    region_face,
    region_side,
    rim_area,
    rim_axis,
    triangle_area,
)
from reshape.kernel.checks import face_status

R = 2.0


def _cap(n, half_angle):
    """A fan of ``n`` facets on the cap of half angle ``half_angle`` about +x."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(half_angle), np.sin(half_angle)
    V = R * np.concatenate([[[1.0, 0, 0]], np.stack([np.full(n, c), s * np.cos(t),
                                                     s * np.sin(t)], 1)])  # fmt: skip
    return V, np.array([(0, 1 + i, 1 + (i + 1) % n) for i in range(n)])


def test_the_rim_area_of_a_polygon_is_what_it_leaves_of_its_circle():
    for n in (8, 16, 64):
        V, T = _cap(n, 0.5)
        r = R * np.sin(0.5)
        lost = np.pi * r * r - 0.5 * n * r * r * np.sin(2.0 * np.pi / n)
        assert rim_area(V, T) == pytest.approx(lost, rel=0.1)


def test_a_rectangle_has_no_rim_area_however_long_its_edges():
    V = np.array([[0.0, 0, 0], [90, 0, 0], [90, 1, 0], [0, 1, 0]])
    assert rim_area(V, np.array([[0, 1, 2], [0, 2, 3]])) == 0.0


def test_the_cap_holds_its_region_and_its_complement_does_not():
    half = 0.7
    V, T = _cap(7, half)
    # pole on x: the cap is v above 90 - 40 degrees, its complement the rest
    s = Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), R)
    v0 = 0.5 * np.pi - half
    cap = BRepBuilderAPI_MakeFace(s, 0.0, 2 * np.pi, v0, 0.5 * np.pi, 1e-7).Face()
    rest = BRepBuilderAPI_MakeFace(s, 0.0, 2 * np.pi, -0.5 * np.pi, v0, 1e-7).Face()
    area = 2.0 * np.pi * R * R * (1.0 - np.cos(half))
    lifted = lifted_area(s, V, T)
    assert triangle_area(V, T) < lifted < area
    assert triangle_area(V, T) < 0.9 * area  # the plain area test refuses the right face
    room = rim_area(V, T)
    assert holds_region(cap, s, V, T, lifted, room)
    assert not holds_region(rest, s, V, T, lifted, room)
    # a face of the right area elsewhere on the sphere holds none of the region's points
    other = BRepBuilderAPI_MakeFace(s, 0.0, 2 * np.pi, -0.5 * np.pi, -v0, 1e-7).Face()
    assert not holds_region(other, s, V, T, lifted, room)


def _circle(z, r):
    e = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), r)).Edge()
    return BRepBuilderAPI_MakeWire(e).Wire()


def test_a_face_on_the_wrong_side_of_its_wire_is_told_by_its_signed_area():
    ball = Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), R)
    p = [gp_Pnt(R * np.cos(b) * np.cos(a), R * np.cos(b) * np.sin(a), R * np.sin(b))
         for a, b in ((0.2, 0.0), (1.0, 0.0), (0.6, 0.6))]  # fmt: skip
    mw = BRepBuilderAPI_MakeWire()
    for a, b in ((0, 1), (1, 2), (2, 0)):  # great circle arcs, counter-clockwise from outside
        n = np.cross(np.array(p[a].Coord()), np.array(p[b].Coord()))
        c = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n)), R)
        mw.Add(BRepBuilderAPI_MakeEdge(c, p[a], p[b]).Edge())
    a, b = (region_face(ball, [mw.Wire()], side) for side in (False, True))
    assert face_area(a) == pytest.approx(face_area(b))  # unsigned: no difference
    assert encloses(a) != encloses(b)
    middle = (0.6, 0.2)  # (u, v) inside the triangle
    right = a if encloses(a) else b
    wrong = b if encloses(a) else a
    states = [BRepTopAdaptor_FClass2d(f, 1e-9).Perform(gp_Pnt2d(*middle)) for f in (right, wrong)]
    assert states == [TopAbs_IN, TopAbs_OUT]
    area = abs(buildface.integral(a))
    assert [region_side(f, area) for f in (right, wrong)] == [1, -1]
    assert region_side(right, 1.3 * area) == 0


def test_a_cone_with_its_apex_and_a_sphere_zone_are_made_from_their_parameter_ranges():
    # a drill's tip: one rim, apex at the origin, 45 degrees, up to radius 3
    cone = make_surface("cone", {"apex": np.zeros(3), "a": np.array([0.0, 0, 1]),
                                 "beta": np.pi / 4},
                        np.array([[1.0, 0, 1], [3, 0, 3]]))  # fmt: skip
    tip = band_face(cone, [_circle(3.0, 3.0)], np.array([1.0, 0.0, 1.0]), False)
    assert face_area(tip) == pytest.approx(np.pi * 3.0 * 3.0 * np.sqrt(2.0), rel=1e-6)
    # beyond the rim the cone has no end
    assert band_face(cone, [_circle(3.0, 3.0)], np.array([4.0, 0.0, 4.0]), False) is None
    # a ball cut at z = +-1: its axis comes from the rims, the zone from their latitudes
    r = np.sqrt(R * R - 1.0)
    t = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
    rims = [np.stack([r * np.cos(t), r * np.sin(t), np.full(8, z)], 1) for z in (-1.0, 1.0)]
    axis = rim_axis(np.zeros(3), rims)
    assert abs(axis[2]) == pytest.approx(1.0)
    ball = make_surface("sphere", {"c": np.zeros(3), "R": R, "axis": axis}, np.zeros((1, 3)))
    zone = band_face(ball, [_circle(-1.0, r), _circle(1.0, r)], np.array([R, 0.0, 0.0]), False)
    assert face_area(zone) == pytest.approx(2.0 * np.pi * R * 2.0, rel=1e-6)


def test_a_torus_of_negative_major_radius_is_the_lemon_inside_the_spindle():
    g = {"c": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": -1.0, "r": 3.0}
    lemon = make_surface("torus", g, np.zeros((1, 3)))
    f = BRepBuilderAPI_MakeFace(lemon, 1e-7).Face()
    psi = np.arccos(1.0 / 3.0)  # rho = -1 + 3 cos t, |t| <= psi, revolved
    want = 2.0 * np.pi * 3.0 * (2.0 * 3.0 * np.sin(psi) - 2.0 * psi)
    assert face_area(f) == pytest.approx(want, rel=1e-3)


def test_exact_planes_a_fifth_of_a_degree_apart_are_not_made_parallel():
    from reshape.kernel.arrangement_snap import regularize

    rng = np.random.default_rng(0)
    q = np.column_stack([rng.uniform(-10.0, 10.0, (60, 2)), np.zeros(60)])

    def plane(tilt, noise):
        n = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
        P = q @ np.array([[np.cos(tilt), 0, -np.sin(tilt)], [0, 1, 0], n])
        return ("plane", {"n": n, "d": 0.0}), P + noise * rng.uniform(-1, 1, (60, 1)) * n

    for noise, moved in ((0.0, 0), (0.02, 2)):  # exact planes; scanned ones within 0.05 mm
        a, b = plane(0.0, noise), plane(np.radians(0.2), noise)
        fits, info = regularize({0: a[0], 1: b[0]}, {0: a[1], 1: b[1]}, 0.05)
        assert info["snapped_directions"] == moved
        same = abs(float(fits[0][1]["n"] @ fits[1][1]["n"])) > 1.0 - 1e-12
        assert same == bool(moved)


def _zones(cut: float):
    """The two parts of a ball of radius 2 above and below the latitude ``cut``."""
    s = Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), R)
    return [BRepBuilderAPI_MakeFace(s, 0.0, 2.0 * np.pi, a, b, 1e-7).Face()
            for a, b in ((cut, 0.5 * np.pi), (-0.5 * np.pi, cut))]  # fmt: skip


@pytest.mark.parametrize("inward", [False, True])
@pytest.mark.parametrize("first", [0, 1, 2])
def test_a_plate_is_made_right_whichever_of_its_wires_comes_first(first, inward):
    """The kernel turns the first wire of a face round when it is a hole; made of the others too,
    the plate was wrongly oriented until its solid was repaired, and was blamed for whatever was
    wrong with that."""
    loops = [np.array([[0, 0], [10, 0], [10, 4], [0, 4]], float),
             np.array([[2, 1], [2, 3], [4, 3], [4, 1]], float),
             np.array([[6, 1], [6, 2], [9, 2], [9, 1]], float)]  # fmt: skip
    wires = []
    for q in loops[first:] + loops[:first]:
        p = BRepBuilderAPI_MakePolygon()
        for x, y in q[::-1] if inward else q:
            p.Add(gp_Pnt(x, y, 1.0))
        p.Close()
        wires.append(p.Wire())
    plane = make_surface("plane", {"n": np.array([0.0, 0.0, 1.0]), "d": 1.0}, np.eye(3))
    face = pick_face(plane, wires, inward, 40.0 - 4.0 - 3.0)
    assert face_status(face) == ()
    assert face_area(face) == pytest.approx(33.0)
    assert face.Orientation() == (TopAbs_REVERSED if inward else TopAbs_FORWARD)


def test_a_small_face_turned_into_its_complement_is_found():
    cap, rest = _zones(1.2)
    barrel = BRepBuilderAPI_MakeFace(
        make_surface("cylinder", {"p0": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": 5.0},
                     np.zeros((1, 3))), 0.0, 2.0 * np.pi, 0.0, 40.0, 1e-7).Face()  # fmt: skip
    assert changed_face([barrel, cap], [barrel, rest]) == 1  # 0.2 % of the solid's area
    assert changed_face([barrel, cap], [cap, barrel]) is None
    assert changed_face([barrel, cap], [barrel]) is None  # another number: cannot be matched


def test_faces_that_kept_their_area_are_not_measured_again(monkeypatch):
    """The accurate area of a large fitted face takes long; the kernel's quick one is the same
    number for the same face, right or wrong."""
    cap, rest = _zones(0.9)
    asked = []
    monkeypatch.setattr(buildface, "face_area", lambda f: asked.append(f) or face_area(f))
    assert changed_face([cap, rest], [rest, cap]) is None
    assert not asked
    # the quick rule sees a change where there is none: the accurate area decides
    other = iter((1.0, 2.0, 3.0, 4.0))
    monkeypatch.setattr(buildface, "integral", lambda f, eps=None: next(other))
    assert changed_face([cap, rest], [rest, cap]) is None
    assert len(asked) == 4
