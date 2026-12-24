"""Corners and borders that a small move can bring onto their surfaces, and those it cannot
(report 39, priority 3)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.Geom import (
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_RectangularTrimmedSurface,
    Geom_SphericalSurface,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel.build import make_surface
from reshape.kernel.facets import Facets
from reshape.kernel.foot import project_point
from reshape.kernel.tangency import REACH_MM, least_move, on_surfaces


def plane(origin, normal):
    return Geom_Plane(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, normal)))


def gaps(surfs, p):
    return [float(np.linalg.norm(p - project_point(s, p)[0])) for s in surfs]


def test_surfaces_that_nearly_coincide_do_not_pull_a_corner_along_themselves():
    """Two planes one degree apart, 0.05 mm off each other at the corner, cross 3 mm away: the
    corner stays, within the least gap that a move of ``REACH_MM`` allows."""
    a = np.radians(1.0)
    surfs = [plane((0, 0, 0), (0, 0, 1)), plane((0, 0, 0.05), (np.sin(a), 0, np.cos(a))),
             plane((0, 0, 0), (0, 1, 0))]  # fmt: skip
    p = np.array([0.0, 0.01, 0.02])
    q = on_surfaces(surfs, p)
    assert np.linalg.norm(q - p) <= REACH_MM
    assert max(gaps(surfs, q)) < 0.05
    assert max(gaps(surfs, q)) < max(gaps(surfs, p))


def test_a_corner_that_can_be_exact_is_exact():
    surfs = [plane((0, 0, 0), (0, 0, 1)), plane((0, 0, 0), (1, 0, 0)), plane((0, 0, 0), (0, 1, 0))]
    q = on_surfaces(surfs, np.array([0.03, -0.02, 0.04]))
    assert max(gaps(surfs, q)) < 1e-9


def test_least_move_leaves_a_point_no_move_can_help():
    surfs = [plane((0, 0, 0), (0, 0, 1)), plane((0, 0, 5), (0, 0, 1))]
    p = np.array([1.0, 2.0, 2.5])
    np.testing.assert_array_equal(least_move(surfs, p), p)


def test_a_point_on_both_pieces_of_a_fillet_stays():
    """Two tori of one tube, round an outer and an inner arc, share a circle and are tangent
    there. At the top of the tube they bend alike as well: where they are parallel is no point of
    the edge, and it was found 0.1 mm away (Fusion 116576)."""
    r = 0.14
    up, none = np.array([0.0, 0.0, 1.0]), np.zeros((1, 3))
    outer = make_surface("torus", {"c": np.zeros(3), "a": up, "R": 4.2, "r": r}, none)
    inner = make_surface(
        "torus", {"c": np.array([5.2, 0.0, 0.0]), "a": -up, "R": 1.0, "r": r}, none
    )
    for t in np.radians([0.0, 15.0, 45.0, 80.0, 85.0, 90.0, 95.0, 135.0]):
        p = np.array([4.2 + r * np.cos(t), 0.0, r * np.sin(t)])
        assert np.linalg.norm(on_surfaces([outer, inner], p) - p) < 1e-9
        q = on_surfaces([outer, inner], p + [2e-5, 0.0, -1e-5])  # as near as a mesh has it
        assert np.linalg.norm(q - p) < 1e-4


def _fillet(gap: float):
    """A cylinder along x that touches the plane ``y = 22`` at ``z = 11``, but for ``gap``."""
    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 19, 11), gp_Dir(1, 0, 0)), 3.0)
    return cyl, plane((0, 22.0 + gap, 0), (0, 1, 0))


@pytest.mark.parametrize("gap", [0.0, 6.6e-6, -6.6e-6])  # mm
def test_points_beside_a_contact_all_go_onto_it(gap):
    """A sliver of the mesh with the wrong surface leaves vertices 0.005 mm beside the contact of
    a fillet and its plane. They are on both within 1e-5 mm, nearer to them than the contact when
    the two are apart: one stayed, the next one moved, and the edge through both swung out."""
    surfs = _fillet(gap)
    for x, z in ((2.9987, 0.0127), (2.9996, 0.0055), (3.0, 0.0), (27.0, 1e-4), (27.0004, -0.0055)):
        q = on_surfaces(surfs, np.array([x, 22.0, 11.0 + z]))
        np.testing.assert_allclose(q, [x, 22.0 + 0.5 * gap, 11.0], atol=2e-4)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_a_corner_of_three_tangent_surfaces_is_on_the_contact_of_the_analytic_ones(order):
    """A cylinder, its plane and the B-spline of the corner beside them (here a ball that goes on
    from the cylinder, and bends as it does across the edge): the corner is on the edge of the
    plane, at the vertex's own place along it. It stayed 0.016 mm beside that edge."""
    ball = Geom_SphericalSurface(gp_Ax3(gp_Pnt(3, 19, 11), gp_Dir(0, 0, 1), gp_Dir(0, -1, 0)), 3.0)
    ball = geomconvert.SurfaceToBSplineSurface(
        Geom_RectangularTrimmedSurface(ball, 2.0, 5.0, -1.0, 1.0)
    )
    surfs = [*_fillet(0.0), ball]
    q = on_surfaces([surfs[i] for i in order], np.array([2.998, 22.0, 11.016]))
    np.testing.assert_allclose(q, [2.998, 22.0, 11.0], atol=2e-4)


@pytest.mark.parametrize("err", [1e-6, 1e-5])  # mm
def test_points_between_two_pieces_of_a_thin_fillet_do_not_slide_along_their_contact(err):
    """The distance of the surfaces does not change along the contact; errors of the two have an
    extremum there anywhere, and the points went up to 0.21 mm to it (Fusion 116576: the outlines
    crossed)."""
    rng, none, up = np.random.default_rng(1), np.zeros((1, 3)), np.array([0.0, 0.0, 1.0])
    r, moved = 0.17, []
    for _ in range(20):
        turned = [up + err * rng.normal(size=3), -up + err * rng.normal(size=3)]
        a, b = (t / np.linalg.norm(t) for t in turned)
        c0 = err * rng.normal(size=3)
        c1 = np.array([5.2, 0.0, 0.0]) + err * rng.normal(size=3)
        outer = make_surface("torus", {"c": c0, "a": a, "R": 4.2, "r": r}, none)
        inner = make_surface("torus", {"c": c1, "a": b, "R": 1.0, "r": r}, none)
        t = np.radians(rng.uniform(5.0, 89.0))
        p = np.array([4.2 + r * np.cos(t), 0.0, r * np.sin(t)])
        q = on_surfaces([outer, inner], p)
        moved.append(np.linalg.norm(q - p))
        assert max(gaps([outer, inner], q)) < 10.0 * err
    assert max(moved) < 1e-3


def test_a_corner_beside_the_end_of_a_bounded_surface_is_not_taken_for_one_on_it():
    """The part of the distance along the normal is zero beside the end of a B-spline surface at
    any distance; a Fusion part had a corner 0.37 mm off such a face."""
    cyl = Geom_CylindricalSurface(gp_Ax3(), 5.0)
    patch = geomconvert.SurfaceToBSplineSurface(
        Geom_RectangularTrimmedSurface(cyl, 0.0, 1.0, 0.0, 10.0)
    )
    surfs = [cyl, patch, plane((0, 0, 4), (0, 0, 1))]
    p = 5.0 * np.array([np.cos(1.0), np.sin(1.0), 0.0]) + np.array([0.01, 0.0, 4.02])
    q = on_surfaces(surfs, p)
    assert max(gaps(surfs, q)) < 2e-3


def test_facets_beside_a_curved_face_follow_it_between_the_mesh_vertices():
    """The chord of a 60 degree arc lies 0.67 mm inside the cylinder; the shared polyline and the
    facets over it get points on the cylinder instead of an edge tolerance of that size."""
    cyl = Geom_CylindricalSurface(gp_Ax3(), 5.0)
    a = np.radians(60.0)
    V = np.array([[5.0, 0, 0], [5 * np.cos(a), 5 * np.sin(a), 0], [4.0, 2.5, -3.0]])
    f = Facets(V)
    for v in range(3):
        f.vertex(v, V[v])
    f.bend(0, 1, lambda p: project_point(cyl, p)[0], 0.02)
    run = f._along(0, 1)
    P = np.array([f._at(v) for v in run])
    mid = 0.5 * (P[1:] + P[:-1])
    assert len(run) > 3
    assert max(5.0 - np.linalg.norm(m[:2]) for m in mid) < 0.025
    assert f._along(1, 0) == run[::-1]
    assert len(f.polyline([0, 1])) == len(run) - 1
    assert len(f.faces(0, 1, 2)) == len(run) - 1


@pytest.mark.parametrize("n_bent", [2, 3])
def test_a_facet_with_several_bent_edges_becomes_a_closed_fan(n_bent):
    cyl = Geom_CylindricalSurface(gp_Ax3(), 5.0)
    V = np.array([[5.0 * np.cos(t), 5.0 * np.sin(t), z] for t, z in ((0, 0), (1, 0), (0.5, 3))])
    f = Facets(V)
    for v in range(3):
        f.vertex(v, V[v])
    for a, b in ((0, 1), (1, 2), (2, 0))[:n_bent]:
        f.bend(a, b, lambda p: project_point(cyl, p)[0], 0.05)
    ring = sum(len(f._along(a, b)) - 1 for a, b in ((0, 1), (1, 2), (2, 0)))
    assert len(f.faces(0, 1, 2)) == ring
