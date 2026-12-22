"""Corners and borders that a small move can bring onto their surfaces, and those it cannot
(report 39, priority 3)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.Geom import Geom_CylindricalSurface, Geom_Plane, Geom_RectangularTrimmedSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

from reshape.kernel.facets import Facets
from reshape.kernel.tangency import REACH_MM, least_move, on_surfaces, project_point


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
