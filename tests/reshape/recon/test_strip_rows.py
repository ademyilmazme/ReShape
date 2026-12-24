"""Rows of flat strips that meet at one angle (``meshctx.strip_rows``): a hole or a pin of 12 to 23
strips, whose folds the mesh-wide chord error takes for creases, has its own chord error in the
facet test and is a cylinder. A hexagon or an octagon is none."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest
import trimesh

from reshape.recon.meshctx import strip_rows
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.regions import find_regions

NO_CAP = 1e-4  # ``reconstruct.chord_cap`` of a mesh without a fold below 15 degrees


def _pin(n: int, radius: float, height: float = 12.0, noise: float = 0.0):
    """A bar over the regular polygon of ``n`` sides."""
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=n)
    V = np.asarray(m.vertices, float)
    return V + np.random.default_rng(5).normal(scale=noise, size=V.shape), np.asarray(m.faces)


def _prism(P, height: float = 10.0):
    m = trimesh.convex.convex_hull([(*p, z) for z in (0.0, height) for p in P])
    return np.asarray(m.vertices, float), np.asarray(m.faces)


@pytest.mark.parametrize("noise", [0.0, 0.002])
@pytest.mark.parametrize("n", [12, 16, 20, 23])
def test_a_row_has_the_chord_error_of_its_strips(n, noise):
    table = build_edge_table(*_pin(n, 4.0, noise=noise))
    turn, sag = strip_rows(table)
    side = np.abs(table.tri_normal[:, 2]) < 0.5
    assert np.degrees(turn[side]) == pytest.approx(360.0 / n, rel=0.03)
    assert sag[side] == pytest.approx(4.0 * (1 - math.cos(math.pi / n)), rel=0.05)
    assert not sag[~side].any()


def test_polygons_and_chamfers_are_no_row():
    two = [(0, 0), (40, 0), (40, 24), (38, 28), (34, 30), (0, 30)]  # chamfers of one corner
    for V, T in (*(_pin(n, 4.0) for n in (4, 5, 6, 8, 10)), _prism(two)):
        turn, sag = strip_rows(build_edge_table(V, T))
        assert not turn.any()
        assert not sag.any()


def test_a_facet_with_like_ones_on_all_four_sides_is_in_no_row():
    ball = trimesh.creation.uv_sphere(radius=5.0, count=[9, 9])  # steps of 20 and 21 degrees
    table = build_edge_table(np.asarray(ball.vertices, float), np.asarray(ball.faces))
    middle = np.abs(table.vertices[table.triangles][:, :, 2]).max(axis=1) < 3.0
    assert middle.sum() > 50
    assert not strip_rows(table)[1][middle].any()


def test_folds_between_finely_meshed_faces_are_no_row():
    """A cylinder in steps of 2 degrees that meets a cone at 20 degrees: no strip on either side."""
    top = 10.0 + 2.0 / math.tan(math.radians(20.0))
    m = trimesh.creation.revolve([(0, 0), (5, 0), (5, 10), (3, top), (0, top)], sections=180)
    table = build_edge_table(np.asarray(m.vertices, float), np.asarray(m.faces))
    assert (np.abs(np.degrees(table.alpha) - 20.0) < 0.1).sum() == 180
    turn, sag = strip_rows(table)
    assert not turn.any()
    assert not sag.any()


@pytest.mark.parametrize(("n", "noise"), [(12, 0.0), (16, 0.0), (23, 0.0), (16, 0.002)])
def test_a_coarse_pin_is_one_cylinder(n, noise):
    """Its vertices lie on a circle; the facets are 0.12 mm (``n`` = 12) and less inside it, more
    than the fit tolerance: 16 flat faces came out as a success."""
    V, T = _pin(n, 3.5, noise=noise)
    reg = find_regions(V, T, fit_tol_mm=0.05, facet_cap_mm=NO_CAP)
    assert Counter(k for k, _g in reg.fits.values()) == {"cylinder": 1, "plane": 2}
    ((_kind, g),) = [f for f in reg.fits.values() if f[0] == "cylinder"]
    assert g["R"] == pytest.approx(3.5, abs=max(1e-6, 2.0 * noise))


@pytest.mark.parametrize("n", [6, 8])
def test_a_polygon_bar_keeps_its_sides(n):
    reg = find_regions(*_pin(n, 3.5), fit_tol_mm=0.05, facet_cap_mm=NO_CAP)
    assert Counter(k for k, _g in reg.fits.values()) == {"plane": n + 2}
