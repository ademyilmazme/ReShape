"""An edge that the seam of a wall crosses is cut for both faces beside it (``kernel.seamcut``;
docs/architecture/42_large_exact_meshes.md)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.Geom import Geom_BSplineCurve
from OCC.Core.gp import gp_Pnt
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopExp import topexp
from scipy.interpolate import make_interp_spline

from reshape.kernel.seam import turns
from reshape.kernel.seamcut import SeamLine, cut_edge
from reshape.kernel.trims import trim_curve
from reshape.recon.bsurface import PERIODIC, FreeformSurface

WALL = {"p0": np.array([1.0, 2.0, 0.0]), "a": np.array([0.0, 0.0, 1.0]), "R": 4.0}


def _curve(P: np.ndarray) -> Geom_BSplineCurve:
    """The cubic through the points ``P``."""
    f = make_interp_spline(np.linspace(0.0, 1.0, len(P)), P, k=3)
    knots, mults = np.unique(f.t, return_counts=True)
    poles = TColgp_Array1OfPnt(1, len(f.c))
    k, m = TColStd_Array1OfReal(1, len(knots)), TColStd_Array1OfInteger(1, len(knots))
    for i, p in enumerate(f.c):
        poles.SetValue(i + 1, gp_Pnt(*p.tolist()))
    for i, (x, n) in enumerate(zip(knots.tolist(), mults.tolist(), strict=True)):
        k.SetValue(i + 1, x)
        m.SetValue(i + 1, n)
    return Geom_BSplineCurve(poles, k, m, 3)


def _round_the_wall(at: np.ndarray) -> np.ndarray:
    """Points at the places ``at`` round ``WALL`` (in turns from its x direction), going up."""
    t = 2.0 * np.pi * at
    return WALL["p0"] + np.c_[4.0 * np.cos(t), 4.0 * np.sin(t), np.linspace(0.0, 3.0, len(t))]


def _place(p) -> float:
    return float(turns("cylinder", WALL, np.array([p.Coord()]))[0])


def test_an_edge_meets_the_line_of_a_seam_at_one_place():
    curve = _curve(_round_the_wall(np.linspace(0.9, 1.2, 13)))  # (over the start of the turns)
    p = _round_the_wall(np.array([0.05]))[0]
    line = SeamLine.through(7, p, "cylinder", WALL)
    x = line.meets((1, 2, 3), curve, None, 0.01)
    assert abs((_place(curve.Value(x)) - line.at + 0.5) % 1.0 - 0.5) < 1e-12
    # one that starts where the seam does, or is closed, is not cut
    assert line.meets((1, 2, 7), curve, None, 0.01) is None
    assert line.meets((1, 2, 1), curve, None, 0.01) is None
    # nor one on the other side of the wall, or that goes back over the line
    other = SeamLine.through(7, _round_the_wall(np.array([0.55]))[0], "cylinder", WALL)
    assert other.meets((1, 2, 3), curve, None, 0.01) is None
    back = _curve(_round_the_wall(0.05 + 0.1 * np.array([-1.0, 0.5, 1, 0.5, -0.5, -1, 0.5, 2])))
    assert line.meets((1, 2, 3), back, None, 0.01) is None


@pytest.mark.parametrize(("before", "found"), [(0.005, False), (0.02, True)])
def test_a_piece_shorter_than_the_tolerance_is_not_cut_off(before, found):
    curve = _curve(_round_the_wall(np.linspace(0.0, 0.2, 13)))
    end = curve.Value(1.0)
    way = curve.DN(1.0, 1).Magnitude()
    p = curve.Value(1.0 - before / way)
    assert p.Distance(end) == pytest.approx(before, rel=0.05)
    line = SeamLine.through(7, np.array(p.Coord()), "cylinder", WALL)
    assert (line.meets((1, 2, 3), curve, None, 0.01) is not None) == found


def test_on_a_freeform_side_the_trimming_curve_tells_the_place():
    x = np.arange(97) / 96
    t = 2.0 * np.pi * x
    t[-1] = 0.0
    ring = make_interp_spline(x, np.c_[8.0 * np.cos(t), 4.0 * np.sin(t)], k=3, bc_type="periodic")
    poles = np.stack([np.c_[ring.c, np.full(len(ring.c), z)] for z in (0, 4, 8, 12)], axis=1)
    kv = np.r_[np.zeros(4), np.ones(4)]
    uv = np.array([[u, v] for u in np.arange(96) / 96 for v in (0.0, 0.3, 0.6, 1.0)])
    fs = FreeformSurface(poles, ring.t, kv, np.zeros((1, 3)), np.zeros((1, 2)), "tube",
                         closure=PERIODIC)  # fmt: skip
    fs = FreeformSurface(poles, ring.t, kv, fs.evaluate(*uv.T), uv, "tube", closure=PERIODIC)
    curve = _curve(fs.evaluate(np.mod(np.linspace(0.85, 1.15, 25), 1.0), np.linspace(0.4, 0.6, 25)))
    line = SeamLine.through(7, fs.evaluate(0.04, 0.0)[0], "bspline", {"surface": fs})
    assert line.at == pytest.approx(0.04)
    cut = line.meets((1, 2, 3), curve, trim_curve(fs, curve), 0.01)
    p = np.array(curve.Value(cut).Coord())
    assert fs.closest(p[None])[0][0, 0] == pytest.approx(0.04, abs=1e-6)
    assert line.meets((1, 2, 3), curve, None, 0.01) is None  # (the kernel makes the curve itself)


def test_the_parts_of_an_edge_keep_its_curve_and_share_their_vertices():
    curve = _curve(_round_the_wall(np.linspace(0.0, 0.3, 13)))
    ends = [BRepBuilderAPI_MakeVertex(curve.Value(x)).Vertex() for x in (0.0, 1.0)]
    parts = cut_edge(curve, [0.6, 0.25], *ends)
    ranges = []
    for e in parts:
        c, a, b = BRep_Tool.Curve(e)
        ranges.append((a, b))
        assert c.Value(0.5).Distance(curve.Value(0.5)) == 0.0
    assert ranges == [(0.0, 0.25), (0.25, 0.6), (0.6, 1.0)]
    corners = [(topexp.FirstVertex(e), topexp.LastVertex(e)) for e in parts]
    assert corners[0][0].IsSame(ends[0])
    assert corners[2][1].IsSame(ends[1])
    assert all(a[1].IsSame(b[0]) for a, b in zip(corners, corners[1:], strict=False))
    length = []
    for e in (*parts, *cut_edge(curve, [], *ends)):
        props = GProp_GProps()
        brepgprop.LinearProperties(e, props)
        length.append(props.Mass())
    assert sum(length[:3]) == pytest.approx(length[3], rel=1e-9)


def test_two_cuts_at_one_place_are_one():
    """The seams of the walls on both sides of an edge may meet it at one place but for rounding."""
    curve = _curve(_round_the_wall(np.linspace(0.0, 0.3, 13)))
    ends = [BRepBuilderAPI_MakeVertex(curve.Value(x)).Vertex() for x in (0.0, 1.0)]
    way = curve.DN(0.4, 1).Magnitude()
    for apart, parts in ((3e-9, 2), (8e-8, 2), (1e-5, 3)):
        assert len(cut_edge(curve, [0.4 + apart / way, 0.4], *ends)) == parts
