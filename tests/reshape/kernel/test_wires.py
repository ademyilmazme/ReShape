"""Wires of edges much shorter than the tolerance of their vertices, and a wall that closes round
on the edges it was made on (``kernel.wires``; docs/architecture/42_large_exact_meshes.md)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.Geom import Geom_Circle, Geom_CylindricalSurface
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from scipy.interpolate import make_interp_spline

from reshape.kernel import build
from reshape.kernel.build import analytic_solid
from reshape.kernel.buildface import region_face
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.facearea import integral
from reshape.kernel.facets import Facets
from reshape.kernel.tangency import Moved
from reshape.kernel.wires import closed_wire, on_own_edges
from reshape.recon.bsurface import PERIODIC, FreeformSurface

SMALL = 0.004 * np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
LOOSE = 0.06  # mm: the distance of a surface beside these corners


def _loose(vertex):
    BRep_Builder().UpdateVertex(vertex, LOOSE)
    return vertex


def _ring():
    """The four edges of ``SMALL``, whose vertices all have the tolerance ``LOOSE``."""
    v = [_loose(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex()) for p in SMALL.tolist()]
    return v, [BRepBuilderAPI_MakeEdge(v[i], v[(i + 1) % 4]).Edge() for i in range(4)]


def _places(vertices) -> np.ndarray:
    return np.array([BRep_Tool.Pnt(v).Coord() for v in vertices])


def test_edges_that_share_their_vertices_make_a_wire_and_move_nothing():
    v, edges = _ring()
    wire = closed_wire(edges)
    assert wire is not None
    assert wire.Closed()
    assert wire.NbChildren() == 4
    assert np.array_equal(_places(v), SMALL)


def test_the_kernels_own_way_moves_vertices_that_are_closer_than_their_tolerance():
    """Why this module is there; when this fails, the kernel has changed."""
    v, edges = _ring()
    maker = BRepBuilderAPI_MakeWire()
    for e in edges:
        maker.Add(e)
    assert np.abs(_places(v) - SMALL).max() > 1e-3


def test_edges_that_do_not_follow_one_another_are_no_wire():
    _v, edges = _ring()
    assert closed_wire([]) is None
    assert closed_wire(edges[:3]) is None  # open
    assert closed_wire([edges[0], edges[2], edges[1], edges[3]]) is None
    assert closed_wire([e.Reversed() for e in edges]) is None
    assert closed_wire([e.Reversed() for e in reversed(edges)]) is not None


@pytest.mark.parametrize("corners", [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (0, 1, 2, 3)])
def test_facets_beside_loose_corners_keep_their_edges(corners):
    """Both triangles of a square of 0.004 mm: the surface beside it made some vertices loose."""
    facets = Facets(SMALL)
    for v in corners:
        _loose(facets.vertex(v))
    faces = facets.faces(0, 1, 2) + facets.faces(0, 2, 3)
    assert len(faces) == 2
    assert np.array_equal(_places(facets.vtx[i] for i in range(4)), SMALL)
    assert len(facets.edges) == 5


RADIUS, HIGH = 4.0, 12.0  # of a round bar


def _edges(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        out.append(topods.Edge(ex.Current()))
        ex.Next()
    return out


def test_a_wall_with_a_seam_gets_the_edges_back_that_it_was_made_on():
    rims = []
    for z, back in ((0.0, False), (HIGH, True)):
        circle = gp_Circ(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), RADIUS)
        edge = BRepBuilderAPI_MakeEdge(circle).Edge()
        rims.append(closed_wire([topods.Edge(edge.Reversed()) if back else edge]))
    face = region_face(Geom_CylindricalSurface(gp_Ax3(), RADIUS), rims, False)
    own = [e for w in rims for e in _edges(w)]
    # the kernel copied both (when this fails, it has changed, and ``on_own_edges`` can go)
    assert not any(e.IsSame(o) for e in _edges(face) for o in own)
    again = on_own_edges(face, rims)
    assert all(sum(e.IsSame(o) for e in _edges(again)) == 1 for o in own)
    assert len(_edges(again)) == len(_edges(face)) == 4  # (with the seam, twice)
    assert integral(again) == pytest.approx(2.0 * np.pi * RADIUS * HIGH)
    # and one that has them already stays as it is
    assert on_own_edges(again, rims).IsSame(again)


def _rim(z: float, starts, back: bool):
    """The circle of the bar at ``z`` in arcs that begin at the angles ``starts`` (degrees)."""
    circle = Geom_Circle(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), RADIUS)
    a = np.radians([*starts, starts[0] + 360.0])
    v = [BRepBuilderAPI_MakeVertex(circle.Value(t)).Vertex() for t in a[:-1].tolist()]
    e = [BRepBuilderAPI_MakeEdge(circle, v[i], v[(i + 1) % len(v)], a[i], a[i + 1]).Edge()
         for i in range(len(v))]  # fmt: skip
    return closed_wire([topods.Edge(x.Reversed()) for x in e[::-1]] if back else e)


@pytest.mark.parametrize("starts", [(20.0, 200.0), (0.0, 120.0, 240.0)])
def test_the_edges_beside_one_that_the_seam_cuts_are_given_back_too(starts):
    """The kernel puts new vertices at the ends of an edge that it cuts, and the whole edges beside
    it end there."""
    rims = [_rim(0.0, starts, False), _rim(HIGH, (10.0, 100.0, 190.0, 280.0), True)]
    face = region_face(Geom_CylindricalSurface(gp_Ax3(), RADIUS), rims, False)
    own = [e for w in rims for e in _edges(w)]
    again = _edges(on_own_edges(face, rims))
    cut = [o for o in own if not any(e.IsSame(o) for e in again)]
    assert len(cut) == 1  # the seam begins at a corner of one rim and cuts an arc of the other
    assert integral(on_own_edges(face, rims)) == pytest.approx(2.0 * np.pi * RADIUS * HIGH)
    corners = {hash(v) for e in own for v in (topexp.FirstVertex(e), topexp.LastVertex(e))}
    new = {hash(v) for e in again for v in (topexp.FirstVertex(e), topexp.LastVertex(e))} - corners
    assert len(new) == 1  # where it cuts it


def _tube(radius: float) -> FreeformSurface:
    """A round wall as a freeform side that closes smoothly."""
    x = np.arange(65) / 64
    t = 2.0 * np.pi * x
    t[-1] = 0.0
    ring = make_interp_spline(x, radius * np.c_[np.cos(t), np.sin(t)], k=3, bc_type="periodic")
    z = np.linspace(-1.0, HIGH + 1.0, 4)
    poles = np.stack([np.c_[ring.c, np.full(len(ring.c), h)] for h in z], axis=1)
    kv = np.r_[np.zeros(4), np.ones(4)]
    uv = np.array([[u, v] for u in np.arange(64) / 64 for v in np.linspace(0.0, 1.0, 9)])
    bare = FreeformSurface(poles, ring.t, kv, np.zeros((1, 3)), np.zeros((1, 2)), "tube",
                           closure=PERIODIC)  # fmt: skip
    return FreeformSurface(poles, ring.t, kv, bare.evaluate(*uv.T), uv, "tube", closure=PERIODIC)


def _bar_with_a_patch(off: float, n: int = 96, m: int = 36):
    """The mesh of a round bar, a rectangular patch of its wall a region of its own. The patch is
    fitted by the cylinder it is, the rest by a freeform side ``off`` mm outside."""
    turn, z = 2.0 * np.pi * np.arange(n) / n, np.linspace(0.0, HIGH, m + 1)
    V = [(RADIUS * np.cos(a), RADIUS * np.sin(a), h) for h in z for a in turn]
    T, labels, (low, high) = [], [], ((m + 1) * n, (m + 1) * n + 1)
    for i in range(m):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            T += [(p, q, q + n), (p, q + n, p + n)]
            labels += [2 if 12 <= i < 20 <= j < 32 else 3] * 2
    for j in range(n):
        T += [(low, (j + 1) % n, j), (high, m * n + j, m * n + (j + 1) % n)]
        labels += [0, 1]
    up = np.array([0.0, 0.0, 1.0])
    fits = {0: ("plane", {"n": -up, "d": 0.0}), 1: ("plane", {"n": up, "d": HIGH}),
            2: ("cylinder", {"p0": np.zeros(3), "a": up, "R": RADIUS}),
            3: ("bspline", {"surface": _tube(RADIUS + off)})}  # fmt: skip
    return np.array([*V, (0, 0, 0), (0, 0, HIGH)], float), np.array(T), np.array(labels), fits


@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("off", [0.02, 0.04])
def test_the_trimming_curves_of_a_closed_wall_are_those_made_for_its_edges(monkeypatch, off, many):
    """Its edge with the patch follows the mesh, off the wall. Sewing made the trimming curve anew
    there, 0.0034 mm from the trace of the edge."""
    if many:
        monkeypatch.setattr(build, "MANY", 0)
    V, T, labels, fits = _bar_with_a_patch(off)
    moved = Moved()
    moved.sagitta_mm = 1e-3
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    assert analyzer_report(solid).valid
    assert closure_report(solid).free_edges == ()
    fs, faces = fits[3][1]["surface"], [solid.index.face(f) for f in solid.index.faces]
    wall, = (f for f in faces if BRep_Tool.Surface(f).DynamicType().Name() == "Geom_BSplineSurface")
    surface, t = BRep_Tool.Surface(wall), np.linspace(0.0, 1.0, 101)
    apart = []
    for edge in _edges(wall):
        flat, a, b = BRep_Tool.CurveOnSurface(edge, wall)
        curve = BRep_Tool.Curve(edge)[0]
        trace = [surface.Value(*flat.Value(x).Coord()).Coord() for x in (a + (b - a) * t).tolist()]
        X = np.array([curve.Value(x).Coord() for x in (a + (b - a) * t).tolist()])
        nearest = fs.evaluate(*fs.closest(X)[0].T)
        assert np.linalg.norm(trace - nearest, axis=1).max() < 3e-4
        apart.append(np.linalg.norm(X - nearest, axis=1).max())
    assert max(apart) > 0.4 * off
