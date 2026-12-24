"""The rounded rim of a shaft beside a face that stays faceted (report 39): the torus band between
a circle and a polygon. The kernel completes a band from its first wire on, so both orders are
tried."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepTools import BRepTools_WireExplorer
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Torus
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods

from reshape.kernel import analyzer_report, solid_report
from reshape.kernel.build import analytic_solid
from reshape.kernel.buildface import face_area, pick_face
from reshape.kernel.checks import face_status
from reshape.kernel.queries import volume

RC, H, R = 6.0, 10.0, 1.0  # cylinder, height, radius of the rounding
Z = np.array([0.0, 0.0, 1.0])


def _shaft(n: int, rows: int = 3):
    """A shaft whose upper rim is rounded: cylinder 0, torus 1, bottom 2, top 3."""
    a = 0.5 * np.pi * np.arange(rows + 1) / rows
    prof = np.r_[[[RC, 0.0]], np.c_[RC - R + R * np.cos(a), H - R + R * np.sin(a)]]
    t = 2.0 * np.pi * np.arange(n) / n
    V = np.array([[r * np.cos(x), r * np.sin(x), z] for r, z in prof for x in t])
    V = np.r_[V, [[0, 0, 0], [0, 0, H]]]
    T, L = [], []
    for k in range(len(prof) - 1):
        for i in range(n):
            p, q = k * n + i, k * n + (i + 1) % n
            T += [[p, q, q + n], [p, q + n, p + n]]
            L += [int(k > 0)] * 2
    last = (len(prof) - 1) * n
    for i in range(n):
        T += [[(i + 1) % n, i, len(V) - 2], [last + i, last + (i + 1) % n, len(V) - 1]]
        L += [2, 3]
    fits = {
        0: ("cylinder", {"p0": np.zeros(3), "a": Z, "R": RC}),
        1: ("torus", {"c": np.array([0.0, 0, H - R]), "a": Z, "R": RC - R, "r": R}),
        2: ("plane", {"n": Z, "d": 0.0}),
        3: ("plane", {"n": Z, "d": H}),
    }
    return V, np.array(T), np.array(L), fits


@pytest.mark.parametrize("n", [12, 24, 40])
@pytest.mark.parametrize("faceted", [None, 0, 3])
def test_the_rounding_is_built_whatever_is_faceted_beside_it(n, faceted):
    V, T, L, fits = _shaft(n)
    fits = {r: f for r, f in fits.items() if r != faceted}
    handle, info = analytic_solid(V, T, L, fits, sew_tolerance_mm=0.01)
    assert handle is not None, info.get("failed")
    assert analyzer_report(handle).valid
    solid = solid_report(handle)
    assert solid.n_solids == 1
    assert solid.far_point_outside
    assert handle.index.surface_type_counts()["torus"] == 1
    t = V[T]
    mesh = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0
    assert mesh < volume(handle) < 1.06 * mesh


def _all(shape, kind):
    ex = TopExp_Explorer(shape, kind)
    while ex.More():
        yield ex.Current()
        ex.Next()


def _notched_fillet(turn: float, lo, hi):
    """The rounding of radius 3 at the foot of a boss of radius 7 on a plate, whose outer rim a
    pocket cuts; ``turn``: where the seam of the boss runs."""
    x = gp_Dir(np.cos(turn), np.sin(turn), 0.0)
    plate = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -5), gp_Dir(0, 0, 1)), 30.0, 5.0)
    boss = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), x), 7.0, 10.0)
    s = BRepAlgoAPI_Fuse(plate.Shape(), boss.Shape()).Shape()
    fillet = BRepFilletAPI_MakeFillet(s)
    for e in map(topods.Edge, _all(s, TopAbs_EDGE)):
        c = BRepAdaptor_Curve(e)
        if c.GetType() == GeomAbs_Circle and abs(c.Circle().Radius() - 7.0) < 1e-9 \
                and abs(c.Circle().Location().Z()) < 1e-9:  # fmt: skip
            fillet.Add(3.0, e)
            break
    s = BRepAlgoAPI_Cut(fillet.Shape(), BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape())
    return next(f for f in map(topods.Face, _all(s.Shape(), TopAbs_FACE))
                if BRepAdaptor_Surface(f).GetType() == GeomAbs_Torus)  # fmt: skip


def _rims(face) -> list:
    """The two rims of a ring as an assembly has them: wires of edges without a curve on the
    surface, and no seam."""
    edges = []
    for w in _all(face, TopAbs_WIRE):
        ex = BRepTools_WireExplorer(topods.Wire(w), face)
        while ex.More():
            if not BRep_Tool.IsClosed(topods.Edge(ex.Current()), face):
                edges.append(topods.Edge(ex.Current()))
            ex.Next()
    out = []
    while edges:
        rim = [edges.pop(0)]
        while not (at := topexp.LastVertex(rim[-1], True)).IsSame(topexp.FirstVertex(rim[0], True)):
            k = next(i for i, e in enumerate(edges) if topexp.FirstVertex(e, True).IsSame(at))
            rim.append(edges.pop(k))
        wire = BRepBuilderAPI_MakeWire()
        for e in rim:
            c, a, b = BRep_Tool.Curve(e)
            new = BRepBuilderAPI_MakeEdge(c, topexp.FirstVertex(e), topexp.LastVertex(e), a, b)
            wire.Add(topods.Edge(new.Edge().Oriented(e.Orientation())))
        out.append(wire.Wire())
    return out


@pytest.mark.parametrize("turn", [0.0, 1.0, 4.0])
@pytest.mark.parametrize("box", [((8.5, -1.5, 0.0), (12.0, 1.5, 1.0)),
                                 ((-1.0, 8.0, -2.0), (2.0, 11.0, 0.7))])  # fmt: skip
def test_a_ring_whose_rim_is_cut_is_not_taken_for_the_rest_of_its_torus(turn, box):
    """SimJEB 205: the kernel reversed the first rim, whichever way it ran, and closed the other
    band of the torus; the fillet became a freeform face."""
    ring = _notched_fillet(turn, *box)
    rims, area = _rims(ring), abs(face_area(ring))
    inside = np.array([10.0 - 3.0 * np.cos(0.7), 0.0, 3.0 - 3.0 * np.sin(0.7)])
    assert len(rims) == 2
    for inward in (ring.Orientation() == TopAbs_REVERSED, ring.Orientation() != TopAbs_REVERSED):
        for wires in (rims, rims[::-1]):
            face = pick_face(BRep_Tool.Surface(ring), wires, inward, area, inside)
            assert face is not None
            assert abs(face_area(face)) == pytest.approx(area, rel=1e-6)
            assert not face_status(face)
