"""Fillets as connected chains, taken off in rounds: small ones along large ones, rounded rims of
holes, rounded ends that are no fillets, corners that stay in the sketch, and turned parts."""

from __future__ import annotations

import math

import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle
from reshape.kernel.feature_geom import describe_solid
from reshape.recon.parametric import build_history
from reshape.recon.parametric_fillets import WAITS, find_fillets

TOL = 0.05


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def cut(shape, *tools):
    for t in tools:
        shape = BRepAlgoAPI_Cut(shape, t).Shape()
    return shape


def rounded(shape, radius, where):
    """``shape`` with the edges rounded whose end points all pass ``where``."""
    mk, seen = BRepFilletAPI_MakeFillet(shape), []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        c = BRepAdaptor_Curve(edge)
        a, b = c.FirstParameter(), c.LastParameter()
        if all(where(*c.Value(t).Coord()) for t in (a, 0.5 * (a + b), b)):
            if not any(edge.IsSame(e) for e in seen):
                seen.append(edge)
                mk.Add(radius, edge)
    return mk.Shape()


def vertical_at(*corners):
    def there(x, y, z):
        return any(abs(x - u) < 1e-6 and abs(y - v) < 1e-6 for u, v in corners)

    return there


def history_of(shape, tol=TOL):
    h = build_history(ShapeHandle.from_shape(shape, "test"), tolerance_mm=tol).history
    assert h.verified
    assert h.verification["distance_mm"] < 1e-5
    assert list(h.verification["volumes_mm3"]) == [f.id for f in h.features]
    return h


def kinds(history):
    return [f.kind for f in history.features]


def segments(feature):
    return [sorted(s.kind for s in loop) for loop in feature.sketch.loops]


def lid():
    """A 50 x 30 x 8 block, its upright edges rounded with r 5, then its top rim with r 1."""
    s = rounded(box(0, 0, 0, 50, 30, 8), 5.0, vertical_at((0, 0), (50, 0), (0, 30), (50, 30)))
    return rounded(s, 1.0, lambda x, y, z: abs(z - 8) < 1e-6)


def test_a_fillet_along_a_larger_one_goes_first():
    F, E = describe_solid(ShapeHandle.from_shape(lid(), "lid"))
    now, later = find_fillets(F, E, TOL, 0.05 * TOL)
    assert [(round(f.radius, 6), len(f.faces)) for f in now] == [(1.0, 8)]
    assert [r["reason"] for r in later] == [WAITS] * 4


def test_a_lid_is_an_extrusion_with_two_fillets_the_large_one_first():
    h = history_of(lid())
    assert kinds(h) == ["extrude", "fillet", "fillet"]
    assert segments(h.features[0]) == [["line"] * 4]
    assert [round(f.params["radius"], 6) for f in h.features[1:]] == [5.0, 1.0]
    assert [len(f.params["edges"]) for f in h.features[1:]] == [4, 8]


def test_a_hole_with_a_rounded_rim_is_a_hole_as_deep_as_the_plate():
    s = rounded(cut(box(0, 0, 0, 40, 40, 10), cylinder(20, 20, -1, 6, 12)), 1.5,
                lambda x, y, z: abs(z - 10) < 1e-6 and math.hypot(x - 20, y - 20) < 7)  # fmt: skip
    h = history_of(s)
    assert kinds(h) == ["extrude", "hole", "fillet"]
    assert h.features[1].params["depth"] == pytest.approx(10.0)
    assert h.features[1].params["through"]
    assert h.features[2].params["edges"][0]["closed"]


def test_a_rounded_end_is_no_fillet():
    """The slot's ends turn by 180 degrees: they stay arcs of the sketch, the corners do not."""
    slot = BRepAlgoAPI_Fuse(box(15, 8, -1, 10, 4, 10), cylinder(15, 10, -1, 2, 10)).Shape()
    slot = BRepAlgoAPI_Fuse(slot, cylinder(25, 10, -1, 2, 10)).Shape()
    plate = rounded(box(0, 0, 0, 40, 20, 8), 3.0, vertical_at((0, 0), (40, 20)))
    h = history_of(cut(plate, slot))
    assert kinds(h) == ["extrude", "fillet"]
    assert segments(h.features[0]) == [["line"] * 4, ["arc", "arc", "line", "line"]]
    assert len(h.features[1].params["edges"]) == 2
    assert sum("rounded end" in r["reason"] for r in h.rejected) == 2


def test_a_strip_of_a_shaft_between_two_facets_is_no_fillet():
    """A mesh leaves such strips: tangent to a plane on either side, and round by six degrees."""
    slope = 60.0 * math.tan(math.radians(6.6))
    outline = BRepBuilderAPI_MakePolygon()
    for x, z in ((-60, -40), (60, -40), (60, -slope), (0, 0), (-60, 0)):
        outline.Add(gp_Pnt(x, 0, z))
    outline.Close()
    side = BRepBuilderAPI_MakeFace(outline.Wire()).Face()
    bar = BRepPrimAPI_MakePrism(side, gp_Vec(0, 30, 0)).Shape()
    strip = rounded(bar, 17.5, lambda x, y, z: abs(x) < 1e-9 and abs(z) < 1e-9)
    F, E = describe_solid(ShapeHandle.from_shape(strip, "strip"))
    assert [f.kind for f in F].count("cylinder") == 1
    fillets, others = find_fillets(F, E, TOL, TOL)
    assert fillets == []
    assert "turns by 6.6 degrees: there is no edge to round" in others[0]["reason"]


def test_equal_corners_of_a_window_are_all_fillets_or_all_arcs():
    corners = [(10.0, 8.0), (34.0, 8.0), (10.0, 28.0)]
    outline = BRepBuilderAPI_MakePolygon()
    for x, y in corners:
        outline.Add(gp_Pnt(x, y, -1.0))
    outline.Close()
    face = BRepBuilderAPI_MakeFace(outline.Wire()).Face()
    window = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 8)).Shape()
    h = history_of(cut(box(0, 0, 0, 50, 40, 6), rounded(window, 2.0, vertical_at(*corners))))
    arcs = sum(s.kind == "arc" for loop in h.features[0].sketch.loops for s in loop)
    edges = sum(len(f.params["edges"]) for f in h.features if f.kind == "fillet")
    assert (arcs, edges) in ((3, 0), (0, 3))


def test_a_fillet_that_cannot_go_leaves_the_others():
    """A bar rounded on one side as far as it is thick, which is no fillet, and with one of its
    upright edges rounded, which is one."""
    s = rounded(box(0, 0, 0, 40, 20, 6), 4.0, vertical_at((0, 20)))
    s = BRepAlgoAPI_Fuse(s, cylinder(0, 0, 3, 3, 40, (1, 0, 0))).Shape()
    h = history_of(s)
    assert "fillet" in kinds(h)
    assert [f.params["radius"] for f in h.features if f.kind == "fillet"] == [pytest.approx(4.0)]


def stub(z, r, h):
    return cylinder(0, 0, z, r, h)


def test_a_part_turned_throughout_is_a_revolution():
    s = cut(stub(0, 12, 30), stub(-1, 7, 21), stub(-1, 2, 40))
    s = rounded(s, 1.0, lambda x, y, z: abs(math.hypot(x, y) - 12) < 1e-6 and z in (0.0, 30.0))
    h = history_of(s)
    assert kinds(h)[0] == "revolve"
    assert segments(h.features[0]) == [["line"] * 4]
    assert sorted(kinds(h)[1:]) == ["fillet", "hole", "hole"]


def test_a_washer_is_an_extruded_disc_with_a_hole():
    h = history_of(cut(stub(0, 12, 3), stub(-1, 5, 5)))
    assert kinds(h) == ["extrude", "hole"]
    assert segments(h.features[0]) == [["circle"]]
