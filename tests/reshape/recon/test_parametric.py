"""Parametric feature history: recognition, OpenCascade replay and verification on exact parts.

Parts: an extruded plate (corner fillets, a circular pattern of through holes, a blind hole),
a revolved stepped shaft with a shoulder fillet, a revolved flange with a bore and a bolt
circle, and a block with a boss and crossing holes: two extrusions, or neither where the boss is
round below and oval above (imported base).
"""

from __future__ import annotations

import json
import math

import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeRevol,
    BRepPrimAPI_MakeWedge,
)
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.api import compare_step_solids, parametric_history
from reshape.ir import FeatureHistory
from reshape.kernel import ShapeHandle, write_step
from reshape.kernel.history_build import compare_solids, replay
from reshape.recon.parametric import build_history, write_outputs

TOL = 0.05


def _edges(shape, pred):
    out, exp = [], TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        e = topods.Edge(exp.Current())
        exp.Next()
        c = BRepAdaptor_Curve(e)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if pred(c, (p.X(), p.Y(), p.Z())) and not any(e.IsSame(o) for o in out):
            out.append(e)
    return out


def _fillet(shape, edges, r):
    mk = BRepFilletAPI_MakeFillet(shape)
    for e in edges:
        mk.Add(r, e)
    mk.Build()
    return mk.Shape()


def _cyl(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def _revolve(rz):
    poly = BRepBuilderAPI_MakePolygon()
    for r, z in rz:
        poly.Add(gp_Pnt(r, 0, z))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    ax = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeRevol(face, ax, 2 * math.pi).Shape()


def _solid(shape, name) -> ShapeHandle:
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    return ShapeHandle.from_shape(topods.Solid(exp.Current()), name)


def plate() -> ShapeHandle:
    """100 x 60 x 10 plate, vertical corner fillets r 5, six through holes d 6 on a circle of
    radius 20, one blind hole d 12 depth 5."""
    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 100.0, 60.0, 10.0).Shape()
    vertical = _edges(
        s, lambda c, p: c.GetType() == GeomAbs_Line and abs(c.Line().Direction().Z()) > 0.99
    )
    s = _fillet(s, vertical, 5.0)
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.3
        s = BRepAlgoAPI_Cut(
            s, _cyl(40 + 20 * math.cos(a), 30 + 20 * math.sin(a), -1, 3, 12)
        ).Shape()
    s = BRepAlgoAPI_Cut(s, _cyl(82, 45, 5, 6.0, 6)).Shape()
    return _solid(s, "plate")


def shaft() -> ShapeHandle:
    """Stepped shaft (radii 20, 12, 8) with an r 2 fillet at the inner shoulder."""
    s = _revolve([(0, 0), (20, 0), (20, 10), (12, 10), (12, 40), (8, 40), (8, 52), (0, 52)])
    sh = _edges(
        s,
        lambda c, p: (
            c.GetType() == GeomAbs_Circle
            and abs(p[2] - 10) < 1e-6
            and abs(math.hypot(p[0], p[1]) - 12) < 1e-6
        ),
    )
    return _solid(_fillet(s, sh, 2.0), "shaft")


def flange() -> ShapeHandle:
    """Revolved flange with a bore d 20 and five through holes d 8 on a circle of radius 36."""
    s = _revolve([(10, 0), (50, 0), (50, 8), (22, 8), (22, 25), (10, 25)])
    for k in range(5):
        a = 2 * math.pi * k / 5
        s = BRepAlgoAPI_Cut(s, _cyl(36 * math.cos(a), 36 * math.sin(a), -1, 4.0, 10)).Shape()
    return _solid(s, "flange")


def boss_block(boss: str = "cylinder") -> ShapeHandle:
    """Block with a boss, a vertical hole through boss and block and a horizontal cross hole. With a
    boss that is round below and oval above it is made neither of extrusions nor of revolutions."""

    def oval() -> object:
        loft = BRepOffsetAPI_ThruSections(True)
        for z, long, short in ((20.0, 8.0, 8.0), (30.0, 7.5, 6.0)):
            at = gp_Ax2(gp_Pnt(20, 15, z), gp_Dir(0, 0, 1))
            edge = BRepBuilderAPI_MakeEdge(gp_Elips(at, long, short)).Edge()
            loft.AddWire(BRepBuilderAPI_MakeWire(edge).Wire())
        return loft.Shape()

    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 30.0, 20.0).Shape()
    on_top = {
        "oval": oval,
        "cylinder": lambda: _cyl(20, 15, 20, 8.0, 10),
        "cone": lambda: BRepPrimAPI_MakeCone(
            gp_Ax2(gp_Pnt(20, 15, 20), gp_Dir(0, 0, 1)), 8.0, 6.0, 10.0
        ).Shape(),
        "pyramid": lambda: BRepPrimAPI_MakeWedge(  # 16 mm square below, 12 mm above
            gp_Ax2(gp_Pnt(12, 23, 20), gp_Dir(0, -1, 0), gp_Dir(1, 0, 0)), 16, 10, 16, 2, 2, 14, 14
        ).Shape(),
    }
    s = BRepAlgoAPI_Fuse(s, on_top[boss]()).Shape()
    s = BRepAlgoAPI_Cut(s, _cyl(20, 15, -1, 4.0, 40)).Shape()
    s = BRepAlgoAPI_Cut(s, _cyl(-1, 6, 8, 2.5, 50, d=(1, 0, 0))).Shape()
    return _solid(s, "boss_block")


@pytest.fixture(scope="module")
def plate_result():
    S = plate()
    return S, build_history(S, tolerance_mm=TOL)


def _kinds(h: FeatureHistory) -> list[str]:
    return [f.kind for f in h.features]


def test_plate_is_an_extrusion_with_fillets_holes_and_a_pattern(plate_result):
    _, res = plate_result
    h = res.history
    assert h.verified
    assert h.parametric
    assert h.base == "extrude"
    assert _kinds(h) == ["extrude", "fillet", "hole", "pattern_circular", "hole"]
    ext, fil, seed, pat, blind = h.features
    assert ext.params["distance"] == pytest.approx(10.0)
    assert [s.kind for s in ext.sketch.loops[0]] == ["line"] * 4
    assert len(ext.sketch.loops) == 1  # the holes and fillets are features, not profile
    assert fil.params["radius"] == pytest.approx(5.0)
    assert len(fil.params["edges"]) == 4
    assert seed.params["through"]
    assert seed.params["diameter"] == pytest.approx(6.0)
    assert pat.params["count"] == 6
    assert pat.params["seed"] == seed.id
    assert pat.params["angle_step_deg"] == pytest.approx(60.0)
    assert pat.params["axis_point"][:2] == pytest.approx([40.0, 30.0], abs=1e-6)
    assert not blind.params["through"]
    assert blind.params["diameter"] == pytest.approx(12.0)
    assert blind.params["depth"] == pytest.approx(5.0)
    assert h.verification["distance_mm"] < 1e-6
    assert h.verification["volume_rel_diff"] < 1e-9


def test_history_json_round_trip_and_files(plate_result, tmp_path):
    S, res = plate_result
    d = json.loads(res.history.to_json())
    assert d["format"] == "reshape.feature_history"
    assert d["units"] == "mm"
    assert d["verified"] is True
    again = FeatureHistory.from_json(res.history.to_json())
    assert json.loads(again.to_json()) == d
    rebuilt = replay(again)  # the JSON alone rebuilds the solid
    assert compare_solids(rebuilt, S)["distance_mm"] < 1e-6
    paths = write_outputs(res, tmp_path)
    assert paths["history"].is_file()
    assert paths["solid"].is_file()


def test_a_wrong_history_is_detected(plate_result):
    """The replay check discriminates: a hole 0.4 mm too large is far outside the tolerance."""
    S, res = plate_result
    d = res.history.to_dict()
    hole = next(f for f in d["features"] if f["kind"] == "hole" and not f["params"]["through"])
    hole["params"]["diameter"] += 0.4
    wrong = replay(FeatureHistory.from_dict(d))
    assert compare_solids(wrong, S)["distance_mm"] > TOL


def test_stepped_shaft_is_a_revolution_with_a_fillet():
    S = shaft()
    h = build_history(S, tolerance_mm=TOL).history
    assert h.verified
    assert h.base == "revolve"
    assert _kinds(h) == ["revolve", "fillet"]
    rev, fil = h.features
    assert rev.params["axis_direction"] == pytest.approx([0, 0, 1])
    assert rev.params["angle_deg"] == 360.0
    loop = rev.sketch.loops[0]
    assert len(loop) == 8
    assert all(s.kind == "line" for s in loop)
    assert fil.params["radius"] == pytest.approx(2.0)
    assert len(fil.params["edges"]) == 1
    assert h.verification["distance_mm"] < 1e-6


def test_flange_is_a_revolution_with_a_bore_and_a_bolt_circle():
    h = build_history(flange(), tolerance_mm=TOL).history
    assert h.verified
    assert h.base == "revolve"
    kinds = _kinds(h)
    assert kinds[0] == "revolve"
    assert kinds.count("pattern_circular") == 1
    pat = next(f for f in h.features if f.kind == "pattern_circular")
    assert pat.params["count"] == 5
    assert pat.params["angle_step_deg"] == pytest.approx(72.0)
    seed = next(f for f in h.features if f.id == pat.params["seed"])
    assert seed.params["diameter"] == pytest.approx(8.0)
    assert seed.params["through"]
    bore = [f for f in h.features if f.kind == "hole" and f.params["diameter"] > 19]
    assert len(bore) == 1
    assert bore[0].params["depth"] == pytest.approx(25.0)


def test_a_block_with_a_boss_is_two_extrusions_with_their_holes():
    h = build_history(boss_block(), tolerance_mm=TOL).history
    assert h.verified
    assert h.base == "extrude"
    assert _kinds(h) == ["extrude", "extrude", "hole", "hole"]
    assert [f.params["distance"] for f in h.features[:2]] == pytest.approx([20.0, 10.0])
    assert h.features[1].params["operation"] == "add"
    assert h.features[1].sketch.loops[0][0].radius == pytest.approx(8.0)


def test_a_boss_that_was_turned_is_a_revolution_of_its_own():
    h = build_history(boss_block("cone"), tolerance_mm=TOL).history
    assert h.verified
    assert _kinds(h) == ["extrude", "revolve", "hole", "hole"]
    assert h.features[1].params["operation"] == "add"


def test_a_block_with_a_pyramid_is_three_prisms_with_their_holes():
    """One has two sides of the pyramid in its outline; the other two are cut."""
    h = build_history(boss_block("pyramid"), tolerance_mm=TOL).history
    assert h.verified
    assert _kinds(h) == ["extrude", "extrude", "extrude", "hole", "hole"]
    assert [f.params.get("operation", "new") for f in h.features[:3]] == ["new", "cut", "cut"]
    assert h.verification["distance_mm"] < 1e-9


def test_a_part_that_is_neither_gets_an_imported_base_with_hole_features():
    S = boss_block("oval")
    res = build_history(S, tolerance_mm=TOL)
    h = res.history
    assert h.verified
    assert h.base == "imported"
    assert _kinds(h) == ["imported_body", "hole", "hole"]
    assert h.parametric  # the holes are features on the defeatured body
    assert h.features[0].evidence["defeatured"]
    assert set(h.files) == {"solid", "F1"}
    dirs = sorted(tuple(round(c) for c in f.params["direction"]) for f in h.features[1:])
    assert dirs == [(0, 0, -1), (1, 0, 0)] or dirs == [(-1, 0, 0), (0, 0, -1)]
    notes = h.verification["attempts"][0]["base_notes"]
    assert any("extrusion" in n for n in notes)
    assert any("revolution" in n for n in notes)


@pytest.mark.slow
def test_api_reads_a_step_and_writes_the_history(tmp_path):
    step = tmp_path / "shaft.step"
    write_step(shaft(), step)
    h = parametric_history(step, tolerance="standard", output_dir=tmp_path / "out")
    assert h.verified
    assert h.base == "revolve"
    saved = json.loads((tmp_path / "out" / "feature_history.json").read_text(encoding="utf-8"))
    assert saved["verified"]
    assert saved["features"][0]["kind"] == "revolve"
    c = compare_step_solids(tmp_path / "out" / "feature_history_solid.step", step)
    assert c["n_solids"] == 1
    assert c["distance_mm"] < 1e-6


def pocket_plate() -> ShapeHandle:
    """80 x 50 x 12 plate with a 30 x 20 pocket (depth 5, corner radius 3), a slot of width 8
    (depth 4) and a through hole d 6."""
    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 80.0, 50.0, 12.0).Shape()
    s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeBox(gp_Pnt(8, 8, 7), 30.0, 20.0, 6.0).Shape()).Shape()

    def pocket_corner(c, p):
        return (
            c.GetType() == GeomAbs_Line
            and abs(c.Line().Direction().Z()) > 0.99
            and p[0] in (8.0, 38.0)
            and p[1] in (8.0, 28.0)
        )

    s = _fillet(s, _edges(s, pocket_corner), 3.0)
    slot = BRepPrimAPI_MakeBox(gp_Pnt(50, 30, 8), 16.0, 8.0, 5.0).Shape()
    for x in (50.0, 66.0):
        slot = BRepAlgoAPI_Fuse(slot, _cyl(x, 34, 8, 4.0, 5)).Shape()
    s = BRepAlgoAPI_Cut(s, slot).Shape()
    s = BRepAlgoAPI_Cut(s, _cyl(60, 12, -1, 3.0, 14)).Shape()
    unify = ShapeUpgrade_UnifySameDomain(s, True, True, False)
    unify.Build()  # one floor face per pocket, as a modelled or reconstructed part has
    return _solid(unify.Shape(), "pocket_plate")


def test_pockets_and_a_slot_are_extruded_cuts_of_their_floor_profile():
    h = build_history(pocket_plate(), tolerance_mm=TOL).history
    assert h.verified
    assert h.base == "extrude"
    assert _kinds(h) == ["extrude", "pocket", "pocket", "hole"]
    pockets = [f for f in h.features if f.kind == "pocket"]
    depths = sorted(round(f.params["depth"], 6) for f in pockets)
    assert depths == [4.0, 5.0]
    shapes = sorted(sorted(s.kind for s in f.sketch.loops[0]) for f in pockets)
    assert shapes == sorted([["arc", "arc", "line", "line"], ["arc"] * 4 + ["line"] * 4])
    assert all(f.sketch.plane.normal == pytest.approx((0, 0, 1)) for f in pockets)
    assert h.verification["distance_mm"] < 1e-6


def test_a_faceted_solid_is_imported_as_it_is(monkeypatch):
    import reshape.recon.parametric as P

    monkeypatch.setattr(P, "MAX_FACES", 5)  # a box has 6 faces: treated like a faceted solid
    S = _solid(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "box")
    res = P.build_history(S, tolerance_mm=TOL)
    h = res.history
    assert _kinds(h) == ["imported_body"]
    assert not h.parametric
    assert h.verification["imported_input"]
    assert "faceted" in h.source["not_parametrised"]
    assert res.solid is S
