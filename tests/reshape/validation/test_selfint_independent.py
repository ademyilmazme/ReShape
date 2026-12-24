# ruff: noqa: PT018, PT011
"""S4: the independent three-valued self-intersection check (frozen rule of the S4 study)."""

from __future__ import annotations

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, topods

from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.kernel import ShapeHandle, inject_fault
from reshape.kernel.convert import nurbs_convert
from reshape.validation import SIParams, evaluate_strict, independent_check
from reshape.validation.selfint_rel import RelativeS4, relative_check

TC = ToleranceContext.from_spec(ToleranceSpec.tier("engineering"), InputCharacteristics(30.0, 50.0))
FAULT = RuntimeError("OpenCASCADE Error [Standard_Failure]: forced by the test")


def _box(origin=(0, 0, 0), size=(10, 8, 6)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), *size).Shape()


def _pinned_box():
    """A box with a slanting pin through its top: planes, a cylinder, lines, circles, ellipses."""
    pin = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 4, 3), gp_Dir(0.2, 0.1, 1)), 2.0, 9.0).Shape()
    return ShapeHandle.from_shape(BRepAlgoAPI_Fuse(_box(), pin).Shape(), "p")


def _overlapping_boxes():
    shell = TopoDS_Shell()
    b = BRep_Builder()
    b.MakeShell(shell)
    for shp in (_box(), _box(origin=(5, 4, 3))):
        ex = TopExp_Explorer(shp, TopAbs_FACE)
        while ex.More():
            b.Add(shell, topods.Face(ex.Current()))
            ex.Next()
    return BRepBuilderAPI_MakeSolid(shell).Solid()


def test_valid_box_is_clear_with_a_positive_margin():
    r = independent_check(ShapeHandle.from_shape(_box(), "b"))
    assert r["verdict"] == "clear" and r["margin_mm"] >= SIParams().clear_margin
    assert r["params"] == SIParams().to_dict() and r["level"] == 0


def test_converted_sphere_is_clear_and_a_kernel_flag_is_a_logged_false_positive():
    h = nurbs_convert(ShapeHandle.from_shape(BRepPrimAPI_MakeSphere(15.0).Shape(), "s")).handle
    s4 = evaluate_strict(h, h, TC, criteria=("S4",)).criterion("S4")
    assert s4.passed and s4.details["verdict"] == "clear"
    codes = [i.code for i in s4.issues]
    if s4.details["kernel"]["state"] == "flagged":  # the study's NurbsConvert sphere case
        assert codes == ["VALIDATION.KERNEL_SI_FALSE_POSITIVE"]
    else:
        assert codes == []


def test_intersecting_solid_has_a_verified_witness():
    r = independent_check(ShapeHandle.from_shape(_overlapping_boxes(), "x"))
    assert r["verdict"] == "intersecting" and r["witnesses"]
    assert all(w.get("witness") is not None for w in r["witnesses"])


QUERIES = ("topology_index", "vertex_positions", "corners", "bounding_box", "face_boxes",
           "selfint_sampling", "selfint_adjacency", "entity_tolerances", "face_vertices",
           "edge_pieces", "bezier_patches")  # fmt: skip


@pytest.mark.parametrize("fault_at", QUERIES)
def test_kernel_failure_makes_s4_inconclusive_never_clear(fault_at):
    h = _pinned_box()  # (a box alone is judged by its polygons, without most of these queries)
    splines = nurbs_convert(_pinned_box()).handle
    with inject_fault(fault_at, FAULT):
        s4 = evaluate_strict(h, h, TC, criteria=("S4",)).criterion("S4")
        rel = relative_check(splines, RelativeS4("morph", splines, splines))
    assert s4.status == "inconclusive" and not s4.passed
    assert [i.code for i in s4.issues] == ["VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE"]
    assert rel["verdict"] == "inconclusive"


def test_the_part_of_the_failures_is_clear_without_them():
    h = _pinned_box()
    assert evaluate_strict(h, h, TC, criteria=("S1", "S4")).outcome == "pass"
    splines = nurbs_convert(h).handle
    assert relative_check(splines, RelativeS4("morph", splines, splines))["verdict"] == "clear"


@pytest.mark.slow
@pytest.mark.parametrize("fault_at", ["selfint_exact_distance"])
def test_failure_in_an_exact_query_is_inconclusive(fault_at):
    h = ShapeHandle.from_shape(_overlapping_boxes(), "x")
    with inject_fault(fault_at, FAULT):
        r = independent_check(h)
    assert r["verdict"] in ("inconclusive", "intersecting")  # never clear without the query
    assert r["verdict"] != "clear"
