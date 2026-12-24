"""Mode 1 judges the entity tolerances of the solid it delivers (S6) as Modes 2 and 3 do: a corner
beside the ends of its edges is held together by a tolerance only."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from rsbench.deform import UniformExpansion, make_mode2_input

import reshape.pipeline.mode1 as M
from reshape import cli
from reshape.api import Status, reconstruct_mesh
from reshape.kernel import ShapeHandle
from reshape.kernel.facets import faceted_solid
from reshape_gui.summary import summary_lines, verdict_rows


@pytest.fixture
def box(tmp_path):
    path = tmp_path / "box.stl"
    make_mode2_input(BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape(), UniformExpansion(0.0, 10.0),
                     path, deflection_mm=0.1, angular_rad=0.5)  # fmt: skip
    return path


def _with_a_corner_off(monkeypatch, off_mm):
    """``reconstruct`` whose solid has one corner ``off_mm`` from the ends of its edges, as its
    tolerance says."""
    real = M.reconstruct

    def moved(*a, **k):
        handle, info, model = real(*a, **k)
        handle = handle.copy_for_update()
        v = handle.index.vertex(handle.index.vertices[0])
        p = np.array(BRep_Tool.Pnt(v).Coord()) + off_mm / np.sqrt(3.0)
        BRep_Builder().UpdateVertex(v, gp_Pnt(*p.tolist()), 1.05 * off_mm)
        return ShapeHandle.from_shape(handle.shape, "mode1"), info, model

    monkeypatch.setattr(M, "reconstruct", moved)


def _s6(run):
    found = run.report.sections["strict_validation"]["criteria"]
    return next(c for c in found if c["id"] == "S6")


def test_a_corner_off_its_edges_by_more_than_the_target_fails(box, monkeypatch):
    """This was a plain success, within the target."""
    _with_a_corner_off(monkeypatch, 0.15)
    run = reconstruct_mesh(box, tolerance="coarse")
    assert run.status is Status.FAILED
    assert run.report.verdicts["S6"] == _s6(run)["status"] == "fail"
    assert run.report.verdicts["result_class"] == "entity_tolerance_above_target"
    assert run.issues_with("VALIDATION.ENTITY_TOLERANCE_EXCEEDED")
    assert _s6(run)["details"]["vertex_max_mm"] > 0.1
    for lines in ("\n".join(cli._summary_lines(run)), "\n".join(summary_lines(run))):
        assert "deciding criterion: S6 (entity tolerances)" in lines
        assert "best tier passed: none" in lines


def test_a_tolerance_within_the_target_is_a_warning_and_limits_the_tier(box, monkeypatch):
    _with_a_corner_off(monkeypatch, 0.09)
    run = reconstruct_mesh(box, tolerance="coarse")
    assert run.status is Status.SUCCESS
    (warned,) = run.issues_with("VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE")
    assert "largest entity tolerance" in warned.message
    assert 0.05 < _s6(run)["details"]["vertex_max_mm"] < 0.1
    for lines in ("\n".join(cli._summary_lines(run)), "\n".join(summary_lines(run))):
        assert "best tier passed: coarse" in lines  # not standard, 0.05 mm


def test_a_sound_and_a_faceted_solid_are_judged_as_well(box, monkeypatch):
    run = reconstruct_mesh(box, tolerance="coarse")
    assert run.status is Status.SUCCESS
    assert ("S6", "entity tolerances", "pass") in verdict_rows(run)
    assert _s6(run)["details"]["limit_mm"] == pytest.approx(0.1)

    def faceted(V, T, **_k):
        info = {"level": "faceted", "fallback_reason": "the test", "analytic_build": {}}
        return faceted_solid(V, T), info, None

    monkeypatch.setattr(M, "reconstruct", faceted)
    run = reconstruct_mesh(box, tolerance="coarse")
    assert run.report.sections["reconstruction"]["level"] == "faceted"
    assert run.report.verdicts["S6"] == _s6(run)["status"] == "pass"
