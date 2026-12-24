"""What a run says of a reference that no solid can be made of, and of a result with visible kinks
(report 39)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Splitter
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.TopTools import TopTools_ListOfShape

from reshape.core.config import Mode3Options
from reshape.core.context import RunContext
from reshape.core.issues import Severity
from reshape.kernel import ShapeHandle
from reshape.pipeline import mode3
from reshape.pipeline.morph_path import _report_kinks


def _imported(monkeypatch, shape):
    """The issues of the import of ``shape`` as a reference."""
    handle = ShapeHandle.from_shape(shape, "part", prefix="ref")
    record = SimpleNamespace(name="part.step")
    monkeypatch.setattr(mode3, "read_step", lambda _path: SimpleNamespace(
        handle=handle, source=record, issues=(), source_unit="MM", source_unit_to_mm=1.0,
        flattened_locations=0, n_roots=1))  # fmt: skip
    ctx = RunContext(config=Mode3Options())
    mode3._stage_import(SimpleNamespace(reference="part.step"), ctx, mode3._State())
    return {i.code: i for i in ctx.diagnostics.issues}


def test_faces_inside_the_part_are_named_before_the_run(monkeypatch):
    """A box cut in two along a plane that stays in it: its four edges bound three faces each."""
    split = BRepAlgoAPI_Splitter()
    for add, box in (
        (split.SetArguments, BRepPrimAPI_MakeBox(20.0, 10.0, 5.0)),
        (split.SetTools, BRepPrimAPI_MakeBox(gp_Pnt(8, -5, -5), 40.0, 40.0, 40.0)),
    ):
        shapes = TopTools_ListOfShape()
        shapes.Append(box.Shape())
        add(shapes)
    split.Build()
    assert isinstance(split.Shape(), TopoDS_Compound)
    found = _imported(monkeypatch, split.Shape())
    issue = found["REFERENCE.NON_MANIFOLD_EDGE"]
    assert issue.severity is Severity.WARNING
    assert len(issue.entities) == 4
    assert "REFERENCE.OPEN_SHELL" not in found


def test_a_sound_reference_has_nothing_to_say(monkeypatch):
    found = _imported(monkeypatch, BRepPrimAPI_MakeBox(20.0, 10.0, 5.0).Shape())
    assert not [c for c in found if c.startswith("REFERENCE.")]


def test_kinks_at_smooth_edges_are_told_with_the_worst_first():
    ctx = RunContext(config=Mode3Options())
    _report_kinks(ctx, {"E1": 0.3, "E2": 1.0, "E3": float("nan")})
    assert not ctx.diagnostics.issues
    _report_kinks(ctx, {"E1": 1.2, "E2": 0.4, "E3": 7.5, "E4": float("nan")})
    (issue,) = ctx.diagnostics.issues
    assert issue.code == "MORPH.SMOOTH_EDGE_KINKED"
    assert issue.entities == ("E3", "E1")
    assert issue.measured == pytest.approx(7.5)
    assert "2 of 4 edges" in issue.message
