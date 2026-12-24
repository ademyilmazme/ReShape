"""A part read from a file with doubled edges keeps the solids that the file states: its bodies, the
cavities of them, and nothing that is only a surface."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCC.Core.BRepTools import BRepTools_ReShape
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_SHAPE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, topods

import reshape.api as api
from reshape.core.config import Mode3Options
from reshape.core.context import RunContext
from reshape.core.tolerance import ToleranceSpec
from reshape.kernel import ShapeHandle, analyzer_report, read_step, write_step
from reshape.kernel.preflight import open_edges
from reshape.kernel.queries import volume
from reshape.pipeline import Job, Status
from reshape.pipeline.mode3 import _stage_import, _State
from reshape.validation import evaluate_strict

BALL = 4.0 / 3.0 * math.pi


def _each(shape, kind, outside=TopAbs_SHAPE) -> list:
    out, ex = [], TopExp_Explorer(shape, kind, outside)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _box(corner, size):
    return BRepPrimAPI_MakeBox(gp_Pnt(*corner), *map(float, size)).Shape()


def _ball(at, r):
    return BRepPrimAPI_MakeSphere(gp_Pnt(*at), r).Shape()


def _cut(shape, *tools):
    for tool in tools:
        shape = BRepAlgoAPI_Cut(shape, tool).Shape()
    return shape


def _together(*shapes):
    whole, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(whole)
    for x in shapes:
        bld.Add(whole, x)
    return whole


def _doubled(shape, *which):
    """The shape; each of the faces ``which`` has a copy of its first edge, on the same vertices."""
    for k in which:
        face = _each(shape, TopAbs_FACE)[k]
        edge = topods.Edge(_each(face, TopAbs_EDGE)[0].Oriented(TopAbs_FORWARD))
        twin, bld = topods.Edge(edge.EmptyCopied()), BRep_Builder()
        for v in _each(edge, TopAbs_VERTEX):
            bld.Add(twin, v)
        bld.Range(twin, *BRep_Tool.Range(edge))
        in_face, in_shape = BRepTools_ReShape(), BRepTools_ReShape()
        in_face.Replace(edge, twin)
        in_shape.Replace(face, in_face.Apply(face))
        shape = in_shape.Apply(shape)
    return shape


BLOCK = _box((0, 0, 0), (30, 30, 30))
HOLLOW = _cut(BLOCK, _ball((15, 15, 15), 8.0))
TWO_CAVITIES = _cut(_box((0, 0, 0), (40, 25, 25)), _box((5, 5, 5), (10, 10, 10)),
                    _box((25, 5, 5), (10, 10, 10)))  # fmt: skip
SHEET = _each(_box((50, 0, 0), (5, 6, 7)), TopAbs_SHELL)[0]
SHEET_WITHIN = _each(_box((10, 10, 10), (5, 6, 7)), TopAbs_SHELL)[0]
HOLE = 27000.0 - BALL * 8.0**3


def _import(shape, folder):
    """The reference as the pipeline takes it from the file of ``shape``, and the issues."""
    write_step(shape, folder / "reference.step")
    options = Mode3Options(semantics="forward")
    ctx, state = RunContext(config=options), _State()
    job = Job(folder / "reference.step", folder / "n.csv", ToleranceSpec(0.1), options)
    _stage_import(job, ctx, state)
    return state.reference, [i.code for i in ctx.diagnostics.issues]


def _solids(shape) -> list[tuple[float, int]]:
    """Volume and number of shells of every solid."""
    return sorted((round(volume(ShapeHandle.from_shape(s, "body")), 3),
                   len(_each(s, TopAbs_SHELL))) for s in _each(shape, TopAbs_SOLID))  # fmt: skip


@pytest.mark.parametrize(("shape", "joints", "solids", "surfaces"), [
    (_doubled(HOLLOW, 0), 1, [(HOLE, 2)], 0),
    (_doubled(TWO_CAVITIES, 0), 1, [(23000.0, 3)], 0),
    (_doubled(TWO_CAVITIES, 7), 1, [(23000.0, 3)], 0),
    (_doubled(TWO_CAVITIES, 1, 7, 14), 3, [(23000.0, 3)], 0),
    (_doubled(_together(BLOCK, _ball((60, 0, 0), 5.0)), 0), 1,
     [(BALL * 125.0, 1), (27000.0, 1)], 0),
    # what lies in a cavity, or claims the place of another body, is a body all the same
    (_doubled(_together(HOLLOW, _ball((15, 15, 15), 4.0)), 0), 1,
     [(BALL * 64.0, 1), (HOLE, 2)], 0),
    (_doubled(_together(BLOCK, _ball((15, 15, 15), 8.0)), 0), 1,
     [(BALL * 512.0, 1), (27000.0, 1)], 0),
    (_doubled(_together(BLOCK, SHEET), 0), 1, [(27000.0, 1)], 1),
    (_doubled(_together(BLOCK, SHEET_WITHIN), 0), 1, [(27000.0, 1)], 1),
    (_doubled(_together(BLOCK, SHEET), 6), 1, [(27000.0, 1)], 1),
], ids=["outside", "outside of two cavities", "a cavity", "three edges", "two bodies",
        "a body in a cavity", "a body in another", "a surface", "a surface in a body",
        "an edge of a surface"])  # fmt: skip
def test_every_shell_is_where_the_file_has_it(shape, joints, solids, surfaces, tmp_path):
    """The kernel's reader takes an open shell out of its solid. Of the hollow block only the cavity
    was a solid then, with the block as a closed surface round it."""
    reference, issues = _import(shape, tmp_path)
    assert "REFERENCE.EDGES_JOINED" in issues
    assert open_edges(reference) == []
    assert _solids(reference.shape) == [(pytest.approx(v, abs=2e-3), n) for v, n in solids]
    assert len(_each(reference.shape, TopAbs_SHELL, TopAbs_SOLID)) == surfaces
    assert analyzer_report(reference).valid
    assert len(open_edges(read_step(tmp_path / "reference.step").handle)) == 2 * joints


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_a_file_of_closed_surfaces_gives_the_bodies_they_enclose(order, tmp_path):
    """A hollow block with a ball in it, stated as three surfaces, one of them turned."""
    walls = [*_each(HOLLOW, TopAbs_SHELL), *_each(_ball((15, 15, 15), 4.0), TopAbs_SHELL)]
    walls[1] = walls[1].Reversed()
    shape = _doubled(_together(*(walls[i] for i in order)), order.index(0))  # a face of the block
    reference, _issues = _import(shape, tmp_path)
    assert _solids(reference.shape) == [(pytest.approx(BALL * 64.0, abs=2e-3), 1),
                                        (pytest.approx(HOLE, abs=2e-3), 2)]  # fmt: skip
    assert analyzer_report(reference).valid


@pytest.mark.parametrize("other", [_box((25, 25, 25), (10, 10, 10)), _ball((5, 15, 15), 8.0), BLOCK,
                                   _box((30, 0, 0), (9, 30, 30))],  # fmt: skip
                         ids=["through a corner", "through a wall", "the same", "beside"])
def test_surfaces_that_meet_are_not_made_bodies(other, tmp_path):
    """A box with a corner in the block became a cavity of it that reaches out of the block. Both
    poles of the ball are in the block, so its vertices do not tell."""
    walls = [_each(x, TopAbs_SHELL)[0] for x in (BLOCK, other)]
    reference, _issues = _import(_doubled(_together(*walls), 0), tmp_path)
    assert _solids(reference.shape) == []
    assert evaluate_strict(reference, reference, criteria=("S3",)).failed() == ("S3",)


def test_a_body_that_is_no_solid_fails_and_a_surface_of_the_reference_does_not():
    def s3(shape, reference):
        a, b = (ShapeHandle.from_shape(x, "t") for x in (shape, reference))
        return evaluate_strict(a, b, criteria=("S3",)).criterion("S3")

    for lost in (SHEET, _each(_ball((60, 0, 0), 5.0), TopAbs_FACE)[0]):
        with_it = _together(BLOCK, lost)
        failed = s3(with_it, BLOCK)
        assert failed.status == "fail"
        assert failed.details["shells_in_no_solid"] == 1
        assert [i.code for i in failed.issues] == ["VALIDATION.SOLID_STRUCTURE"]
        kept = s3(with_it, with_it)
        assert kept.status == "pass"
        assert [i.code for i in kept.issues] == ["REFERENCE.SHEET_BODIES"]
    assert s3(BLOCK, BLOCK).issues == ()


def test_the_result_is_the_part_with_its_cavity(tmp_path, write_nodes):
    """It was reported as a success, and its one solid was the cavity."""
    write_step(_doubled(HOLLOW, 0), tmp_path / "hollow.step")
    g = np.linspace(0.0, 30.0, 6)
    a, b = (x.ravel() for x in np.meshgrid(g, g))
    X = np.unique(np.vstack([np.insert(np.c_[a, b], k, side, axis=1)
                             for k in range(3) for side in (0.0, 30.0)]), axis=0)  # fmt: skip
    t = np.arange(40.0)
    z = 1.0 - 2.0 * (t + 0.5) / 40.0
    turn, rim = t * 2.399963, np.sqrt(1.0 - z**2)
    X = np.vstack([X, 15.0 + 8.0 * np.c_[rim * np.cos(turn), rim * np.sin(turn), z]])
    csv = write_nodes(np.arange(1, len(X) + 1), X, np.tile([0.5, -0.3, 0.2], (len(X), 1)))
    r = api.morph_cad(tmp_path / "hollow.step", csv, tolerance=ToleranceSpec(0.1),
                      semantics="forward", output_dir=tmp_path / "job")  # fmt: skip
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    result = read_step(r.outputs["step"]).handle
    assert _solids(result.shape) == [(pytest.approx(HOLE, abs=0.01), 2)]
    assert len(result.index.faces) == 7
