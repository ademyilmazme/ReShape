"""Trimming curves of a solved face that lie beside the edges they belong to (report 39, 4.3)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.geometry.bspline import clamp_and_elevate
from reshape.kernel import ShapeHandle, analyzer_report, vertex_positions
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.kernel.settle import solved_trims
from reshape.kernel.update import update_geometry
from reshape.pipeline.morph_path import _update_round
from reshape.surfnet import Clearance, Skeleton, SolvedEdge

SLIP = 0.1  # mm: how far the inner poles of the top face are moved along it


@pytest.fixture(scope="module")
def slipped():
    """A drilled plate whose edges stay where they are, and its top face solved with points that
    have slid along the plane: ``(model, skeleton, patches, number of the top face)``."""
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15, 10, -1), gp_Dir(0, 0, 1)), 4.0, 12.0)
    cut = BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape(), hole.Shape()).Shape()
    model = nurbs_convert(ShapeHandle.from_shape(cut, "drilled"))
    V, faces = vertex_positions(model.handle), model.handle.index.edge_faces
    edges = {e: SolvedEdge(e, faces[e], c.a, c.b, c.v0, c.v1, c.curve, 0.0, 0.0, {})
             for e, c in edge_curves(model).items() if c.curve is not None}  # fmt: skip
    still = Skeleton(V, np.zeros(len(V)), ({},) * len(V), edges, Clearance({}, V), 1e-3)
    top = next(k for k, p in enumerate(model.patches) if p.poles[..., 2].min() > 9.99)
    patch = clamp_and_elevate(model.patches[top], 3)
    poles = patch.poles.copy()
    poles[1:-1, 1:-1, 0] += SLIP
    patches = list(model.patches)
    patches[top] = patch.with_poles(poles)
    return model, still, tuple(patches), top


def _updated(slipped, trims):
    model, still, patches, _ = slipped
    return update_geometry(model, patches, still, fit_tol_mm=1e-5, trims=trims)


def test_an_edge_on_its_face_gets_a_trimming_curve_there(slipped):
    """The surface is right and the edge lies on it: only the trimming curve is 0.05 mm beside."""
    model, still, patches, top = slipped
    trims, gaps, longer = solved_trims(model, still, patches, {top})
    before, after = gaps[top]
    assert before == pytest.approx(0.56 * SLIP, rel=0.1)
    assert after < 1e-3
    assert not longer
    ((rim, face),) = trims  # the outer edges are where their trimming curves are
    assert face == top
    old, new = _updated(slipped, {}), _updated(slipped, trims)
    assert old.edge_tolerance[rim] > 0.5 * SLIP
    assert max(new.edge_tolerance.values()) < 1e-3
    assert new.vertex_tolerance.max() < 1e-3
    assert new.report["trimming_curves_renewed"] == [(rim + 1, top + 1)]
    assert analyzer_report(new.handle).valid


def test_a_face_that_misses_nothing_keeps_its_trimming_curves(slipped):
    model, still, patches, top = slipped
    others = set(range(len(patches))) - {top}
    assert solved_trims(model, still, patches, others) == ({}, {}, {})
    assert solved_trims(model, still, patches, set()) == ({}, {}, {})


def _crossing(trims):
    """The trimming curve made one that crosses the outline of its face."""
    ((use, trim),) = trims.items()
    middle = trim.poles.mean(axis=0)
    return {use: trim.with_poles(middle + 3.0 * (trim.poles - middle))}  # 12 mm on 20 mm


@pytest.mark.parametrize("refused", [False, True])
def test_the_report_has_the_gap_with_the_curves_that_are_used(slipped, refused):
    model, still, patches, top = slipped
    trims, gaps, _ = solved_trims(model, still, patches, {top})
    face = dict(zip(("gap_at_reference_trims_mm", "gap_after_mm"), gaps[top], strict=True))
    info = {"network": {"faces": {top + 1: face}}}
    trims = _crossing(trims) if refused else trims
    tr = SimpleNamespace(morphed=patches, skeleton=still, info=info, trims=trims)
    up, bad, _ = _update_round(model, tr, (), SimpleNamespace(target_mm=0.1), [])
    assert not bad
    own = max(gap for (_, k), gap in up.edge_gap.items() if k == top)
    assert (own > 0.5 * SLIP) == refused
    assert face["gap_after_mm"] == pytest.approx(own, abs=1e-3)


def test_curves_that_spoil_a_face_are_not_used(slipped):
    """A trimming curve that crosses the outline of its face: that face keeps the old ones."""
    model, still, patches, top = slipped
    trims, *_ = solved_trims(model, still, patches, {top})
    result = _updated(slipped, _crossing(trims))
    assert result.report["trimming_curves_renewed"] == []
    assert result.edge_tolerance == _updated(slipped, {}).edge_tolerance
