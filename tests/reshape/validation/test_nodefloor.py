"""Per-node floor (Phase 5, decision D1): loose entities, their zones, the 5 % rule and the
exclusion of zone nodes from the accuracy verdict."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec, Verdict
from reshape.kernel import (
    ShapeHandle,
    entity_tolerances,
    max_entity_tolerance,
    vertex_positions,
)
from reshape.kernel.facegeom import edge_points
from reshape.validation.deviation import measure_deviation
from reshape.validation.nodefloor import MAX_FRACTION, apply, loose_entities, node_floor

LOOSE = 0.2  # mm, above the standard target 0.05 mm


def _box_with_loose_edge() -> tuple[ShapeHandle, int]:
    """10 x 20 x 30 box with one edge at tolerance LOOSE; returns it and that edge's index."""
    shape = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 20.0, 30.0).Shape()
    BRep_Builder().UpdateEdge(topods.Edge(TopExp_Explorer(shape, TopAbs_EDGE).Current()), LOOSE)
    h = ShapeHandle.from_shape(shape, "t")
    tols = entity_tolerances(h)
    (e0,) = [i for i, eid in enumerate(h.index.edges) if tols[eid] == LOOSE]
    return h, e0


def _setup():
    h, e0 = _box_with_loose_edge()
    ch = InputCharacteristics(30.0, 37.4, shape_tolerance_mm=max_entity_tolerance(h))
    tc = ToleranceContext.from_spec(ToleranceSpec.tier("standard"), ch)
    return h, e0, ch, tc


def _face_nodes(n: int = 2000, seed: int = 0) -> np.ndarray:
    """Points on the faces x = 0 and x = 10 of the box (y in [0, 20], z in [0, 30])."""
    rng = np.random.default_rng(seed)
    yz = rng.uniform([0, 0], [20, 30], (n, 2))
    x = np.where(rng.random(n) < 0.5, 0.0, 10.0)
    return np.column_stack([x, yz])


def test_a_loose_edge_is_found_and_the_core_floor_ignores_it():
    h, e0, ch, tc = _setup()
    assert not tc.resolvable  # the whole-reference floor includes the 0.2 mm edge
    loose, core = loose_entities(h, ch, tc.target_mm)
    assert loose == {h.index.edges[e0]: LOOSE}
    assert core < tc.target_mm
    assert entity_tolerances(h)[h.index.edges[e0]] == LOOSE


def test_zone_holds_the_nodes_within_the_edge_tolerance_only():
    h, e0, ch, tc = _setup()
    loose, core = loose_entities(h, ch, tc.target_mm)
    _, pts = edge_points(h, e0, 50)
    d = np.cross(pts[-1] - pts[0], [1.0, 0.0, 0.0])
    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 0 else np.array([0.0, 1.0, 0.0])
    inside, outside = pts + 0.5 * LOOSE * d, pts + 3.0 * LOOSE * d
    nf = node_floor(h, loose, core, np.vstack([inside, outside]))
    assert nf.mask[: len(inside)].all()
    assert not nf.mask[len(inside) :].any()


def test_few_zone_nodes_apply_d1_many_do_not():
    h, e0, ch, tc = _setup()
    loose, core = loose_entities(h, ch, tc.target_mm)
    X = _face_nodes()
    nf = node_floor(h, loose, core, X)
    assert 0 < nf.mask.sum()
    assert nf.fraction <= MAX_FRACTION
    assert nf.applied
    t2 = apply(tc, nf)
    assert t2.resolvable
    assert t2.floor_mm == core
    assert t2.full_floor_mm == tc.floor_mm
    assert t2.floor_for(0.01) == tc.floor_mm  # finer tiers: the whole-reference floor again
    # every node in a zone: more than 5 % -> D1 not applied
    _, pts = edge_points(h, e0, 400)
    nf2 = node_floor(h, loose, core, pts)
    assert nf2.fraction == 1.0
    assert not nf2.applied


def test_a_loose_vertex_is_left_out_with_the_ball_around_it():
    """It raises the floor of the whole reference, as an edge does, and costs no more than the
    nodes beside it."""
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "t")
    h = box.copy_for_update()
    BRep_Builder().UpdateVertex(h.index.vertex(h.index.vertices[2]), LOOSE)
    ch = InputCharacteristics(30.0, 37.4, shape_tolerance_mm=max_entity_tolerance(h))
    tc = ToleranceContext.from_spec(ToleranceSpec.tier("standard"), ch)
    assert not tc.resolvable
    loose, core = loose_entities(h, ch, tc.target_mm)
    assert loose == {h.index.vertices[2]: LOOSE}
    assert core < tc.target_mm
    corners = vertex_positions(h)
    X = np.vstack([corners + 0.5 * LOOSE, corners[2:3] + [0.0, 0.0, 1.1 * LOOSE], _face_nodes()])
    nf = node_floor(h, loose, core, X)
    assert nf.mask[2]
    assert not nf.mask[[0, 1, 3, 4, 5, 6, 7, 8]].any()
    assert nf.applied


def test_zone_nodes_are_excluded_from_the_accuracy_verdict_only():
    h, e0, ch, tc = _setup()
    loose, core = loose_entities(h, ch, tc.target_mm)
    X = _face_nodes()
    nf = node_floor(h, loose, core, X)
    t2 = apply(tc, nf)
    U = np.zeros_like(X)
    k_in = int(np.flatnonzero(nf.mask)[0])
    k_out = int(np.flatnonzero(~nf.mask)[0])
    holdout = np.zeros(len(X), bool)
    for k, expect in ((k_in, Verdict.PASS), (k_out, Verdict.FAIL)):
        pred = X.copy()
        pred[k] += [0.0, 0.0, 0.3]  # a 0.3 mm misfit at one node
        dev = measure_deviation(h, h, X, U, pred, holdout, t2)
        assert dev.verdict is expect, k
        assert dev.n_unresolvable_nodes == int(nf.mask.sum())
    # without D1 the run is not resolvable at the target
    dev0 = measure_deviation(h, h, X, U, X, holdout, replace(tc))
    assert dev0.verdict is Verdict.NOT_RESOLVABLE
