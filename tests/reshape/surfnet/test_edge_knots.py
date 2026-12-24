"""A face is held to its shared edge at the knots of the edge's curve too (report 39)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder

from reshape.geometry.bcurve import insert_knots
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import edge_curves, nurbs_convert, pcurve_uv
from reshape.kernel.tessellate import tessellate
from reshape.morph.associate import associate
from reshape.morph.edges import EdgeMorph
from reshape.morph.network import MorphNetwork
from reshape.morph.plan import MORPH, FacePlan

BUDGET = 0.0125  # of each face of an edge at a target of 0.10 mm
RIM = 0  # the edge between the cylinder and one of its flat ends


@pytest.fixture(scope="module")
def still():
    """The network of a cylinder at rest, all faces free: ``(model, network, plans, skeleton)``."""
    ref = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 12.0).Shape(), "cylinder")
    model, X = nurbs_convert(ref), tessellate(ref, 0.05, 0.25).vertices
    curves = edge_curves(model)
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    edges = {e: EdgeMorph(e, c.curve, 0 * c.curve.poles, c.a, c.b, c.v0, c.v1)
             for e, c in curves.items()}  # fmt: skip
    d_v = np.zeros((len(model.handle.index.vertices), 3))
    network = MorphNetwork(model, curves, edges, d_v, assoc, np.zeros_like(X), 0.1)
    sk, plans, _ = network.skeleton(tuple(FacePlan(k, MORPH) for k in range(3)))
    return model, network, plans, sk


def _follow_a_kink(still, height: float):
    """The faces after ``follow`` when the shared rim has a kink of ``height`` mm at its first
    interior knot, 0.12 mm long: ``(report, {face: distance from the rim at that knot})``."""
    model, network, plans, sk = still
    rim = sk.edges[RIM]
    x = rim.curve.spans[1]
    half = 0.002 * (rim.b - rim.a)  # the samples of an edge are 0.0078 of its range apart
    c = insert_knots(rim.curve, [x - half] * rim.curve.p + [x + half] * rim.curve.p)
    P = c.poles.copy()
    P[int(np.argmax(c.design(x)))] += [0.0, 0.0, height]  # the pole the curve passes at x
    bent = replace(sk, edges={**sk.edges, RIM: replace(rim, curve=c.with_poles(P))})
    _, faces, report = network.follow(bent, plans, model.patches, model.patches, 0.05)
    t = np.array([x])
    off = {k: max(np.linalg.norm(faces[k].evaluate(*uv.T) - bent.points(RIM, t))
                  for uv in pcurve_uv(model, RIM, k, t))
           for k in rim.faces}  # fmt: skip
    return report, off


def test_a_kink_of_the_shared_curve_at_a_knot_is_followed(still):
    """0.02 mm at a full knot of a converted circle, between two uniform samples: both faces were
    'within' their budget of 0.0125 mm and stayed 0.0200 mm off. Now corrected to 0.0124 mm."""
    _, off = _follow_a_kink(still, 0.02)
    assert len(off) == 2
    assert max(off.values()) < 1.2 * BUDGET


def test_a_kink_at_a_knot_that_a_face_does_not_follow_is_reported(still):
    """0.03 mm over a length of 0.12 mm is more than the flat end can follow. Both faces were
    0.0300 mm away from their edge and the report did not mention them."""
    report, off = _follow_a_kink(still, 0.03)
    assert max(off.values()) > 2 * BUDGET
    assert {k + 1 for k in off} <= set(report["faces"])
    for k, gap in off.items():
        assert report["faces"][k + 1]["gap_after_mm"] > 0.99 * gap
