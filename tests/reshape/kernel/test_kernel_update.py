# ruff: noqa: PT018, PT011
"""Topology-preserving update of NurbsConvert results under a smooth field (VS2)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.config import Mode3Options
from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.kernel import ShapeHandle, bounding_box, shape_to_bytes
from reshape.kernel.convert import geom_to_patch, nurbs_convert, patch_to_geom
from reshape.kernel.projection import edge_curve_deviation
from reshape.kernel.update import update_geometry
from reshape.morph.associate import associate
from reshape.morph.transfer import run_transfer
from reshape.validation import evaluate_strict

SHAPES = {
    "cylinder": lambda: BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(1, 2, 0), gp_Dir(0.1, 0.2, 1.0)), 8.0, 30.0
    ).Shape(),
    "sphere": lambda: BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 12.0).Shape(),
}


def _bend(X: np.ndarray) -> np.ndarray:
    """Smooth non-affine field (parabolic bending plus a gentle bulge), about 0.1 mm."""
    z = X[:, 2] - X[:, 2].mean()
    h = max(np.ptp(X[:, 2]), 1.0) / 2
    u = np.zeros_like(X)
    u[:, 0] = 0.1 * (z / h) ** 2
    u[:, 1] = 0.02 * np.sin(X[:, 0] / 7.0)
    return u


def _nodes(model, n: int = 25) -> np.ndarray:
    """Exact surface points: a (u, v) grid on every converted face (seam and poles included)."""
    pts = []
    for p in model.patches:
        u = np.linspace(*p.u_range, n)
        v = np.linspace(*p.v_range, n)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        pts.append(p.evaluate(uu.ravel(), vv.ravel()))
    return np.unique(np.round(np.vstack(pts), 9), axis=0)


@pytest.fixture(scope="module", params=sorted(SHAPES))
def updated(request):
    ref = ShapeHandle.from_shape(SHAPES[request.param](), request.param)
    sha = hashlib.sha256(shape_to_bytes(ref)).hexdigest()
    model = nurbs_convert(ref)
    X = _nodes(model)
    a = associate(model, X, holdout_fraction=0.2, seed=0, max_mm=0.5)
    tr = run_transfer(model, a, _bend(X), Mode3Options())
    up = update_geometry(model, tr.morphed, fit_tol_mm=1e-5)
    box = bounding_box(ref)
    tc = ToleranceContext.from_spec(
        ToleranceSpec.tier("engineering"),
        InputCharacteristics(box.max_abs_coordinate, box.diagonal),
    )
    return {"ref": ref, "sha": sha, "model": model, "up": up, "tc": tc, "assoc": a, "X": X}


def test_update_gives_a_valid_closed_solid_with_the_reference_topology(updated):
    res, ref = updated["up"].handle, updated["ref"]
    rep = evaluate_strict(res, ref, updated["tc"], criteria=("S1", "S2", "S3", "S5", "S6"))
    assert rep.passed, rep.to_dict()
    assert res.index.counts == ref.index.counts
    assert res.index.faces == ref.index.faces and res.index.edges == ref.index.edges
    assert res.index.edge_faces == ref.index.edge_faces and res.index.flags == ref.index.flags
    assert set(res.index.surface_types) == {"bspline"}


def test_measured_tolerances_are_within_a_quarter_of_the_target(updated):
    up, tc = updated["up"], updated["tc"]
    assert max(up.edge_tolerance.values()) <= 0.25 * tc.target_mm
    assert up.vertex_tolerance.max() <= 0.25 * tc.target_mm
    assert up.report["face_tolerance_mm"] == 1e-7  # never raised
    dev = edge_curve_deviation(up.handle)
    for e, d in dev.items():  # the tolerance set is the measured deviation, with 2 % margin
        assert d <= up.edge_tolerance[e] + 1e-12


def test_reference_and_converted_shape_are_not_mutated(updated):
    assert hashlib.sha256(shape_to_bytes(updated["ref"])).hexdigest() == updated["sha"]
    model = updated["model"]
    p0 = model.patches[0]
    u = np.linspace(*p0.u_range, 5)
    s = model.handle.index.face(model.handle.index.faces[0])
    from OCC.Core.BRep import BRep_Tool

    surf = BRep_Tool.Surface(s)
    pts = np.array([surf.Value(x, p0.v_range[0] * 0.5 + p0.v_range[1] * 0.5).Coord() for x in u])
    assert np.abs(pts - p0.evaluate(u, np.full(5, 0.5 * sum(p0.v_range)))).max() < 1e-9


def test_patch_and_geom_conversion_round_trip():
    model = nurbs_convert(ShapeHandle.from_shape(SHAPES["sphere"](), "s"))
    p = model.patches[0]
    q, periods = geom_to_patch(patch_to_geom(p))
    assert periods == (None, None) and q.p == p.p and q.q == p.q
    assert np.abs(q.poles - p.poles).max() == 0 and np.abs(q.weights - p.weights).max() == 0
