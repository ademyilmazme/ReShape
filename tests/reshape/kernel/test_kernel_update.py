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
    tr = run_transfer(model, a, _bend(X), Mode3Options(), target_mm=0.01)  # engineering tier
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


def test_a_pcurve_that_contradicts_its_edge_is_re_projected_on_the_converted_copy():
    """P5.2 (SimJEB 459, 417, 9): a stored pcurve 0.05-28 mm off its 3D edge curve while the
    reference tolerance claims 1e-7 mm became the morphed face boundary. ``repair_pcurves``
    re-projects such a pcurve on the converted copy; the reference is not touched."""
    from OCC.Core.BRep import BRep_Builder, BRep_Tool
    from OCC.Core.Geom2d import Geom2d_Curve
    from OCC.Core.gp import gp_Vec2d
    from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge

    from reshape.kernel.convert import stored_pcurves
    from reshape.kernel.pcurves import repair_pcurves

    ref = ShapeHandle.from_shape(SHAPES["cylinder"](), "c")
    sha = hashlib.sha256(shape_to_bytes(ref)).hexdigest()
    model = nurbs_convert(ref)
    assert not model.repaired_pcurves  # a clean reference needs no repair
    idx = model.handle.index
    plane = next(k for k, t in enumerate(ref.index.surface_types) if t == "plane")
    e = next(e for e, fs in enumerate(idx.edge_faces) if plane in fs and len(fs) == 2)
    edge, face = idx.edge(idx.edges[e]), idx.face(idx.faces[plane])
    pcs, _ = stored_pcurves(edge, face)
    bad = Geom2d_Curve.DownCast(pcs[0].Copy())
    bad.Translate(gp_Vec2d(0.05, 0.0))  # 0.05 mm off on a plane; the tolerance stays tiny
    BRep_Builder().UpdateEdge(edge, bad, face, BRep_Tool.Tolerance(edge))
    sae = ShapeAnalysis_Edge()
    assert sae.CheckSameParameter(edge, face, 101)[1] > 0.04  # the defect
    rep = repair_pcurves(model.handle, ref)[idx.edges[e]][f"F{plane + 1}"]
    assert rep["old_mm"] > 0.04 and rep["new_mm"] < 1e-4
    assert sae.CheckSameParameter(edge, face, 257)[1] < 1e-4
    assert BRep_Tool.Tolerance(edge) < 1e-4  # measured again, not raised
    assert hashlib.sha256(shape_to_bytes(ref)).hexdigest() == sha  # reference untouched


def test_a_b_spline_face_gets_the_reference_pcurve_back():
    """P5.2 (SimJEB 275): ``NurbsConvert`` re-approximated the pcurves of faces that already
    were B-splines and moved two pcurve ends by 0.1-0.19 in v; the wire no longer closed in the
    parameter plane and the converted copy failed BRepCheck. On an unchanged B-spline surface
    the reference pcurve is exact and is restored."""
    from OCC.Core.BRep import BRep_Builder, BRep_Tool
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCC.Core.Geom2d import Geom2d_Curve
    from OCC.Core.gp import gp_Vec2d

    from reshape.kernel.convert import stored_pcurves
    from reshape.kernel.pcurves import restore_bspline_pcurves

    shape = BRepBuilderAPI_NurbsConvert(SHAPES["cylinder"](), True).Shape()
    ref = ShapeHandle.from_shape(shape, "b")  # a reference whose faces are all B-splines
    model = nurbs_convert(ref)
    idx = model.handle.index
    e = next(e for e, fs in enumerate(idx.edge_faces) if len(fs) == 2)
    f = idx.edge_faces[e][0]
    edge, face = idx.edge(idx.edges[e]), idx.face(idx.faces[f])
    pcs, (a, b) = stored_pcurves(edge, face)
    bad = Geom2d_Curve.DownCast(pcs[0].Copy())
    bad.Translate(gp_Vec2d(0.0, 0.01))
    BRep_Builder().UpdateEdge(edge, bad, face, BRep_Tool.Tolerance(edge))
    assert restore_bspline_pcurves(model.handle, ref) == [f"{idx.edges[e]}/{idx.faces[f]}"]
    rpc = stored_pcurves(ref.index.edge(idx.edges[e]), ref.index.face(idx.faces[f]))[0][0]
    now = stored_pcurves(edge, face)[0][0]
    for t in np.linspace(a, b, 9):
        assert now.Value(float(t)).Distance(rpc.Value(float(t))) < 1e-12
    assert not restore_bspline_pcurves(model.handle, ref)  # nothing left to restore


def test_invalid_faces_names_a_face_whose_wire_does_not_close_in_its_parameter_plane():
    """P5.2 (SimJEB 192): the pipeline reverts a kept analytic face that BRepCheck rejects."""
    from OCC.Core.BRep import BRep_Builder, BRep_Tool
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCC.Core.Geom2d import Geom2d_Curve
    from OCC.Core.gp import gp_Vec2d

    from reshape.kernel.convert import stored_pcurves
    from reshape.kernel.update import invalid_faces

    model = nurbs_convert(ShapeHandle.from_shape(SHAPES["cylinder"](), "c"))
    assert invalid_faces(model.handle, range(len(model.patches))) == []
    poly = BRepBuilderAPI_MakePolygon(gp_Pnt(0, 0, 0), gp_Pnt(10, 0, 0), gp_Pnt(10, 10, 0),
                                      gp_Pnt(0, 10, 0), True).Wire()  # fmt: skip
    sq = ShapeHandle.from_shape(BRepBuilderAPI_MakeFace(poly).Face(), "sq")
    idx = sq.index
    edge, face = idx.edge(idx.edges[0]), idx.face(idx.faces[0])
    pc = stored_pcurves(edge, face)[0][0]
    bad = Geom2d_Curve.DownCast(pc.Copy())
    bad.Translate(gp_Vec2d(3.0, 3.0))  # 3D curve untouched; the 2D wire opens
    BRep_Builder().UpdateEdge(edge, bad, face, BRep_Tool.Tolerance(edge))
    assert invalid_faces(sq, [0]) == [0]


def test_the_update_sets_measured_tolerances_even_below_the_working_copy():
    """P5.2 (SimJEB 459): ``BRep_Builder.UpdateEdge/UpdateVertex(tol)`` only raise a tolerance,
    so the result kept the converted copy's 0.136 mm where the measured deviation was 0.003 mm.
    The update now sets the measured value."""
    from OCC.Core.BRep import BRep_Builder, BRep_Tool

    from reshape.kernel.checks import analyzer_report

    model = nurbs_convert(ShapeHandle.from_shape(SHAPES["cylinder"](), "c"))
    idx = model.handle.index
    bld = BRep_Builder()
    bld.UpdateEdge(idx.edge(idx.edges[0]), 0.5)  # a stale, large tolerance on the working copy
    bld.UpdateVertex(idx.vertex(idx.vertices[0]), 0.5)
    up = update_geometry(model, model.patches, fit_tol_mm=1e-5)
    r = up.handle.index
    assert BRep_Tool.Tolerance(r.edge(r.edges[0])) == pytest.approx(up.edge_tolerance[0])
    assert BRep_Tool.Tolerance(r.edge(r.edges[0])) < 1e-3
    assert BRep_Tool.Tolerance(r.vertex(r.vertices[0])) < 1e-3
    assert analyzer_report(up.handle).valid
