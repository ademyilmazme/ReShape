# ruff: noqa: PT018, PT011
"""Topology-preserving update with kept analytic faces: pcurves, seams, poles, snapping (VS3)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.config import Mode3Options
from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.kernel import ShapeHandle, bounding_box, shape_to_bytes
from reshape.kernel.convert import nurbs_convert, stored_pcurves
from reshape.kernel.projection import edge_curve_deviation
from reshape.kernel.update import update_geometry
from reshape.morph.associate import associate
from reshape.morph.plan import KEEP, kept, plan_faces
from reshape.morph.transfer import run_transfer
from reshape.validation import evaluate_strict

TAU = 0.01


def _cylinder() -> ShapeHandle:
    shape = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 8.0, 30.0).Shape()
    return ShapeHandle.from_shape(shape, "cyl")


def _sphere() -> ShapeHandle:
    return ShapeHandle.from_shape(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 12.0).Shape(), "sph")


def _cyl_nodes() -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    side = [(8 * np.cos(t), 8 * np.sin(t), z) for t in th for z in np.linspace(0, 30, 31)]
    disc = [(r * np.cos(t), r * np.sin(t), z) for z in (0.0, 30.0) for r in np.linspace(0, 8, 9)
            for t in th]  # fmt: skip
    return np.unique(np.round(np.array(side + disc), 9), axis=0)


def _sph_nodes() -> np.ndarray:
    th, ph = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(-np.pi / 2, np.pi / 2, 25)
    pts = [(12 * np.cos(p) * np.cos(t), 12 * np.cos(p) * np.sin(t), 12 * np.sin(p))
           for t in th for p in ph]  # fmt: skip
    return np.unique(np.round(np.array(pts), 9), axis=0)


def _twist(X: np.ndarray, k: float = 4e-4) -> np.ndarray:
    a = k * X[:, 2]
    c, s = np.cos(a), np.sin(a)
    return np.c_[c * X[:, 0] - s * X[:, 1] - X[:, 0], s * X[:, 0] + c * X[:, 1] - X[:, 1],
                 np.zeros(len(X))]  # fmt: skip


def _shift(X: np.ndarray) -> np.ndarray:
    return np.tile([0.004, -0.003, 0.002], (len(X), 1)) + 0.0 * X


def _run(ref: ShapeHandle, X: np.ndarray, field):
    model = nurbs_convert(ref)
    assoc = associate(model, X, holdout_fraction=0.2, seed=0, max_mm=0.5)
    U = field(X)
    plans = plan_faces(model, ref, assoc, X, U, Mode3Options(), TAU)
    tr = run_transfer(model, assoc, U, Mode3Options(), target_mm=TAU, plans=plans)
    up = update_geometry(model, tr.morphed, fit_tol_mm=1e-3 * TAU, analytic=kept(plans),
                         snap_tol_mm=0.5 * TAU, slip_mm={k: 0.1 for k in kept(plans)})  # fmt: skip
    return model, plans, tr, up


@pytest.fixture(scope="module")
def twisted():
    ref = _cylinder()
    sha = hashlib.sha256(shape_to_bytes(ref)).hexdigest()
    model, plans, tr, up = _run(ref, _cyl_nodes(), _twist)
    box = bounding_box(ref)
    tc = ToleranceContext.from_spec(
        ToleranceSpec.tier("engineering"),
        InputCharacteristics(box.max_abs_coordinate, box.diagonal),
    )
    return {"ref": ref, "sha": sha, "model": model, "plans": plans, "tr": tr, "up": up, "tc": tc}


def test_all_three_faces_of_the_twisted_cylinder_stay_analytic(twisted):
    res, ref = twisted["up"].handle, twisted["ref"]
    assert all(p.kind == KEEP for p in twisted["plans"])
    assert res.index.surface_types == ref.index.surface_types
    assert res.index.counts == ref.index.counts and res.index.edge_faces == ref.index.edge_faces
    assert res.index.flags == ref.index.flags
    assert twisted["up"].report["analytic_faces_kept"] == [1, 2, 3]


def test_the_result_is_a_valid_closed_solid_within_the_edge_share(twisted):
    up, tc = twisted["up"], twisted["tc"]
    rep = evaluate_strict(up.handle, twisted["ref"], tc, criteria=("S1", "S2", "S3", "S5", "S6"))
    assert rep.passed, rep.to_dict()
    assert max(up.edge_tolerance.values()) <= 0.25 * tc.target_mm
    assert up.vertex_tolerance.max() <= 0.25 * tc.target_mm
    assert up.report["face_tolerance_mm"] == 1e-7
    for e, d in edge_curve_deviation(up.handle).items():  # tolerance = measured deviation + margin
        assert d <= up.edge_tolerance[e] + 1e-12


def test_seam_pcurves_of_the_kept_cylinder_are_one_period_apart(twisted):
    """The periodic branch is anchored on the reference pcurve and the seam partner is shifted by
    exactly one period; both evaluate to the same 3D curve."""
    res = twisted["up"].handle
    idx = res.index
    k = idx.surface_types.index("cylinder")
    face = idx.face(idx.faces[k])
    seams = [e for e in range(len(idx.edges)) if (e, k) in idx.flags and idx.flags[(e, k)].seam]
    assert len(seams) == 1
    surf = BRep_Tool.Surface(face)
    pcs, (a, b) = stored_pcurves(idx.edge(idx.edges[seams[0]]), face)
    assert len(pcs) == 2
    t = np.linspace(a, b, 9)
    p0 = np.array([pcs[0].Value(x).Coord() for x in t])
    p1 = np.array([pcs[1].Value(x).Coord() for x in t])
    assert np.abs(np.abs(p1[:, 0] - p0[:, 0]) - 2 * np.pi).max() < 1e-9
    assert np.abs(p1[:, 1] - p0[:, 1]).max() < 1e-9
    q0 = np.array([surf.Value(*p).Coord() for p in p0])
    q1 = np.array([surf.Value(*p).Coord() for p in p1])
    assert np.abs(q0 - q1).max() < 1e-9


def test_kept_circles_lie_on_the_plane_and_the_cylinder(twisted):
    """All-analytic edges are snapped onto the intersection of the refitted surfaces."""
    up = twisted["up"]
    assert up.report["snapped_edges"] >= 2
    res = up.handle
    idx = res.index
    for e, faces in enumerate(idx.edge_faces):
        if len(faces) == 2 and not idx.flags[(e, faces[0])].degenerate:
            assert up.edge_tolerance[e] < 1e-4  # circle interpolation error, not a gap


def test_the_reference_and_the_converted_model_are_not_mutated(twisted):

    assert hashlib.sha256(shape_to_bytes(twisted["ref"])).hexdigest() == twisted["sha"]
    model = twisted["model"]
    face = model.handle.index.face(model.handle.index.faces[0])
    assert type(BRep_Tool.Surface(face)).__name__ != "Geom_CylindricalSurface"  # still B-spline


def test_a_sphere_keeps_exact_poles_and_degenerate_pcurves():
    ref = _sphere()
    model, plans, _, up = _run(ref, _sph_nodes(), _shift)
    assert plans[0].kind == KEEP, plans[0].reason
    res = up.handle
    assert res.index.surface_types == ("sphere",)
    degenerate = [e for e in range(len(res.index.edges)) if res.index.flags[(e, 0)].degenerate]
    assert len(degenerate) == 2
    af = plans[0].analytic
    pole = af.refit["O"] + af.refit["R"] * af.refit["z"]
    surf = BRep_Tool.Surface(res.index.face(res.index.faces[0]))
    for e in degenerate:
        face = res.index.face(res.index.faces[0])
        pcs, (a, b) = stored_pcurves(res.index.edge(res.index.edges[e]), face)
        pts = np.array([surf.Value(*pcs[0].Value(t).Coord()).Coord() for t in np.linspace(a, b, 5)])
        near = min(
            np.linalg.norm(pts - pole, axis=1).max(),
            np.linalg.norm(pts - (2 * af.refit["O"] - pole), axis=1).max(),
        )
        assert near < 1e-9  # the whole degenerate edge sits on one pole
    assert max(up.edge_tolerance.values()) <= 0.25 * TAU
