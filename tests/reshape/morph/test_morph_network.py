"""The morph's surface network: joint refits, skeleton, free faces that follow it (report 39)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from rsbench.deform import UniformExpansion, make_mode3_input

from reshape.core.config import Mode3Options
from reshape.geometry.primitives import primitive_distance
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert
from reshape.kernel.update import update_geometry
from reshape.morph.associate import associate
from reshape.morph.network import CONTACT_SHARE
from reshape.morph.plan import adjusted, kept, plan_faces
from reshape.morph.transfer import run_transfer

TARGET = 0.1


@pytest.fixture(scope="module")
def rounded(tmp_path_factory):
    """A box with one edge rounded at 3 mm (a cylinder tangent to two planes), its nodes, and
    their association."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    mk.Add(3.0, topods.Edge(TopExp_Explorer(box, TopAbs_EDGE).Current()))
    ref = ShapeHandle.from_shape(mk.Shape(), "rounded")
    X = make_mode3_input(mk.Shape(), UniformExpansion(0.0, 1.0),
                         tmp_path_factory.mktemp("n") / "n.csv", source="surface_sample",
                         deflection_mm=0.02, n_samples=3000).X  # fmt: skip
    model = nurbs_convert(ref)
    return ref, model, X, associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)


def _field(X: np.ndarray) -> np.ndarray:
    """A bending of 0.3 mm with a ripple: no surface keeps its kind exactly."""
    y = X[:, 1] / 16
    return np.c_[0.3 * y**2, 0 * y, 0.02 * np.sin(2.5 * X[:, 0] / 20) + 0.1 * y**2]


def _transfer(rounded, U):
    ref, model, X, assoc = rounded
    opts = Mode3Options()
    plans = plan_faces(model, ref, assoc, X, U, opts, TARGET)
    return run_transfer(model, assoc, U, opts, target_mm=TARGET, plans=plans)


def test_all_faces_follow_one_skeleton_and_the_shape_needs_no_wide_tolerance(rounded):
    _, model, X, assoc = rounded
    U = _field(X)
    tr = _transfer(rounded, U)
    keep = kept(tr.plans)
    assert keep  # at least one analytic face survives the field
    assert max(tr.skeleton.discrepancy().values(), default=0.0) <= 0.025
    assert set(tr.info["network"]["status"]) <= {"within", "corrected"}
    up = update_geometry(model, tr.morphed, fit_tol_mm=1e-4, analytic=keep, skeleton=tr.skeleton)
    assert up.report["readback"]["changed"] == 0
    assert up.report["shared_entities"].startswith("solved skeleton")
    assert up.report["edge_tolerance_max_mm"] <= 0.025
    for k in range(len(model.patches)):  # the nodes are still followed
        rows = assoc.rows_of(k)
        want = (X + U)[assoc.node[rows]]
        got = (np.abs(keep[k].distance(want)) if k in keep else np.linalg.norm(
            tr.morphed[k].evaluate(*assoc.uv[rows].T) - want, axis=1))  # fmt: skip
        assert got.max() < 0.05


def test_refits_that_meet_are_made_tangent_and_keep_their_kind(rounded):
    """Zero displacement with noise on the nodes: the three refits differ by the noise, the
    joint refits meet on the tangent edges."""
    ref, _, X, _ = rounded
    U = np.random.default_rng(5).normal(0, 0.004, X.shape)
    tr = _transfer(rounded, U)
    keep = kept(tr.plans)
    assert len(keep) == 7
    assert [keep[k].kind for k in range(7)] == list(ref.index.surface_types)
    joint = tr.info["network"]["analytic_reverts"][-1]["joint"]
    assert joint["surfaces"] == 7
    assert joint["data_change_max_mm"] < 0.01
    cyl = next(k for k, a in keep.items() if a.kind == "cylinder")
    f = keep[cyl].kernel_frame()
    tangent = [p for k, p in keep.items() if p.kind == "plane"
               and abs(np.dot(p.kernel_frame()["z"], f["z"])) < 0.1
               and abs(abs(np.dot(f["O"] - p.kernel_frame()["O"], p.kernel_frame()["z"]))
                       - f["R"]) < 0.5]  # fmt: skip
    assert len(tangent) == 2
    for p in tangent:
        off = abs(np.dot(f["O"] - p.kernel_frame()["O"], p.kernel_frame()["z"])) - f["R"]
        assert abs(off) < 2 * CONTACT_SHARE * 0.0125
    evidence = tr.plans[cyl].evidence
    assert 0.0 < evidence["joint_change_mm"] < 0.01


def test_an_adjusted_refit_that_leaves_its_nodes_is_not_taken(rounded):
    ref, model, X, assoc = rounded
    U = np.zeros_like(X)
    plans = plan_faces(model, ref, assoc, X, U, Mode3Options(), TARGET)
    plan = next(p for p in plans if p.analytic is not None and p.analytic.kind == "plane")
    rows = assoc.rows_of(plan.face)
    Y = X[assoc.node[rows]]
    frame = dict(plan.analytic.refit)
    near, far = (dict(frame, O=frame["O"] + d * frame["z"]) for d in (0.01, 0.2))
    new = adjusted(plan, near, Y)
    assert new is not plan
    assert np.abs(primitive_distance("plane", new.analytic.kernel_frame(), Y)).max() == (
        pytest.approx(0.01, abs=1e-6))  # fmt: skip
    assert new.analytic.free is not None  # the face's own refit is remembered
    assert adjusted(plan, far, Y) is plan
