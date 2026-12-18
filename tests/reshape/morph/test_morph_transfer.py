# ruff: noqa: PT018, PT011
"""Mode 3 transfer: association with fixed (u, v), ties, and the Gaun edge-first morph."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.config import Mode3Options
from reshape.geometry import clamp_and_elevate
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import edge_samples, nurbs_convert
from reshape.morph.associate import associate
from reshape.morph.solve import pole_ties
from reshape.morph.transfer import run_transfer

OPTS = Mode3Options()


@pytest.fixture(scope="module")
def part_model(part_handle):
    return nurbs_convert(part_handle)


def test_association_puts_edge_nodes_on_all_incident_faces(part_model, part_nodes):
    a = associate(part_model, part_nodes.X, holdout_fraction=0.2, seed=3, max_mm=0.5)
    counts = np.bincount(a.node, minlength=len(part_nodes.X))
    assert counts.min() >= 1 and counts.max() >= 2  # vertices of the tessellation lie on edges
    assert a.distance.max() < 1e-9 and len(a.unassociated) == 0
    multi = np.flatnonzero(counts >= 2)
    for n in multi[:20]:
        faces = a.face[a.node == n]
        assert len(set(faces.tolist())) == len(faces) >= 2


def test_holdout_split_is_seeded_and_by_node(part_model, part_nodes):
    a = associate(part_model, part_nodes.X, holdout_fraction=0.2, seed=3, max_mm=0.5)
    b = associate(part_model, part_nodes.X, holdout_fraction=0.2, seed=3, max_mm=0.5)
    assert np.array_equal(a.holdout, b.holdout)
    assert a.holdout.sum() == round(0.2 * len(part_nodes.X))
    for k in range(len(part_model.patches)):
        assert not a.holdout[a.node[a.rows_of(k)]].any()


def test_solve_reproduces_a_field_in_the_spline_space(tmp_path):
    """A general linear map of the control points maps the (rational) surfaces and curves
    exactly, so an affine field lies in the spline space of every face and edge: the edge-first
    morph reproduces it at training and held-out nodes with the original nets (planar faces:
    artificial samples, which are linear interpolations, are exact as well)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from rsbench.deform import UniformExpansion, make_mode3_input

    box = BRepPrimAPI_MakeBox(gp_Pnt(-10, -6, -4), 20.0, 12.0, 8.0).Shape()
    inp = make_mode3_input(BRepBuilderAPI_Copy(box, True, False).Shape(),
                           UniformExpansion(0.1, 10.0), tmp_path / "n.csv",
                           source="surface_sample", deflection_mm=0.5, n_samples=400)  # fmt: skip
    X = inp.X
    A = np.array([[2e-3, 1e-3, -5e-4], [4e-4, -1e-3, 2e-3], [1e-3, 3e-4, 1.5e-3]])
    U = X @ A.T + [0.01, -0.02, 0.03]
    model = nurbs_convert(ShapeHandle.from_shape(box, "b"))
    a = associate(model, X, holdout_fraction=0.2, seed=0, max_mm=0.5)
    tr = run_transfer(model, a, U, Mode3Options(), target_mm=0.05)
    worst = 0.0
    for k in range(len(tr.morphed)):
        rows = np.flatnonzero(a.face == k)  # training and held-out nodes
        pred = tr.morphed[k].evaluate(a.uv[rows, 0], a.uv[rows, 1])
        worst = max(worst, np.abs(pred - (X + U)[a.node[rows]]).max())
    assert a.holdout.any() and worst < 1e-8
    assert tr.info["faces_refined"] == 0 and tr.info["edges"]["refined"] == 0  # nets kept
    for p0, k in zip(tr.nominal, range(len(model.patches)), strict=True):
        assert (p0.nu, p0.nv) == (model.patches[k].nu, model.patches[k].nv)


def test_displacements_are_applied_as_given(part_model, part_nodes):
    X = part_nodes.X
    U = np.tile([0.01, -0.02, 0.005], (len(X), 1))
    a = associate(part_model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    tr = run_transfer(part_model, a, U, OPTS, target_mm=0.05)
    for p0, p1 in zip(tr.nominal, tr.morphed, strict=True):
        assert np.abs((p1.poles - p0.poles) - U[0]).max() < 1e-9  # translation, same sign


def test_pole_ties_close_the_seam_and_collapse_the_poles():
    cyl = nurbs_convert(ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), "c"))
    lateral = next(k for k, p in enumerate(cyl.patches) if p.p == 2)
    pc = clamp_and_elevate(cyl.patches[lateral], 3)
    red = pole_ties(pc).reshape(pc.nu, pc.nv)
    assert np.array_equal(red[0], red[-1]) and len(np.unique(red)) == (pc.nu - 1) * pc.nv
    sph = nurbs_convert(ShapeHandle.from_shape(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 7.0)
                                               .Shape(), "s"))  # fmt: skip
    ps = clamp_and_elevate(sph.patches[0], 3)
    rs = pole_ties(ps).reshape(ps.nu, ps.nv)
    assert len(np.unique(rs[:, 0])) == 1 and len(np.unique(rs[:, -1])) == 1  # poles of the sphere


def test_edge_samples_and_g1_flags():
    sh = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0, 10.0).Shape()
    m = nurbs_convert(ShapeHandle.from_shape(sh, "c"))
    es = edge_samples(m, 9)
    seams = [e for e in es if e.seam]
    assert len(seams) == 1 and seams[0].g1  # the seam of a cylinder is smooth
    assert all(not e.g1 for e in es if not e.seam)  # the 90 degree rims are not
    for e in es:
        p0 = m.patches[e.f0].evaluate(e.uv0[:, 0], e.uv0[:, 1])
        p1 = m.patches[e.f1].evaluate(e.uv1[:, 0], e.uv1[:, 1])
        assert np.abs(p0 - e.points).max() < 1e-7 and np.abs(p1 - e.points).max() < 1e-7


def test_clamped_patch_of_a_face_with_parameters_far_from_zero():
    """P5.2, SimJEB 192: a quarter-cylinder face with v in [499946.76, 499971.74] (degree 1).
    ``geometry.bspline`` rounds knots to 13 decimals and compares with 1e-12, so the end knot
    (multiplicity 2) moved by one ulp and counted as interior: ``clamp_and_elevate`` raised.
    ``faces.clamped`` (used when the measured error asks for degree 3) works in translated
    parameters: same surface, the face's own domain."""
    from reshape.geometry.bspline import Patch
    from reshape.morph.faces import clamped

    a, b = 499946.7643164464, 499971.7368425261
    poles = np.array([[[21.0879, -47.3125, 53.2357], [21.0879, -47.3125, 28.2632]],
                      [[21.3307, -55.3089, 53.2357], [21.3307, -55.3089, 28.2632]],
                      [[13.3344, -55.5517, 53.2357], [13.3344, -55.5517, 28.2632]]])  # fmt: skip
    w = np.array([[1.0, 1.0], [0.7071067811856213] * 2, [1.0, 1.0]])
    uk = np.array([0.0, 0.0, 0.0, 1.5707963267975165, 1.5707963267975165, 1.5707963267975165])
    p = Patch(poles, w, uk, np.array([a, a, b, b]), 2, 1)
    with pytest.raises(ValueError, match="multiplicity"):
        clamp_and_elevate(p, 3)  # the failure mode (geometry.bspline is unchanged)
    n = clamped(p, 3)
    assert (n.p, n.q) == (3, 3) and n.u_range == p.u_range and n.v_range == p.v_range
    uu, vv = np.meshgrid(np.linspace(*p.u_range, 9), np.linspace(a, b, 9), indexing="ij")
    dev = np.abs(n.evaluate(uu.ravel(), vv.ravel()) - p.evaluate(uu.ravel(), vv.ravel())).max()
    assert dev < 1e-9  # exact up to rounding at |v| = 5e5
