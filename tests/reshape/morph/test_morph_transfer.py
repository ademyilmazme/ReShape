# ruff: noqa: PT018, PT011
"""VS2 transfer: association with fixed (u, v), ties, and the joint B-spline solve."""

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
    """A general linear map of the control points maps the (rational) surfaces exactly, so an
    affine field lies in the spline space of every face: without smoothing the joint solve
    reproduces it at training and held-out nodes (planar faces: artificial samples, which are
    linear interpolations, are exact as well)."""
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
    tr = run_transfer(model, a, U, Mode3Options(smoothing=0.0))
    worst = 0.0
    for k in range(len(tr.morphed)):
        rows = np.flatnonzero(a.face == k)  # training and held-out nodes
        pred = tr.morphed[k].evaluate(a.uv[rows, 0], a.uv[rows, 1])
        worst = max(worst, np.abs(pred - (X + U)[a.node[rows]]).max())
    assert a.holdout.any() and worst < 1e-9


def test_displacements_are_applied_as_given(part_model, part_nodes):
    X = part_nodes.X
    U = np.tile([0.01, -0.02, 0.005], (len(X), 1))
    a = associate(part_model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    tr = run_transfer(part_model, a, U, OPTS)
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
