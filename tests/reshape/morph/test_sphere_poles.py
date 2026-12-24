"""The poles of a sphere in a morph: closed on their vertices, and nodes on them are answered."""

from __future__ import annotations

import multiprocessing
from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Sphere

from reshape.core.config import Mode3Options
from reshape.geometry.bspline import Patch
from reshape.geometry.primitives import AnalyticFace
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.kernel.projection import inside_faces
from reshape.morph.associate import _inside_refit, associate
from reshape.morph.plan import plan_faces
from reshape.morph.transfer import run_transfer

R = 5.0


def _around(n: int) -> np.ndarray:
    """``n`` points spread evenly over the ball."""
    i = np.arange(n) + 0.5
    z, u = 1 - 2 * i / n, np.pi * (1 + np.sqrt(5)) * i
    rho = np.sqrt(1 - z**2)
    return R * np.c_[rho * np.cos(u), rho * np.sin(u), z]


def _bent(X: np.ndarray) -> np.ndarray:
    """Displacements of at most 0.5 mm in all: three waves of some 60 mm in every component."""
    rng = np.random.default_rng(0)
    K, phase = rng.normal(size=(3, 3, 3)) / 10.0, rng.uniform(0, 2 * np.pi, (3, 3))
    A = rng.normal(size=(3, 3)) * np.array([[0.2], [0.2], [1.0]])
    A *= 0.5 / np.abs(A).sum()
    return np.einsum("ij,nij->ni", A, np.sin(np.einsum("nk,ijk->nij", X, K) + phase))


@pytest.mark.parametrize("off", [0.0, 4e-13])
def test_a_ball_is_closed_at_its_poles(off):
    """A complete ball bent by up to 0.5 mm. The poles of a collapsed side kept 5e-4 mm from their
    vertex, and a STEP reader, who takes the vertex from the surface, found it moved: now 0 mm.
    Also where the converted surface starts ``off`` rad beside its edge at v = -pi/2, by the
    rounding of a file."""
    ref = ShapeHandle.from_shape(BRepPrimAPI_MakeSphere(R).Shape(), "ball")
    model = nurbs_convert(ref)
    p = model.patches[0]
    knots = np.where(p.vknots == p.vknots[0], p.vknots[0] + off, p.vknots)
    model = replace(model, patches=(Patch(p.poles, p.weights, p.uknots, knots, p.p, p.q),))
    X = _around(290)
    U = _bent(X)
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    opts = Mode3Options()
    plans = plan_faces(model, ref, assoc, X, U, opts, 0.1)
    tr = run_transfer(model, assoc, U, opts, target_mm=0.1, plans=plans)
    poles = tr.morphed[0].poles
    tips = [tr.skeleton.vertices[c.v0] for c in edge_curves(model).values() if c.curve is None]
    assert len(tips) == 2
    for tip in tips:
        rows = [np.linalg.norm(row - tip, axis=1).max() for row in (poles[:, 0], poles[:, -1])]
        assert min(rows) < 1e-9


# -- a node at a pole: every u is right there, so it has none of its own ---------------------------


def _cap() -> ShapeHandle:
    """A part of the upper half of a ball as one face, u from 2 to 3 rad: u = 0 is not on it."""
    ball = gp_Sphere(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), R)
    face = BRepBuilderAPI_MakeFace(ball, 2.0, 3.0, 0.0, np.pi / 2).Face()
    return ShapeHandle.from_shape(face, "cap")


def _parameters_without_a_number() -> list[bool]:
    uv = np.array([[np.nan, np.pi / 2], [2.5, 0.7], [1.0, 0.7], [2.5, np.inf]])
    return inside_faces(_cap(), np.zeros(4, int), uv).tolist()


def _nodes_and_a_pole() -> list[list[bool]]:
    """The upper pole, then the lower one, each with three nodes of the face and one beside it."""
    frame = {"O": np.zeros(3), "z": np.array([0.0, 0, 1]), "x": np.array([1.0, 0, 0]), "R": R}
    kept = AnalyticFace("sphere", frame, frame)
    u, v = np.array([2.2, 2.5, 2.8, 1.0]), np.array([0.3, 0.7, 1.1, 0.7])
    foot = R * np.c_[np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)]
    poles = np.array([[0.0, 0.0, R]]), np.array([[0.0, 0.0, -R]])
    return [_inside_refit(_cap(), 0, kept, np.vstack([pole, foot])).tolist() for pole in poles]


def _in_time(question) -> list:
    """The answer of ``question``, asked in a process that is ended after 15 s: the kernel moves u
    into the period of the sphere in a loop, and with NaN nothing in this process could stop it."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply_async(question).get(timeout=15)


def test_a_parameter_that_is_not_a_number_is_outside_a_face():
    """It never came back from the classifier of the kernel."""
    assert _in_time(_parameters_without_a_number) == [False, True, False, False]


def test_a_node_at_the_pole_of_a_kept_ball_is_judged():
    """The face reaches the upper pole and not the lower one. This never came back either."""
    upper, lower = _in_time(_nodes_and_a_pole)
    assert upper == [True, True, True, True, False]
    assert lower == [False, True, True, True, False]
