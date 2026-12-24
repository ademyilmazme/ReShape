"""A morphed complete ball survives the STEP round trip of the pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere

import reshape.api as api
from reshape.kernel import ShapeHandle, write_step
from reshape.pipeline import Status


@pytest.fixture(scope="module")
def ball(tmp_path_factory):
    """A ball of 5 mm with 300 nodes, bent by up to 0.5 mm, after its morph."""
    work = tmp_path_factory.mktemp("ball")
    write_step(ShapeHandle.from_shape(BRepPrimAPI_MakeSphere(5.0).Shape(), "ball"),
               work / "ball.step")  # fmt: skip
    i = np.arange(300) + 0.5
    z, u = 1 - i / 150, np.pi * (1 + np.sqrt(5)) * i
    rho = np.sqrt(1 - z**2)
    X = 5.0 * np.c_[rho * np.cos(u), rho * np.sin(u), z]
    rng = np.random.default_rng(0)  # three waves in every component, at most 0.5 mm in all
    K, phase = rng.normal(size=(3, 3, 3)) / 10.0, rng.uniform(0, 2 * np.pi, (3, 3))
    A = rng.normal(size=(3, 3)) * np.array([[0.2], [0.2], [1.0]])
    A *= 0.5 / np.abs(A).sum()
    U = np.einsum("ij,nij->ni", A, np.sin(np.einsum("nk,ijk->nij", X, K) + phase))
    rows = "".join(f"{n},{','.join(map(repr, r))}\n" for n, r in enumerate(np.c_[X, U].tolist(), 1))
    (work / "nodes.csv").write_text("NodeID,X,Y,Z,UX,UY,UZ\n" + rows)
    return api.morph_cad(work / "ball.step", work / "nodes.csv", tolerance="coarse",
                         semantics="forward", direction="cold_to_hot",
                         output_dir=work / "job")  # fmt: skip


def test_a_morphed_ball_comes_back_from_step_as_it_was_written(ball):
    """STEP stores no vertex for the poles of a complete sphere: the reader takes them from the
    surface. The vertices moved by 5.8e-4 mm (1e-6 allowed) and a valid result that met its target
    was refused. Now 2e-13 mm."""
    assert ball.report.verdicts["step_roundtrip"] == "pass"
    assert ball.report.sections["roundtrip"]["vertex_deviation_mm"] < 1e-9
    assert ball.status is Status.SUCCESS
