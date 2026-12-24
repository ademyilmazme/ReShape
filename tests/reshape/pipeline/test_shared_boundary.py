"""A result whose edges are not proven to lie on their faces is delivered with a warning."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder

import reshape.api as api
from reshape.core.issues import Severity
from reshape.kernel import ShapeHandle, inject_fault, write_step
from reshape.kernel.certify import boundary_spans, span_summary
from reshape.pipeline import Status
from reshape.pipeline.acceptance import boundary_issue, result_class

UNPROVEN = "VALIDATION.SHARED_BOUNDARY_UNPROVEN"
FAULT = RuntimeError("OpenCASCADE Error [Standard_Failure]: forced by the test")
PASSED = {f"S{i}": "pass" for i in range(1, 7)} | {
    "strict_predicate": "pass",
    "step_roundtrip": "pass",
}


@pytest.fixture(scope="module")
def rod() -> ShapeHandle:
    return ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), "rod")


@pytest.mark.parametrize("known", ["nothing", "a part"])
def test_edges_that_are_not_proven_give_a_warning_and_no_pass(rod, known):
    """No certificate at all, or one that ran out of its budget: both counted as within the
    target without a message. A complete one still does."""
    section = None if known == "nothing" else span_summary(*boundary_spans(rod, max_pieces=1))
    verdicts = dict(PASSED)
    issue = boundary_issue(section, 0.1, verdicts)
    assert issue is not None
    assert (issue.code, issue.severity) == (UNPROVEN, Severity.WARNING)
    assert verdicts["shared_boundary"] in ("not_evaluated", "inconclusive")
    assert result_class(verdicts, "pass") == "shared_boundary_unproven"

    proven = span_summary(*boundary_spans(rod))
    assert boundary_issue(proven, 0.1, verdicts) is None
    assert result_class(verdicts, "pass") == "within_target"


def test_a_run_without_a_certificate_is_no_plain_success(tmp_path):
    """The kernel fails while the edges of the exported box are examined: this ended as SUCCESS,
    within the target, with no trace in the verdicts."""
    size = (20.0, 16.0, 10.0)
    write_step(ShapeHandle.from_shape(BRepPrimAPI_MakeBox(*size).Shape(), "box"),
               tmp_path / "box.step")  # fmt: skip
    axes = [np.linspace(0.0, x, n) for x, n in zip(size, (11, 9, 6), strict=True)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    X = X[((X == 0.0) | (X == size)).any(axis=1)]
    rows = (f"{i},{x},{y},{z},0.0,0.0,{0.3 * math.sin(x / 6.0)}"
            for i, (x, y, z) in enumerate(X.tolist(), 1))  # fmt: skip
    (tmp_path / "nodes.csv").write_text("NodeID,X,Y,Z,UX,UY,UZ\n" + "\n".join(rows))
    with inject_fault("boundary_spans", FAULT):
        run = api.morph_cad(tmp_path / "box.step", tmp_path / "nodes.csv", tolerance="coarse",
                            semantics="forward", direction="cold_to_hot")  # fmt: skip
    assert run.status is Status.SUCCESS_WITH_WARNINGS
    assert UNPROVEN in [i.code for i in run.issues]
    assert run.report.verdicts["result_class"] == "shared_boundary_unproven"
