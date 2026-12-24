"""A failed criterion is traced to the stage where it began, not to the last symptom."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

import reshape.api as api
import reshape.pipeline.morph_path as morph_path
from reshape.kernel import ShapeHandle, write_step
from reshape.surfnet.diagnose import Finding, Kind

SIZE = np.array([20.0, 16.0, 10.0])


def _bent_nodes(path):
    """Nodes on the faces of the box, 2 mm apart, moved along z by a wave in x."""
    axes = [np.linspace(0.0, size, round(size / 2) + 1) for size in SIZE]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    X = X[((X == 0.0) | (X == SIZE)).any(axis=1)]
    rows = (f"{i},{x},{y},{z},0.0,0.0,{0.3 * math.sin(x / 6.0)}"
            for i, (x, y, z) in enumerate(X.tolist(), 1))  # fmt: skip
    path.write_text("NodeID,X,Y,Z,UX,UY,UZ\n" + "\n".join(rows))
    return path


def _raise_tolerance(handle: ShapeHandle, edge: str, tol: float) -> None:
    BRep_Builder().UpdateEdge(handle.index.edge(edge), tol)


@pytest.fixture(scope="module")
def network(tmp_path_factory):
    """The ``network_consistency`` section of a small morph at 0.10 mm with faults put in: the
    conversion leaves E1 (faces F1, F3) a tolerance of 0.05 mm, the correction of F4 fails, and in
    the result E7 (faces F2, F4) has 0.3 mm and F4 cuts F6."""
    path = tmp_path_factory.mktemp("box")
    write_step(ShapeHandle.from_shape(BRepPrimAPI_MakeBox(*SIZE.tolist()).Shape(), "box"),
               path / "box.step")  # fmt: skip
    convert, update = morph_path.nurbs_convert, morph_path.update_geometry
    fitting, conclude = morph_path.fitting_stages, morph_path.conclude

    def converted(reference):
        model = convert(reference)
        _raise_tolerance(model.handle, "ref:E1", 0.05)
        return model

    def updated(*args, **kwargs):
        result = update(*args, **kwargs)
        _raise_tolerance(result.handle, "ref:E7", 0.3)
        return result

    def fitted(info):
        refused = Finding(Kind.FITTING, "F4", "its correction was refused", 0.3)
        return [replace(s, findings=(*s.findings, refused)) if s.name == "correction" else s
                for s in fitting(info)]  # fmt: skip

    def concluded(*args, **kwargs):
        out = conclude(*args, **kwargs)
        s4 = next(c for c in out.sections["strict_validation"]["criteria"] if c["id"] == "S4")
        s4["status"] = "fail"
        s4["details"] = {"relative": {"reasons": [], "witnesses": [{"pair": [4, 6]}]}}
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(morph_path, "nurbs_convert", converted)
        patch.setattr(morph_path, "update_geometry", updated)
        patch.setattr(morph_path, "fitting_stages", fitted)
        patch.setattr(morph_path, "conclude", concluded)
        run = api.morph_cad(path / "box.step", _bent_nodes(path / "nodes.csv"),
                            tolerance="coarse", semantics="forward",
                            direction="cold_to_hot")  # fmt: skip
    return run.report.sections["network_consistency"]


def test_a_tolerance_grown_by_the_conversion_is_a_finding_of_that_stage(network):
    """0.05 mm where 0.025 mm are allowed: measured before too, but no finding, and the
    correction two stages later was called the first one with a problem."""
    stage = next(s for s in network["stages"] if s["stage"] == "converted")
    assert stage["unresolved"] == 1
    found = stage["listed"][0]
    assert (found["entity"], found["faces"]) == ("E1", ["F1", "F3"])
    assert (found["measured_mm"], found["limit_mm"]) == pytest.approx((0.05, 0.025))
    assert network["first_unresolved"]["stage"] == "converted"


def test_a_failed_edge_is_traced_through_the_faces_that_meet_there(network):
    """S6 names E7, the network's finding names F4: the origin was None, 'consistent
    throughout'."""
    found = network["origin_of_open_criteria"]["S6"]
    assert found is not None
    assert (found["stage"], found["entities"]) == ("correction", ["F4"])


def test_an_intersection_is_traced_through_the_faces_of_its_witness(network):
    """A proven intersection leaves no open reasons: S4 was missing from the answer."""
    found = network["origin_of_open_criteria"].get("S4")
    assert found is not None
    assert (found["stage"], found["entities"]) == ("correction", ["F4"])
