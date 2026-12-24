"""A face with nodes on its border only, or without nodes on a large part of it, is named with the
size of that part; a small face between the nodes of a coarse mesh is not."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

import reshape.api as api
from reshape.core.config import NodalThresholds
from reshape.core.tolerance import ToleranceSpec
from reshape.kernel import ShapeHandle, write_step
from reshape.morph import parse_nodal_text, validate_nodal

SIZE = np.array([60.0, 40.0, 2.0])  # a plate thinner than the node spacing times four


def _plate(size=SIZE) -> ShapeHandle:
    return ShapeHandle.from_shape(BRepPrimAPI_MakeBox(*map(float, size)).Shape(), "test")


def _elements(size, across) -> np.ndarray:
    """The nodes of a block of equal elements, those on its surface."""
    grids = [np.linspace(0, s, round(s / h) + 1) for s, h in zip(size, across, strict=True)]
    X = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    return X[(np.isclose(X, 0) | np.isclose(X, size)).any(axis=1)]


def _nodes(spacing: float = 1.0) -> np.ndarray:
    grids = [np.linspace(0, s, max(1, round(s / spacing)) + 1) for s in SIZE]
    X = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    return X[(np.isclose(X, 0) | np.isclose(X, SIZE)).any(axis=1)]


def _off_border(X: np.ndarray, by: float) -> np.ndarray:
    """The nodes on the top that are at least ``by`` from its border."""
    return np.isclose(X[:, 2], SIZE[2]) & (np.minimum(X, SIZE - X)[:, :2] >= by - 1e-9).all(axis=1)


def _table(X: np.ndarray, U: np.ndarray) -> str:
    rows = (",".join([str(i + 1), *map(repr, r)]) for i, r in enumerate(np.c_[X, U].tolist()))
    return "# units: mm\nid,x,y,z,ux,uy,uz\n" + "\n".join(rows) + "\n"


def _coverage(handle: ShapeHandle, X: np.ndarray, **thresholds):
    field = parse_nodal_text(_table(X, np.full_like(X, 0.1)), name="n")
    check = validate_nodal(field, handle, NodalThresholds(**thresholds)).get("face_coverage")
    assert check.status == "pass"  # every face has a node
    return check.message, check.values.get("faces_far_from_nodes")


@pytest.mark.parametrize(("by", "least", "most"), [(1.0, 0.6, 0.8), (10.0, 0.05, 0.3)],
                         ids=["whole", "middle"])  # fmt: skip
def test_a_face_without_nodes_inside_is_named_with_its_size(by, least, most):
    """Those on the other side of the plate, 2 mm below, do not count."""
    X = _nodes()
    message, bare = _coverage(_plate(), X[~_off_border(X, by)])
    assert bare is not None
    (found,) = bare
    assert found["face"] in message
    assert least < found["share_of_face"] < most
    assert found["area_mm2"] == pytest.approx(found["share_of_face"] * SIZE[0] * SIZE[1], rel=1e-6)
    assert found["node_spacing_mm"] == pytest.approx(1.0)
    reach = 20.0 if by == 1.0 else 11.0  # half the width, or to the edge of the hole
    assert found["reach_mm"] == pytest.approx(reach, abs=0.75)


def test_faces_with_nodes_everywhere_are_not_named():
    for X, thresholds in ((_nodes(), {}), (_nodes(2.0), {}), (_nodes(), {"max_check_nodes": 500})):
        assert not _coverage(_plate(), X, **thresholds)[1]


@pytest.mark.parametrize(("size", "across"), [
    ((120.0, 80.0, 0.5), (3.0, 3.0, 0.5)),
    ((120.0, 80.0, 0.8), (5.0, 5.0, 0.8)),
    ((100.0, 60.0, 20.0), (8.0, 1.0, 1.0)),
], ids=["sheet 0.5", "sheet 0.8", "long elements"])  # fmt: skip
def test_the_shape_of_the_elements_is_no_gap(size, across):
    """The node nearest to one of a thin sheet is that across the sheet: it says nothing of how far
    apart the nodes on a side of it are."""
    assert not _coverage(_plate(size), _elements(size, across))[1]


@pytest.mark.parametrize(("thickness", "across"), [(1.0, 5.0), (0.8, 5.0), (1.0, 3.0)])
def test_the_nodes_on_the_other_side_of_a_thin_sheet_do_not_count(thickness, across):
    """However thin it is against its elements."""
    size = np.array([120.0, 80.0, thickness])
    X = _elements(size, (across, across, thickness))
    inside = np.isclose(X[:, 2], thickness) & (np.minimum(X, size - X)[:, :2] > 1e-6).all(axis=1)
    (found,) = _coverage(_plate(size), X[~inside])[1]
    assert (found["face"], found["node_spacing_mm"]) == ("ref:F6", pytest.approx(across, rel=0.02))
    assert found["reach_mm"] == pytest.approx(40.0, abs=across)
    assert found["share_of_face"] > 0.3


def test_small_faces_between_the_nodes_of_a_coarse_mesh_are_not_named():
    axis = gp_Ax2(gp_Pnt(12.5, 12.5, 0.0), gp_Dir(0, 0, 1))
    hole = BRepPrimAPI_MakeCylinder(axis, 1.0, SIZE[2]).Shape()
    part = ShapeHandle.from_shape(BRepAlgoAPI_Cut(_plate().shape, hole).Shape(), "test")
    assert part.index.surface_types.count("cylinder") == 1
    assert not _coverage(part, _nodes(5.0), node_far_mm=3.0)[1]


@pytest.mark.parametrize("path", ["affine", "morph"])
def test_the_run_warns_whatever_its_path(path, tmp_path):
    """A dent that no node sees, on a part that is otherwise moved, or bent."""
    write_step(_plate(), tmp_path / "plate.step")
    X = _nodes(2.0)
    X = X[~_off_border(X, 2.0)]
    U = np.tile([0.5, 0.0, 0.0], (len(X), 1))
    if path == "morph":
        U[:, 2] = 1e-3 * (X[:, 0] - 30.0) ** 2
    (tmp_path / "nodes.csv").write_text(_table(X, U), encoding="utf-8")
    r = api.morph_cad(tmp_path / "plate.step", tmp_path / "nodes.csv", tolerance=ToleranceSpec(0.1),
                      semantics="forward", output_dir=tmp_path / "job")  # fmt: skip
    assert ("morph" in r.report.sections) == (path == "morph")
    (said,) = (i for i in r.issues if i.code == "NODAL.UNCOVERED_FACES")
    assert said.severity.value == "warning"
    assert "mm2 of ref:F6" in said.message
    assert said.entities == ("ref:F6",)
