"""Fixtures for the production-package tests: a small part, its STEP file and nodal files.

Parts are generated with OpenCascade directly; nodal files with ``rsbench.deform`` fields and
``write_nodal_file`` (tests may import rsbench, ``src`` may not). Nothing here depends on the
Git-ignored ``data/`` directory.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from rsbench.deform import UniformExpansion, make_mode3_input, write_nodal_file

from reshape.kernel import ShapeHandle, write_step
from reshape.morph import NodalField, read_nodal_file

#: 40 x 30 x 20 box centred at the origin with an r = 5 through-hole along Z.
BOX = (40.0, 30.0, 20.0)
HOLE_RADIUS = 5.0


@pytest.fixture(scope="session")
def part_shape():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), *BOX).Shape()
    hole = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), HOLE_RADIUS, 24.0
    ).Shape()
    return BRepAlgoAPI_Cut(box, hole).Shape()


@pytest.fixture(scope="session")
def part_handle(part_shape) -> ShapeHandle:
    return ShapeHandle.from_shape(part_shape, "test:part")


@pytest.fixture(scope="session")
def part_step(tmp_path_factory, part_handle) -> Path:
    path = tmp_path_factory.mktemp("part") / "part.step"
    write_step(part_handle, path)
    return path


@pytest.fixture(scope="session")
def part_nodes(tmp_path_factory, part_shape):
    """Mode 3 input on the nominal CAD: vertices of a tessellation, exact expansion field."""
    csv = tmp_path_factory.mktemp("nodes") / "nodes.csv"
    # rsbench tessellates the shape it is given in place: hand it a private copy
    private = BRepBuilderAPI_Copy(part_shape, True, False).Shape()
    return make_mode3_input(
        private,
        UniformExpansion(0.1, 10.0, direction="cold_to_hot"),
        csv,
        deflection_mm=0.7,
    )


@pytest.fixture(scope="session")
def part_field(part_nodes) -> NodalField:
    return read_nodal_file(part_nodes.csv_path, semantics="forward", direction="cold_to_hot")


@pytest.fixture
def write_nodes(tmp_path) -> Callable[..., Path]:
    """Factory: ``write_nodes(ids, X, U, name="n.csv", units="mm", **writer_kwargs)``."""

    def _write(ids, X, U, name="n.csv", units="mm", metadata=None, **kw) -> Path:
        meta = {} if units is None else {"units": units}
        meta.update(metadata or {})
        return write_nodal_file(tmp_path / name, ids, X, U, meta, **kw)

    return _write


@pytest.fixture
def nodes_arrays(part_nodes):
    """Fresh copies of the part's node ids, coordinates and displacements."""
    return part_nodes.ids.copy(), part_nodes.X.copy(), part_nodes.U.copy()
