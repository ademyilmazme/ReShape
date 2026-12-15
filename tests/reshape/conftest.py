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


@pytest.fixture(scope="session")
def part_bent(tmp_path_factory, part_shape):
    """Mode 3 input with a bending field: not reproduced by any rigid or similarity map."""
    from rsbench.deform import BendingParabolic

    csv = tmp_path_factory.mktemp("nodes_bend") / "nodes.csv"
    private = BRepBuilderAPI_Copy(part_shape, True, False).Shape()
    return make_mode3_input(
        private,
        BendingParabolic(0.3, 20.0, axis=(0, 0, 1), centre=(0, 0, 5), direction="cold_to_hot"),
        csv,
        deflection_mm=0.7,
    )


def _primitive(name: str):
    from OCC.Core.BRepPrimAPI import (
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeTorus,
    )

    ax = gp_Ax2(gp_Pnt(3, -2, 1), gp_Dir(0.2, 0.3, 1.0))
    return {
        "box": lambda: BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape(),
        "cylinder": lambda: BRepPrimAPI_MakeCylinder(ax, 10.0, 35.0).Shape(),
        "sphere": lambda: BRepPrimAPI_MakeSphere(gp_Pnt(3, -2, 1), 15.0).Shape(),
        "cone": lambda: BRepPrimAPI_MakeCone(ax, 15.0, 6.0, 30.0).Shape(),
        "torus": lambda: BRepPrimAPI_MakeTorus(ax, 22.0, 6.0).Shape(),
    }[name]()


PRIMITIVES = ("box", "cylinder", "sphere", "cone", "torus")


@pytest.fixture
def affine_case(tmp_path) -> Callable[..., dict]:
    """Factory ``affine_case(primitive, motion)`` with ``motion`` in rigid / expansion /
    contraction. Returns the shape, STEP and nodal paths and the exact ``rsbench`` field."""
    from rsbench.deform import RigidMotion, UniformExpansion

    def _make(primitive: str, motion: str) -> dict:
        shape = _primitive(primitive)
        if motion == "rigid":
            fld = RigidMotion(0.12, (0.3, 0.5, 1.0), (1, 2, 3), (4.0, -2.5, 1.5))
        elif motion == "expansion":
            fld = UniformExpansion(0.02 * 10.0, 10.0, centre=(1, -1, 2))
        else:
            fld = UniformExpansion(-0.02 * 10.0, 10.0, centre=(1, -1, 2))
        step = tmp_path / f"{primitive}.step"
        write_step(ShapeHandle.from_shape(shape, "t"), step)
        private = BRepBuilderAPI_Copy(shape, True, False).Shape()
        inp = make_mode3_input(
            private, fld, tmp_path / f"{primitive}_{motion}.csv", source="surface_sample",
            deflection_mm=0.5, n_samples=300, direction="cold_to_hot",
        )  # fmt: skip
        return {"shape": shape, "step": step, "csv": inp.csv_path, "field": fld, "nodes": inp}

    return _make
