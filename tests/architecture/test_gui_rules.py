"""Architecture rules for ``reshape_gui`` (02 sections 3-4), checked with ``ast``.

It may import from ``reshape`` only the public ``reshape.api``; otherwise the standard library,
PySide6, numpy, its own modules and OCC (display, STEP reading, face read-out). No ``print``.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

GUI = Path(__file__).resolve().parents[2] / "src" / "reshape_gui"
FILES = sorted(GUI.rglob("*.py"))
STDLIB = set(sys.stdlib_module_names)
OCC_ALLOWED = (
    # the viewer and reading the STEP file it shows (and the BREP versions of the repair
    # workspace, report 31: the file the edit operations number their faces by)
    "OCC.Display", "OCC.Core.STEPControl", "OCC.Core.IFSelect", "OCC.Core.Quantity",
    "OCC.Core.BRepTools",
    "OCC.Core.AIS", "OCC.Core.V3d", "OCC.Core.Graphic3d", "OCC.Core.TopoDS",
    "OCC.Core.Aspect", "OCC.Core.Prs3d",
    # the contour legend (AIS_ColorScale): its title and labels
    "OCC.Core.TCollection", "OCC.Core.TColStd",
    # display tessellation of plain arrays (triangle mesh, contour bands, point cloud)
    "OCC.Core.Poly", "OCC.Core.BRep", "OCC.Core.gp",
    # read-out of a picked face (surface type, area, extent) and the faces of a displayed shape
    "OCC.Core.BRepAdaptor", "OCC.Core.BRepGProp", "OCC.Core.GProp", "OCC.Core.GeomAbs",
    "OCC.Core.BRepBndLib", "OCC.Core.Bnd", "OCC.Core.TopAbs", "OCC.Core.TopExp",
    "OCC.Core.TopTools",
)  # fmt: skip
NUMPY_ALLOWED = {
    "numpy"
}  # arrays handed over by reshape.api (deviation field, nodal points) are drawn, not computed


def _imports(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield (node.module or ""), node.level


def test_package_is_found():
    assert FILES


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_imports_are_allowed(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for module, level in _imports(tree):
        if level:
            continue  # relative: inside reshape_gui
        top = module.split(".")[0]
        if top == "reshape":
            assert module == "reshape.api", f"{path.name}: {module}"
        elif top == "reshape_gui" or top in STDLIB or top == "PySide6" or top in NUMPY_ALLOWED:
            continue
        elif top == "OCC":
            assert any(module == m or module.startswith(m + ".") for m in OCC_ALLOWED), (
                f"{path.name}: {module}"
            )
        else:
            pytest.fail(f"{path.name}: disallowed import {module}")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_print(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
    ]
    assert not calls
