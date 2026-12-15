"""Architecture rules for ``reshape_gui`` (02 sections 3-4), checked with ``ast``.

It may import from ``reshape`` only the public ``reshape.api``; otherwise the standard library,
PySide6, its own modules and OCC (display and STEP reading only). No ``print``.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

GUI = Path(__file__).resolve().parents[2] / "src" / "reshape_gui"
FILES = sorted(GUI.rglob("*.py"))
STDLIB = set(sys.stdlib_module_names)
OCC_ALLOWED = ("OCC.Display", "OCC.Core.STEPControl", "OCC.Core.IFSelect", "OCC.Core.Quantity",
               "OCC.Core.AIS", "OCC.Core.V3d", "OCC.Core.Graphic3d", "OCC.Core.TopoDS",
               "OCC.Core.Aspect", "OCC.Core.Prs3d")  # fmt: skip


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
        elif top == "reshape_gui" or top in STDLIB or top == "PySide6":
            continue
        elif top == "OCC":
            assert module.startswith(OCC_ALLOWED), f"{path.name}: {module}"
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
