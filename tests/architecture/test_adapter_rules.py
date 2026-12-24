"""``reshape_adapters`` uses only the public ``reshape.api`` and the standard library. What runs
inside a CAD system (``*_journal``) uses that system's own modules, and nothing of ReShape: it is
handed over as one text and gets its data as files."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "src" / "reshape_adapters"
INSIDE = {"nx_journal": "NXOpen"}


def test_adapters_import_only_the_public_api_and_the_stdlib():
    bad = []
    for f in PKG.rglob("*.py"):
        inside = INSIDE.get(f.parent.name)
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                root = n.split(".")[0]
                if root in sys.stdlib_module_names or (root == inside and f.stem != "__init__"):
                    continue
                if n not in ("reshape", "reshape.api") or inside:
                    bad.append(f"{f.name}: {n}")
    assert not bad, bad


def test_nothing_outside_imports_what_runs_inside_a_cad_system():
    bad = []
    for f in PKG.parent.rglob("*.py"):
        if f.parent.name in INSIDE:
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Import | ast.ImportFrom):
                continue
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(k in n.split(".") for n in names for k in INSIDE):
                bad.append(f.name)
    assert not bad, bad
