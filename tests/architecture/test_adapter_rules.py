"""``reshape_adapters`` uses only the public ``reshape.api`` (and the standard library)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "src" / "reshape_adapters"


def test_adapters_import_only_the_public_api_and_the_stdlib():
    bad = []
    for f in PKG.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                root = n.split(".")[0]
                if n.startswith("reshape.") and n != "reshape.api":
                    bad.append(f"{f.name}: {n}")
                elif root not in sys.stdlib_module_names and root not in ("reshape",):
                    bad.append(f"{f.name}: {n}")
    assert not bad, bad
