"""What runs inside Siemens NX is one file made of several modules (report 40)."""

from __future__ import annotations

import ast
import builtins
from collections import Counter

from reshape_adapters.nx_script import ORDER, module_text, script

NX_PYTHON = (3, 12)  # the Python in NX 2506


def _names(node: ast.stmt) -> list[str]:
    if isinstance(node, ast.FunctionDef | ast.ClassDef):
        return [node.name]
    targets = node.targets if isinstance(node, ast.Assign) else []
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def test_the_python_of_nx_can_read_it():
    ast.parse(script(), feature_version=NX_PYTHON)


def test_nothing_of_reshape_is_left_to_import():
    tree = ast.parse(script())
    froms = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not [n.module for n in froms if n.level]
    assert not [n for n in {f.module for f in froms} | names if n and n.startswith("reshape")]


def test_the_modules_do_not_overwrite_each_other():
    names = Counter(n for m in ORDER for s in ast.parse(module_text(m)).body for n in _names(s))
    assert [n for n, k in names.items() if k > 1] == []


def test_every_name_it_uses_is_there():
    nodes = list(ast.walk(ast.parse(script())))
    known = set(dir(builtins)) | {"__name__", "__file__"}
    known |= {n.name for n in nodes if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    known |= {n.arg for n in nodes if isinstance(n, ast.arg)}
    known |= {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    known |= {n.name for n in nodes if isinstance(n, ast.ExceptHandler)}
    for n in nodes:
        if isinstance(n, ast.Import | ast.ImportFrom):
            known |= {(a.asname or a.name).split(".")[0] for a in n.names}
    assert sorted({n.id for n in nodes if isinstance(n, ast.Name)} - known) == []


def test_it_starts_only_when_nx_runs_it():
    last = ast.parse(script()).body[-1]
    assert isinstance(last, ast.If)
    assert ast.unparse(last.test) == "__name__ == '__main__'"
