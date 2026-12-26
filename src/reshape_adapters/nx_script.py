"""The one file that an NX session runs (report 40).

``run_journal.exe`` takes a single Python file and does not know ReShape's packages. The code that
runs inside NX is kept as ordinary modules (``nx_journal``) and put together here: the imports they
share first, then every module without its imports, in the order in which they build on each other.
The names of all modules therefore live side by side; a test keeps them apart."""

from __future__ import annotations

import ast
from functools import cache
from importlib.resources import files

ORDER = ("session", "measure", "solid", "sketch", "define", "features", "tree", "history", "change",
         "serve", "job")
HEAD = '''"""Written by ReShape. It runs in Siemens NX, in the folder with its request:

    run_journal.exe job.py -args request.json
"""
'''


def module_text(name: str) -> str:
    return (files(__package__) / "nx_journal" / f"{name}.py").read_text(encoding="utf-8")


def _split(text: str) -> tuple[list[str], str]:
    """The imports from outside and the rest, without the module's own text and its imports from
    beside it."""
    lines, tree, imports = text.splitlines(), ast.parse(text), []
    for k, node in enumerate(tree.body):
        doc = k == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not doc and not isinstance(node, ast.Import | ast.ImportFrom):
            continue
        span = slice(node.lineno - 1, node.end_lineno)
        if not doc and not getattr(node, "level", 0):
            imports.append(" ".join(s.strip() for s in lines[span]))
        lines[span] = [""] * (span.stop - span.start)
    return imports, "\n".join(lines).strip("\n")


@cache
def script() -> str:
    parts = [(name, *_split(module_text(name))) for name in ORDER]
    shared = sorted({line for _, imports, _ in parts for line in imports})
    bodies = (f"# {'=' * 40} {name}\n{body}\n" for name, _, body in parts)
    return "\n".join([HEAD, *shared, "", "", "\n\n".join(bodies)])


__all__ = ["ORDER", "module_text", "script"]
