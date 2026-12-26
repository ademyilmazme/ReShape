"""What runs inside Siemens NX is one file made of several modules (report 40)."""

from __future__ import annotations

import ast
import builtins
from collections import Counter

from reshape_adapters.nx_script import ORDER, module_text, script

NX_PYTHON = (3, 12)  # the Python in NX 2506
# The low-level functions the journal may call, by the class that has them in NX 2506. A stand-in
# for NX has every name in every class: such a mistake shows only in NX, in the branch that is
# taken once in forty parts.
OF_NX = {
    "Modeling": {
        "AskEdgeTolerance",
        "AskFaceData",
        "AskFaceParm",
        "AskFaceProps",
        "AskFaceUvMinmax",
        "AskMassProps3d",
        "AskMinimumDist3",
        "AskPointContainment",
        "UpdateAllFeatures",
        "ValidateBody",
    },
    "ModlGeneral": {"AskBoundingBox", "AskCurveProps", "CreateSpline"},
    "So": {"AskParents"},
    "Tag": {"AskHandleOfTag"},
    "Uf": {"GetFailMessage"},
}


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


def _low_level_class(node: ast.expr) -> str | None:
    """``X`` of ``uf().X``."""
    if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Call):
        return None
    called = node.value.func
    return node.attr if isinstance(called, ast.Name) and called.id == "uf" else None


def _low_level_calls(function: ast.FunctionDef) -> set[tuple[str, str]]:
    """``(X, Y)`` of each ``uf().X.Y``, also where a name stands for ``uf().X``."""
    names, nodes = {}, list(ast.walk(function))
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            pair = (n.targets[0], n.value)
            both = all(isinstance(x, ast.Tuple) for x in pair)
            for a, b in zip(*(x.elts for x in pair), strict=True) if both else (pair,):
                if isinstance(a, ast.Name) and (of := _low_level_class(b)):
                    names[a.id] = of
    out = set()
    for n in nodes:
        if isinstance(n, ast.Attribute):
            of = _low_level_class(n.value)
            of = names.get(n.value.id) if isinstance(n.value, ast.Name) else of
            if of:
                out.add((of, n.attr))
    return out


def test_every_low_level_function_is_asked_of_the_class_that_has_it():
    functions = [n for n in ast.walk(ast.parse(script())) if isinstance(n, ast.FunctionDef)]
    asked = set().union(*map(_low_level_calls, functions))
    assert asked == {(of, name) for of, names in OF_NX.items() for name in names}


def test_it_starts_only_when_nx_runs_it():
    last = ast.parse(script()).body[-1]
    assert isinstance(last, ast.If)
    assert ast.unparse(last.test) == "__name__ == '__main__'"
