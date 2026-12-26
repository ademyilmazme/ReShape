# ruff: noqa: PT018, PT011
"""Architecture rules of 02 sections 3-4, checked by parsing every module with ``ast``.

- only ``reshape.kernel`` imports ``OCC``; ``core`` imports only the standard library and NumPy;
- nothing under ``src`` imports ``rsbench``, ``research``, ``morphing``, ``tests`` or PySide6;
- package imports follow the allowed-edges table and have no cycles;
- hygiene rules of the Phase 4 instructions: no ``print`` or ``sys.exit`` or handler attachment
  in the library, no module over 600 lines, no ``utils``/``helpers`` modules, no abstract base
  classes, dataclasses frozen with slots.
"""

from __future__ import annotations

import ast
import sys
from collections import Counter
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
PACKAGE = SRC / "reshape"

# Direct edges of the dependency diagram (02 section 3). Everything reachable is allowed.
# Deviation (docs/architecture/18): ``cli`` may call ``api`` so the CLI cannot diverge from it.
DIRECT_EDGES: dict[str, set[str]] = {
    "core": set(),
    "ir": set(),
    "mesh": {"core"},
    "geometry": {"core"},
    "surfnet": {"geometry"},  # shared vertices, edges and the faces that follow them (report 39)
    "fitting": {"geometry", "mesh"},
    "kernel": {"surfnet", "mesh", "ir"},
    "validation": {"kernel"},
    "recon": {"fitting", "kernel", "validation"},
    "features": {"recon", "ir"},
    "reference": {"fitting", "kernel", "morph"},
    "morph": {"fitting", "kernel", "validation"},
    "pipeline": {"recon", "features", "reference", "morph"},
    "edit": {"recon", "reference"},  # the CAD repair workspace (report 31)
    "retopo": {"recon"},  # the Retopology workspace on Mode 1's segmentation (report 34)
    "native": {"kernel", "validation", "morph"},  # editing a native feature history (report 43)
    "api": {"pipeline", "edit", "retopo", "native"},
    "cli": {"pipeline", "api"},
    "root": {"cli"},  # reshape/__init__.py and __main__.py
}
PACKAGES = set(DIRECT_EDGES)
ROOT_IMPORTERS = {"pipeline", "api", "cli"}  # may read ``reshape.__version__``

STDLIB = set(sys.stdlib_module_names)
THIRD_PARTY: dict[str, set[str]] = {
    "core": {"numpy"},
    "ir": set(),
    "mesh": {"numpy", "scipy", "rtree", "trimesh"},
    "geometry": {"numpy", "scipy"},
    "surfnet": {"numpy", "scipy"},
    "fitting": {"numpy", "scipy"},
    "kernel": {"numpy", "OCC"},
    "validation": {"numpy", "scipy", "rtree"},
    "recon": {"numpy", "scipy", "rtree"},
    "features": {"numpy", "scipy", "rtree"},
    "reference": {"numpy", "scipy", "rtree"},
    "morph": {"numpy", "scipy", "rtree"},
    "pipeline": set(),
    "edit": {"numpy"},
    "retopo": {"numpy", "scipy"},
    "native": {"numpy", "scipy"},
    "api": set(),
    "cli": set(),
    "root": set(),
}
FORBIDDEN_ROOTS = {"rsbench", "research", "morphing", "tests", "PySide6", "benchmarks"}


def _closure() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for pkg in DIRECT_EDGES:
        seen: set[str] = set()
        stack = list(DIRECT_EDGES[pkg])
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(DIRECT_EDGES[p])
        out[pkg] = seen | {pkg}
    return out


ALLOWED = _closure()


def package_of(module: str) -> str:
    """``reshape.kernel.io`` -> ``kernel``; ``reshape.api`` -> ``api``; ``reshape`` -> ``root``."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[1] in PACKAGES else "root"


def module_name(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def parse_modules() -> dict[str, tuple[Path, ast.Module]]:
    return {
        module_name(p): (p, ast.parse(p.read_text(encoding="utf-8"), filename=str(p)))
        for p in sorted(PACKAGE.rglob("*.py"))
    }


def imports_of(module: str, is_package: bool, tree: ast.Module) -> list[str]:
    """Absolute dotted names imported by ``tree`` (relative imports resolved)."""
    here = module.split(".") if is_package else module.split(".")[:-1]
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = here[: len(here) - (node.level - 1)]
                prefix = ".".join(base + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            if node.module is None and node.level:
                found += [f"{prefix}.{a.name}" for a in node.names]
            else:
                found.append(prefix)
                found += [f"{prefix}.{a.name}" for a in node.names]
    return found


def violations(modules: dict[str, tuple[Path, ast.Module]]) -> list[str]:
    problems: list[str] = []
    edges: dict[str, set[str]] = {p: set() for p in PACKAGES}
    for name, (path, tree) in modules.items():
        pkg = package_of(name)
        is_package = path.name == "__init__.py"
        for target in imports_of(name, is_package, tree):
            top = target.split(".")[0]
            if top in FORBIDDEN_ROOTS:
                problems.append(f"{name} imports forbidden {target}")
            elif top == "reshape":
                parts = target.split(".")
                other = package_of(".".join(parts[:2])) if len(parts) > 1 else "root"
                if other == "root" and len(parts) > 2 and parts[2] in PACKAGES:
                    other = parts[2]  # ``from reshape import kernel`` style
                if other == "root":
                    if pkg not in ROOT_IMPORTERS and pkg != "root":
                        problems.append(f"{name} imports the root package ({target})")
                    continue
                if other != pkg:
                    edges[pkg].add(other)
                if other not in ALLOWED[pkg]:
                    problems.append(f"{name} ({pkg}) must not import {target} ({other})")
            elif top in STDLIB:
                continue
            elif top not in THIRD_PARTY[pkg]:
                problems.append(f"{name} ({pkg}) imports third-party {target}")
    for start in PACKAGES:  # package-level cycles
        stack, seen = list(edges[start]), set()
        while stack:
            p = stack.pop()
            if p == start:
                problems.append(f"import cycle through package {start}")
                break
            if p not in seen:
                seen.add(p)
                stack.extend(edges[p])
    return problems


@pytest.fixture(scope="module")
def modules():
    mods = parse_modules()
    assert len(mods) > 30  # the walk found the package
    return mods


def test_allowed_edges_cover_every_package(modules):
    assert {package_of(m) for m in modules} <= PACKAGES


def test_no_dependency_rule_is_violated(modules):
    assert violations(modules) == []


def test_only_kernel_imports_occ(modules):
    offenders = []
    for name, (path, tree) in modules.items():
        roots = {t.split(".")[0] for t in imports_of(name, path.name == "__init__.py", tree)}
        if "OCC" in roots and package_of(name) != "kernel":
            offenders.append(name)
    assert offenders == []
    kernel_users = [n for n in modules if package_of(n) == "kernel"]
    assert any("OCC" in {t.split(".")[0] for t in imports_of(n, False, modules[n][1])}
               for n in kernel_users)  # fmt: skip


def test_core_imports_only_stdlib_and_numpy(modules):
    for name, (path, tree) in modules.items():
        if package_of(name) != "core":
            continue
        for target in imports_of(name, path.name == "__init__.py", tree):
            top = target.split(".")[0]
            assert top in STDLIB | {"numpy", "reshape"}, f"{name} imports {target}"


def test_the_checker_detects_violations():
    """The rules are not vacuous: synthetic offenders are reported."""

    def mod(name, source, init=False):
        path = SRC / "reshape" / (name.replace(".", "/") + ("/__init__.py" if init else ".py"))
        return name, (path, ast.parse(source))

    bad = dict(
        [
            mod("reshape.core.x", "import OCC.Core.gp\n"),
            mod("reshape.core.y", "import scipy\n"),
            mod("reshape.mesh.z", "from ..kernel import io\n"),
            mod("reshape.kernel.k", "from rsbench import tolerances\n"),
            mod("reshape.morph.m", "import PySide6\nimport tests.helper\n"),
            mod("reshape.morph.n", "from reshape.pipeline import job\n"),
            mod("reshape.pipeline.cyc", "from ..morph import a\n"),
            mod("reshape.validation.v", "from reshape.morph import a\n"),
            mod("reshape.api", "import numpy\n"),
        ]
    )
    text = "\n".join(violations(bad))
    for needle in (
        "core.x (core) imports third-party OCC.Core.gp",
        "core.y (core) imports third-party scipy",
        "mesh.z (mesh) must not import",
        "forbidden rsbench",
        "forbidden PySide6",
        "forbidden tests.helper",
        "morph.n (morph) must not import",
        "api (api) imports third-party numpy",
        "import cycle",
    ):
        assert needle in text, needle


def test_relative_imports_are_resolved():
    tree = ast.parse("from . import a\nfrom .b import c\nfrom ..core import d\nfrom .. import e\n")
    got = imports_of("reshape.kernel.io", False, tree)
    assert "reshape.kernel.a" in got
    assert "reshape.kernel.b" in got
    assert "reshape.core" in got
    assert "reshape.e" in got
    assert "reshape.kernel.x" in imports_of("reshape.kernel", True, ast.parse("from . import x"))


def test_modules_are_small_and_not_named_utils(modules):
    for name, (path, _) in modules.items():
        assert path.read_text(encoding="utf-8").count("\n") <= 600, f"{name} is over 600 lines"
        assert path.stem not in {"utils", "helpers", "util", "helper"}, name


def _calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def test_library_never_prints_exits_or_attaches_handlers(modules):
    for name, (_path, tree) in modules.items():
        for call in _calls(tree):
            fn = call.func
            if isinstance(fn, ast.Name) and fn.id == "print":
                assert name == "reshape.cli", f"print() in {name}"
            if isinstance(fn, ast.Attribute):
                if fn.attr == "exit" and getattr(fn.value, "id", "") == "sys":
                    assert name in ("reshape.__main__",), f"sys.exit in {name}"
                if fn.attr in ("addHandler", "basicConfig", "dictConfig"):
                    # the worker process attaches the handler that forwards its log (VS4)
                    allowed = ("reshape.cli", "reshape", "reshape.pipeline.worker")
                    assert name in allowed, f"{fn.attr} in {name}"


def test_root_package_adds_only_a_null_handler():
    tree = parse_modules()["reshape"][1]
    handlers = [ast.unparse(c) for c in _calls(tree) if getattr(c.func, "attr", "") == "addHandler"]
    assert handlers == ["logging.getLogger('reshape').addHandler(logging.NullHandler())"]


def test_no_abstract_base_classes(modules):
    for name, (_path, tree) in modules.items():
        roots = {t.split(".")[0] for t in imports_of(name, False, tree)}
        assert "abc" not in roots, f"{name} uses abc"


def test_dataclasses_are_frozen_with_slots(modules):
    mutable_by_design = {"StageRecord"}  # filled in while the stage runs
    for name, (_path, tree) in modules.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for dec in node.decorator_list:
                if ast.unparse(dec).startswith("dataclass"):
                    kwargs = {k.arg: getattr(k.value, "value", None)
                              for k in getattr(dec, "keywords", [])}  # fmt: skip
                    assert kwargs.get("slots") is True, f"{name}.{node.name} needs slots=True"
                    if node.name not in mutable_by_design:
                        assert kwargs.get("frozen") is True, f"{name}.{node.name} must be frozen"


def test_test_files_have_names_of_their_own():
    """The test folders are no packages: two files of one name end a run of the whole suite."""
    names = Counter(p.name for p in Path(__file__).resolve().parents[1].rglob("test_*.py"))
    assert [name for name, n in names.items() if n > 1] == []
