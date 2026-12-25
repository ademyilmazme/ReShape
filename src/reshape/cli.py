"""Command-line interface (``python -m reshape`` or ``scripts/reshape.py``).

Commands: ``morph`` (``--worker`` for a budgeted worker process), ``check-nodes``,
``--version``. Exit codes: 0 success, 1 failed, 2 usage
error, 3 not resolvable or inconclusive, 130 cancelled. This is the one place that prints and
attaches a console log handler (the library does neither, 02 section 5).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from . import __version__
from .api import (
    Execution,
    accuracy_lines,
    check_nodal_file,
    classify,
    consistency_line,
    morph_cad,
    morph_to_mesh,
    reconstruct_mesh,
    warning_reason,
)
from .core.config import ConfigError, FieldSemantics
from .core.tolerance import DEFAULT_TIER, TIERS_MM, ToleranceSpec
from .pipeline import RunResult, Status

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NOT_RESOLVABLE, EXIT_CANCELLED = 0, 1, 2, 3, 130
EXIT_WARNINGS = 4  # success with warnings: valid geometry, with a warning (``warning_reason``)
_EXIT = {
    Status.SUCCESS: EXIT_OK,
    Status.SUCCESS_WITH_WARNINGS: EXIT_WARNINGS,
    Status.FAILED: EXIT_FAILED,
    Status.NOT_RESOLVABLE: EXIT_NOT_RESOLVABLE,
    Status.INCONCLUSIVE: EXIT_NOT_RESOLVABLE,
    Status.CANCELLED: EXIT_CANCELLED,
}


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not (value > 0 and value < float("inf")):
        raise argparse.ArgumentTypeError(f"must be positive and finite: {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reshape", description="ReShape: mesh-to-CAD and CAD morphing on OpenCascade."
    )
    parser.add_argument("--version", action="version", version=f"reshape {__version__}")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more log output")
    sub = parser.add_subparsers(dest="command")

    morph = sub.add_parser("morph", help="morph a reference CAD with a nodal displacement file")
    morph.add_argument("--reference", required=True, help="reference STEP file")
    morph.add_argument("--nodes", required=True, help="nodal CSV/TXT: Node ID, X, Y, Z, UX, UY, UZ")
    target = morph.add_mutually_exclusive_group()
    target.add_argument(
        "--tier",
        choices=sorted(TIERS_MM, key=TIERS_MM.get),
        help=f"named target (default {DEFAULT_TIER}, {TIERS_MM[DEFAULT_TIER]:g} mm)",
    )
    target.add_argument("--target-mm", type=_positive, help="absolute target in mm")
    target.add_argument("--target-rel", type=_positive, help="target as fraction of the diagonal")
    morph.add_argument(
        "--semantics", required=True, choices=[m.value for m in FieldSemantics],
        help="what the field means (recorded label, never inferred)",
    )  # fmt: skip
    morph.add_argument(
        "--direction", default="unspecified",
        choices=["hot_to_cold", "cold_to_hot", "unspecified"],
        help="recorded label; vectors are never reversed",
    )  # fmt: skip
    morph.add_argument(
        "--unit-factor", type=_positive, help="declared factor from file units to mm (default 1)"
    )
    morph.add_argument(
        "--preserve-parametrisation", action="store_true",
        help="force B-spline morphing of every face (no analytic faces are kept)",
    )  # fmt: skip
    morph.add_argument("--out", required=True, help="output (job) directory")
    morph.add_argument(
        "--worker", action="store_true",
        help="run in a worker process (cancellable, budgets); progress goes to stderr",
    )  # fmt: skip
    morph.add_argument("--timeout-s", type=_positive, help="wall-time budget (needs --worker)")
    morph.add_argument(
        "--validation-timeout-s", type=_positive,
        help="separate budget of the validation stages; --timeout-s then covers the "
             "reconstruction only (needs --worker)",
    )  # fmt: skip
    morph.add_argument(
        "--memory-budget-mb", type=_positive, help="working-set budget (needs --worker)"
    )
    morph.add_argument(
        "--grace-s", type=_positive, default=5.0, help="grace after cancel before terminating"
    )

    m2 = sub.add_parser("mode2", help="morph a reference CAD onto a deformed mesh (STL)")
    m2.add_argument("--reference", required=True, help="reference STEP file")
    m2.add_argument("--mesh", required=True, help="deformed geometry as STL (ASCII or binary)")
    t2 = m2.add_mutually_exclusive_group()
    t2.add_argument(
        "--tier",
        choices=sorted(TIERS_MM, key=TIERS_MM.get),
        help=f"named target (default {DEFAULT_TIER}, {TIERS_MM[DEFAULT_TIER]:g} mm)",
    )
    t2.add_argument("--target-mm", type=_positive, help="absolute target in mm")
    t2.add_argument("--target-rel", type=_positive, help="target as fraction of the diagonal")
    m2.add_argument("--register", action="store_true", help="rigid registration of the mesh first")
    m2.add_argument(
        "--unit-factor", type=_positive, help="factor from mesh units to mm (default 1)"
    )
    m2.add_argument("--out", required=True, help="output (job) directory")
    m2.add_argument("--worker", action="store_true", help="run in a worker process")
    m2.add_argument("--timeout-s", type=_positive, help="wall-time budget (needs --worker)")
    m2.add_argument(
        "--memory-budget-mb", type=_positive, help="working-set budget (needs --worker)"
    )
    m2.add_argument("--grace-s", type=_positive, default=5.0, help="grace after cancel")

    m1 = sub.add_parser("mode1", help="reconstruct a B-Rep solid from a closed mesh (STL)")
    m1.add_argument("--mesh", required=True, help="closed triangle mesh as STL")
    t1 = m1.add_mutually_exclusive_group()
    t1.add_argument(
        "--tier",
        choices=sorted(TIERS_MM, key=TIERS_MM.get),
        help=f"named target (default {DEFAULT_TIER}, {TIERS_MM[DEFAULT_TIER]:g} mm)",
    )
    t1.add_argument("--target-mm", type=_positive, help="absolute target in mm")
    t1.add_argument("--target-rel", type=_positive, help="target as fraction of the diagonal")
    m1.add_argument("--unit-factor", type=_positive, help="mesh units to mm (default 1)")
    m1.add_argument("--design-intent", action="store_true",
                    help="relations, features and replay check (feature_graph.json)")  # fmt: skip
    m1.add_argument("--out", required=True, help="output (job) directory")
    m1.add_argument("--worker", action="store_true", help="run in a worker process and show the "
                    "progress (with --design-intent it runs in one anyway)")  # fmt: skip
    m1.add_argument("--timeout-s", type=_positive, help="wall-time budget (needs --worker)")
    m1.add_argument("--memory-budget-mb", type=_positive, help="memory budget (needs --worker)")
    m1.add_argument("--grace-s", type=_positive, default=5.0, help="grace after cancel")

    check = sub.add_parser("check-nodes", help="validate a nodal file against a reference CAD")
    check.add_argument("--reference", required=True, help="reference STEP file")
    check.add_argument("--nodes", required=True, help="nodal CSV/TXT file")
    check.add_argument("--unit-factor", type=_positive, help="declared factor to mm (default 1)")
    return parser


@contextmanager
def _console_logging(verbosity: int) -> Iterator[None]:
    logger = logging.getLogger("reshape")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING if verbosity == 0 else logging.INFO)
    if verbosity > 1:
        logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


def _tolerance(args: argparse.Namespace) -> ToleranceSpec:
    if args.target_mm:
        return ToleranceSpec(absolute_mm=args.target_mm, name="target-mm")
    if args.target_rel:
        return ToleranceSpec(relative=args.target_rel, name="target-rel")
    return ToleranceSpec.tier(args.tier or DEFAULT_TIER)


_CRITERIA = ("S1", "S2", "S3", "S4", "S5", "S6")
_NAMES = {
    "S1": "kernel validity (BRepCheck)", "S2": "closed shell", "S3": "one solid",
    "S4": "self-interference", "S5": "topology and ids", "S6": "entity tolerances",
}  # fmt: skip
_ACTIONS = {
    "time budget": "raise --timeout-s or use a coarser tier",
    "memory budget": "raise --memory-budget-mb or use a coarser tier",
    "internal error": "a defect of ReShape: keep report.json and report the case",
    "nodal input": "fix the nodal file (see the NODAL issues; 'check-nodes' repeats the checks)",
    "floor": "the reference's entity tolerances are above the target: use a coarser tier or "
    "a reference with tighter tolerances",
    "S4": "self-interference was not ruled out: inspect the faces named in report.json (S4); "
    "small faces with few nodes are the usual cause",
    "accuracy": "the morphed surfaces miss the nodes by more than the target: use a coarser "
    "tier, or check the nodal field near the worst nodes",
    "step round trip": "the exported STEP differs from the in-memory result: keep report.json "
    "and report the case",
}  # fmt: skip


_GEOMETRY_ACTION = (
    "the morphed geometry failed validation at this tier: try a coarser tier; keep report.json "
    "if it persists"
)


def _deciding(result: RunResult) -> str | None:
    """The criterion that decides a non-successful run (first of: budgets, crash, nodal input,
    the floor where no check failed, S1-S6, STEP round trip, accuracy); ``None`` for a successful
    run."""
    if result.status is Status.SUCCESS:
        return None
    if result.status is Status.SUCCESS_WITH_WARNINGS:
        return f"{warning_reason(result)[0]} (warning)"
    codes = {i.code for i in result.issues}
    v = dict(getattr(getattr(result, "report", None), "verdicts", None) or {})
    if "RESOURCE.TIME_BUDGET" in codes:
        return "time budget"
    if "RESOURCE.MEMORY_BUDGET" in codes:
        return "memory budget"
    if any(c.startswith("INTERNAL.") for c in codes):
        return "internal error"
    nodal = getattr(result, "nodal", None)
    if nodal is not None and not nodal.passed:
        return "nodal input"
    failed = any(v.get(c) == "fail" for c in (*_CRITERIA, "step_roundtrip"))
    if v.get("accuracy_target") == "not_resolvable" and not failed:
        return "floor"
    for c in _CRITERIA:
        if v.get(c) not in (None, "pass"):
            return c
    if v.get("step_roundtrip") not in (None, "pass"):
        return "step round trip"
    if v.get("accuracy_target") not in (None, "pass"):
        return "accuracy"
    return "other"


def _s6_mm(criteria: list[dict]) -> float | None:
    """What S6 judges: the largest increase over the reference's entity tolerances, without a
    reference (Mode 1) the largest entity tolerance."""
    d = next((c.get("details") or {} for c in criteria if c.get("id") == "S6"), {})
    own = [d[k] for k in ("vertex_max_mm", "edge_max_mm", "face_max_mm") if k in d]
    return d.get("excess_max_mm", max(own, default=None))


def _best_tier(result: RunResult) -> str | None:
    """Finest named tier whose accuracy verdict passes while S1-S5 and the STEP round trip pass
    and the tolerance that S6 judges stays within that tier; ``None`` if there is none."""
    v = dict(getattr(getattr(result, "report", None), "verdicts", None) or {})
    if any(v.get(c, "pass") != "pass" for c in _CRITERIA[:5]) or v.get("step_roundtrip") != "pass":
        return None
    sections = getattr(getattr(result, "report", None), "sections", None) or {}
    crit = (sections.get("strict_validation") or {}).get("criteria") or []
    tol = _s6_mm(crit)
    for name, mm in sorted(TIERS_MM.items(), key=lambda kv: kv[1]):
        # report 29: an entity tolerance is judged against the target itself
        s6_ok = tol <= mm if isinstance(tol, int | float) else v.get("S6", "pass") == "pass"
        if v.get(f"accuracy_{name}") == "pass" and s6_ok:
            return name
    return None


def _summary_lines(result: RunResult) -> list[str]:
    deciding = _deciding(result)
    best = _best_tier(result)
    lines = ["summary:", f"  status: {result.status.value}"]
    if deciding is not None:
        name = _NAMES.get(deciding, "")
        lines.append(f"  deciding criterion: {deciding}" + (f" ({name})" if name else ""))
    lines.append(f"  best tier passed: {f'{best} ({TIERS_MM[best]:g} mm)' if best else 'none'}")
    cls = classify(result, best)
    lines.append(f"  valid solid: {cls['valid_solid']}")
    lines.append(f"  geometrically accurate: {cls['geometrically_accurate']}")
    lines.append(f"  parametric model: {cls['parametric_model']}")
    lines += [f"  {x}" for x in accuracy_lines(result)]
    if deciding is not None:
        if deciding == "floor" and accuracy_lines(result):  # Mode 1: no reference
            action = "use a finer mesh, or a target that this mesh resolves"
        elif deciding in ("accuracy", "S6") and best is not None:
            action = f"the result meets {best}: re-run with --tier {best} to accept it there"
        elif result.status is Status.SUCCESS_WITH_WARNINGS:
            action = warning_reason(result)[1]
        elif deciding in _CRITERIA:
            action = _ACTIONS.get(deciding, _GEOMETRY_ACTION)
        else:
            action = _ACTIONS.get(deciding, "see the issues above and report.json")
        if where := consistency_line(result):
            lines.append(f"  {where}")
        lines.append(f"  suggested action: {action}")
    return lines


def _print_result(result: RunResult) -> None:
    print(f"status: {result.status.value}")
    for issue in result.issues:
        print(f"  [{issue.severity.value}] {issue.code}: {issue.message}")
    for label, path in result.outputs.items():
        print(f"{label}: {path}")
    for line in _summary_lines(result):
        print(line)


class _StderrProgress:
    """Prints one line per stage change and per 5 % of progress to stderr."""

    def __init__(self) -> None:
        self._stage, self._last = "", -1.0

    def report(self, stage: str, fraction: float, message: str = "") -> None:
        if stage != self._stage or fraction - self._last >= 0.05:
            self._stage, self._last = stage, fraction
            print(f"[{fraction * 100:5.1f}%] {stage}: {message}", file=sys.stderr, flush=True)


def _run_morph(args: argparse.Namespace) -> int:
    options: dict = {}
    if args.unit_factor:
        options["unit_factor"] = args.unit_factor
    if args.preserve_parametrisation:
        options["preserve_parametrisation"] = True
    options = options or None
    if not args.worker and (args.timeout_s or args.memory_budget_mb
                            or args.validation_timeout_s):
        raise ConfigError("--timeout-s, --validation-timeout-s and --memory-budget-mb need "
                          "--worker")
    extra: dict = {}
    if args.worker:
        extra["execution"] = Execution(
            mode="worker", timeout_s=args.timeout_s, memory_budget_mb=args.memory_budget_mb,
            grace_s=args.grace_s, validation_timeout_s=args.validation_timeout_s,
        )  # fmt: skip
        extra["progress"] = _StderrProgress()
    result = morph_cad(
        args.reference,
        args.nodes,
        tolerance=_tolerance(args),
        semantics=args.semantics,
        direction=args.direction,
        options=options,
        output_dir=args.out,
        **extra,
    )
    _print_result(result)
    return _EXIT[result.status]


def _run_mode2(args: argparse.Namespace) -> int:
    if not args.worker and (args.timeout_s or args.memory_budget_mb):
        raise ConfigError("--timeout-s and --memory-budget-mb need --worker")
    extra: dict = {}
    if args.worker:
        extra["execution"] = Execution(
            mode="worker", timeout_s=args.timeout_s, memory_budget_mb=args.memory_budget_mb,
            grace_s=args.grace_s,
        )  # fmt: skip
        extra["progress"] = _StderrProgress()
    result = morph_to_mesh(
        args.reference,
        args.mesh,
        tolerance=_tolerance(args),
        register=args.register,
        options={"unit_factor": args.unit_factor} if args.unit_factor else None,
        output_dir=args.out,
        **extra,
    )
    _print_result(result)
    return _EXIT[result.status]


def _run_mode1(args: argparse.Namespace) -> int:
    if not args.worker and (args.timeout_s or args.memory_budget_mb):
        raise ConfigError("--timeout-s and --memory-budget-mb need --worker")
    extra: dict = {}
    if args.worker or args.design_intent:  # there the features are recognised in one more process
        extra["execution"] = Execution(
            mode="worker", timeout_s=args.timeout_s, memory_budget_mb=args.memory_budget_mb,
            grace_s=args.grace_s,
        )  # fmt: skip
    if args.worker:
        extra["progress"] = _StderrProgress()
    result = reconstruct_mesh(
        args.mesh,
        tolerance=_tolerance(args),
        design_intent=args.design_intent,
        options={"unit_factor": args.unit_factor} if args.unit_factor else None,
        output_dir=args.out,
        **extra,
    )
    _print_result(result)
    return _EXIT[result.status]


def _run_check(args: argparse.Namespace) -> int:
    report = check_nodal_file(args.reference, args.nodes, unit_factor=args.unit_factor)
    print(report.summary())
    for issue in report.issues:
        print(f"  [{issue.severity.value}] {issue.code}: {issue.message}")
    print("result: " + ("passed" if report.passed else "failed"))
    return EXIT_OK if report.passed else EXIT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the exit code (never calls ``sys.exit``)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits for --version, --help and usage errors
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    if args.command is None:
        parser.print_usage(sys.stderr)
        return EXIT_USAGE
    try:
        with _console_logging(args.verbose):
            run = {"morph": _run_morph, "mode1": _run_mode1, "mode2": _run_mode2}.get(
                args.command, _run_check
            )
            return run(args)
    except ConfigError as exc:
        print(f"reshape: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("reshape: cancelled", file=sys.stderr)
        return EXIT_CANCELLED
