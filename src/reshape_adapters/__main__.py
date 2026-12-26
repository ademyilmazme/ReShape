"""``python -m reshape_adapters nx|catia --step result.step --out part.prt|part.CATPart``, or
``python -m reshape_adapters nx-history --part hot.prt --result <Mode 3 job> --reference hot.step
--nodes field.csv --out cold.prt``.

``nx --features [--feature-graph feature_graph.json] [--tier coarse]`` builds the ReShape
feature history as native NX features (sketch + extrude/revolve, edge blends, holes, circular
patterns) instead of importing the body. ``nx-history`` edits the history of the original hot part
until the part is the cold shape of the Mode 3 job (``--levels``, ``--protect``, ``--range``); the
original is never written, and without a verified part there is only the report. The result is one
JSON object on stdout; what is being done is told on stderr ("stage: ..."). Exit codes: 0 verified,
1 failed: there is no part, 3 not available or inconclusive, or the part had to be made without the
features that were asked for, or it is beside the earlier part because another program holds that
one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from reshape.api import DEFAULT_TIER

from . import build_nx_features, edit_nx_history, export_to_catia, export_to_nx


def told(stage: str) -> None:
    sys.stderr.write(f"stage: {stage}\n")
    sys.stderr.flush()


def answered(res: object) -> None:
    sys.stdout.write(json.dumps(asdict(res), indent=1, default=str) + "\n")


def a_range(text: str) -> tuple[str, tuple[float, float]]:
    """``name=least:greatest``."""
    name, _, both = text.rpartition("=")
    low, _, high = both.partition(":")
    try:
        values = float(low), float(high)
    except ValueError:
        values = (1.0, 0.0)
    if not name or values[0] > values[1]:
        raise argparse.ArgumentTypeError(f"{text!r} is not name=least:greatest")
    return name, values


def history(argv: list[str]) -> int:
    """The command ``nx-history``: 0 a verified part, 1 none, 3 NX is not there or the part lies
    beside the earlier one, which another program holds."""
    ap = argparse.ArgumentParser(prog="reshape_adapters nx-history", description=__doc__)
    ap.add_argument("--part", required=True, help="the original NX part of the hot shape")
    ap.add_argument("--result", required=True, help="the folder of the finished Mode 3 job")
    ap.add_argument("--reference", required=True, help="the hot STEP that Mode 3 was given")
    ap.add_argument("--nodes", required=True, help="the displacement file that Mode 3 was given")
    ap.add_argument("--out", required=True, help="the edited part to write")
    ap.add_argument("--report", default=None, help="folder of the report (default: <out>_history)")
    ap.add_argument("--levels", default="123", choices=["1", "2", "3", "12", "13", "23", "123"],
                    help="1 values of numbers, 2 definitions of features, 3 single faces")
    ap.add_argument("--protect", action="append", default=[], metavar="NAME",
                    help="a number or feature that must stay and do what it did (repeatable)")
    ap.add_argument("--range", action="append", default=[], type=a_range, metavar="NAME=LOW:HIGH",
                    help="the least and the greatest value of a number (repeatable)")
    ap.add_argument("--edits", default="accurate", choices=["accurate", "fewest"])
    ap.add_argument("--target", type=float, default=0.10, help="allowed distance, mm")
    ap.add_argument("--limit", type=float, default=3600.0, help="most seconds for the search")
    ap.add_argument("--cancel-file", default=None, help="end as soon as this file exists")
    a = ap.parse_args(argv)
    res = edit_nx_history(
        a.part, a.result, a.reference, a.nodes, a.out, levels=[int(c) for c in a.levels],
        protected=a.protect, ranges=dict(a.range), edits=a.edits, target_mm=a.target,
        limit_s=a.limit, report=a.report, on_stage=told,
        cancelled=lambda: a.cancel_file is not None and os.path.exists(a.cancel_file),
    )  # fmt: skip
    answered(res)
    if not res.available:
        return 3
    return 1 if res.prt is None else 3 if res.code else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "nx-history":
        return history(argv[1:])
    ap = argparse.ArgumentParser(prog="reshape_adapters", description=__doc__)
    ap.add_argument("system", choices=["nx", "catia"])
    ap.add_argument("--step", required=True, help="ReShape result STEP")
    ap.add_argument("--out", required=True, help="native part to write")
    ap.add_argument(
        "--features",
        action="store_true",
        help="NX: build the parametric feature history as native features",
    )
    ap.add_argument("--feature-graph", default=None, help="Mode 1 feature_graph.json")
    ap.add_argument(
        "--tier",
        default=DEFAULT_TIER,
        help=f"tolerance tier of the verification (default {DEFAULT_TIER})",
    )
    ap.add_argument(
        "--cancel-file",
        default=None,
        help="NX: end the export, NX and its files as soon as this file exists",
    )
    a = ap.parse_args(argv)

    def cancelled() -> bool:
        return a.cancel_file is not None and os.path.exists(a.cancel_file)

    if a.features and a.system != "nx":
        ap.error("--features is available for nx only")
    if a.system == "nx" and a.features:
        res = build_nx_features(a.step, a.out, feature_graph=a.feature_graph, tolerance=a.tier,
                                on_stage=told, cancelled=cancelled, isolated=True)  # fmt: skip
    elif a.system == "nx":
        res = export_to_nx(a.step, a.out, on_stage=told, cancelled=cancelled)
    else:
        res = export_to_catia(a.step, a.out)
    answered(res)
    if not res.available:
        return 3
    if a.system == "catia":
        # CATIA's part is not checked against the STEP: inconclusive at best, never success.
        return 3 if res.catpart is not None else 1
    if res.prt is None:
        return 1
    return 0 if res.verified and not res.code and (res.native or not a.features) else 3


if __name__ == "__main__":
    raise SystemExit(main())
