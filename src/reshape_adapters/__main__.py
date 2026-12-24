"""``python -m reshape_adapters nx|catia --step result.step --out part.prt|part.CATPart``.

``nx --features [--feature-graph feature_graph.json] [--tier coarse]`` builds the ReShape
feature history as native NX features (sketch + extrude/revolve, edge blends, holes, circular
patterns) instead of importing the body. The result is one JSON object on stdout; what is being
done is told on stderr ("stage: ..."). Exit codes: 0 verified, 1 failed: there is no part, 3 not
available or inconclusive, or the part had to be made without the features that were asked for, or
it is beside the earlier part because another program holds that one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from reshape.api import DEFAULT_TIER

from . import build_nx_features, export_to_catia, export_to_nx


def main(argv: list[str] | None = None) -> int:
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

    def told(stage: str) -> None:
        sys.stderr.write(f"stage: {stage}\n")
        sys.stderr.flush()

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
    sys.stdout.write(json.dumps(asdict(res), indent=1, default=str) + "\n")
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
