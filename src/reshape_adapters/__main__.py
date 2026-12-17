"""``python -m reshape_adapters nx|catia --step result.step --out part.prt|part.CATPart``.

``nx --features [--feature-graph feature_graph.json] [--tier coarse]`` builds the ReShape
feature history as native NX features (sketch + extrude/revolve, edge blends, holes, circular
patterns) instead of importing the body. Exit codes: 0 verified, 1 failed, 3 not available or
inconclusive.
"""

from __future__ import annotations

import argparse
import json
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
    a = ap.parse_args(argv)
    if a.features and a.system != "nx":
        ap.error("--features is available for nx only")
    if a.system == "nx" and a.features:
        res = build_nx_features(a.step, a.out, feature_graph=a.feature_graph, tolerance=a.tier)
    elif a.system == "nx":
        res = export_to_nx(a.step, a.out)
    else:
        res = export_to_catia(a.step, a.out)
    sys.stdout.write(json.dumps(asdict(res), indent=1, default=str) + "\n")
    if not res.available:
        return 3
    if a.system == "catia":
        # CATIA's part is not checked against the STEP: inconclusive at best, never success.
        return 3 if res.catpart is not None else 1
    return 0 if res.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
