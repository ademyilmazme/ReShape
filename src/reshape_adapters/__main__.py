"""``python -m reshape_adapters nx|catia --step result.step --out part.prt|part.CATPart``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import export_to_catia, export_to_nx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reshape_adapters", description=__doc__)
    ap.add_argument("system", choices=["nx", "catia"])
    ap.add_argument("--step", required=True, help="ReShape result STEP")
    ap.add_argument("--out", required=True, help="native part to write")
    a = ap.parse_args(argv)
    res = export_to_nx(a.step, a.out) if a.system == "nx" else export_to_catia(a.step, a.out)
    sys.stdout.write(json.dumps(asdict(res), indent=1, default=str) + "\n")
    if not res.available:
        return 3
    if a.system == "catia":
        # CATIA's part is not checked against the STEP: inconclusive at best, never success.
        return 3 if res.catpart is not None else 1
    return 0 if res.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
