"""Rebuild an E8 synthetic morph case from a stored result row (dev or val parts only)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "data" / "benchmarks" / "experiments" / "morphing" / "results"
DENSITY = {"sparse": (300, 2.0), "medium": (1500, 1.0), "dense": (5000, 0.5)}


def stored_rows(split_ok=("dev", "val"), group="main", fields=None, amplitude=0.5):
    """Rows of the E8 result files restricted to ``split_ok`` (test rows are never returned)."""
    rows = []
    for name in ("e8_synth_dev.jsonl", "e8_synth_test.jsonl"):
        f = RESULTS / name
        if not f.exists():
            continue
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            if r.get("split") not in split_ok or "error" in r:
                continue
            if group and r.get("group") != group:
                continue
            if fields and r["field"] not in fields:
                continue
            if amplitude is not None and r["amplitude"] != amplitude:
                continue
            rows.append(r)
    return rows


def run_morph(row: dict):
    """Re-run the morph of a stored row. Returns (shape, field, res, X_holdout)."""
    from morphing.cases import make_field, make_nodes, split_nodes
    from morphing.morph import Options, morph
    from rsbench.manifest import split_of
    from rsbench.occ_utils import read_step

    assert split_of(row["part"]) in ("dev", "val"), "test parts are never used in this probe"
    shape = read_step(row["path"])
    fld = make_field(row["field"], shape, row["amplitude"])
    n_s, defl = DENSITY[row["density"]]
    tmp = ROOT / "data" / "benchmarks" / "experiments" / "exact_eval" / f"nodes_{os.getpid()}.csv"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    X, U = make_nodes(shape, fld, n_s, defl, row.get("seed", 1), tmp)
    tr, ho = split_nodes(len(X), 0.2, row.get("seed", 1))
    res = morph(shape, X[tr], U[tr], replace(Options(), **row["options"]))
    return shape, fld, res, X[ho]


_ = sys


def part_path(prefix: str) -> str:
    """STEP path of the first dev/val part whose id starts with ``prefix`` (from stored rows)."""
    for r in stored_rows(split_ok=("dev", "val"), group=None, amplitude=None):
        if r["part"].startswith(prefix):
            return r["path"]
    raise KeyError(prefix)
