"""Native NX feature verification of Mode 1 design-intent results (R6, report 29).

    python benchmarks/scripts/run_nx_features.py --rows <phase7 rows .jsonl> --jobs <job root>
        [--tier coarse] [--tag T] [--timeout-s 300]

For every case of a ``run_mode1_p7.py --design-intent`` run whose constrained model was
replay-verified (design intent level R3), the result STEP is rebuilt as a native NX feature
tree (``reshape_adapters.build_nx_features``: sketches, extrusions, revolves, holes, blends,
patterns, built by NX in batch) and verified: measured inside NX, and points of the NX body against
the STEP. ``native``: the part has the features; else it holds the verified solid without them. One
case at a time (one NX licence), hard timeout per case (the NX process tree is ended). Rows:
``data/benchmarks/experiments/nx/<tag>_nx_features.jsonl``; summary printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
OUT = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "benchmarks"
OUT = OUT / "experiments" / "nx"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--tier", default="coarse")
    ap.add_argument("--tag", default="v14")
    ap.add_argument("--timeout-s", type=float, default=300.0)
    a = ap.parse_args()
    from reshape_adapters import build_nx_features, find_run_journal

    if find_run_journal() is None:
        print("NX run_journal.exe not found")
        return 2
    rows = [json.loads(x) for x in a.rows.read_text(encoding="utf-8").splitlines() if x.strip()]
    todo = [r for r in rows if (r.get("design_intent") or {}).get("level") == "R3"]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{a.tag}_nx_features.jsonl"
    done = {json.loads(x)["case_id"] for x in dst.read_text(encoding="utf-8").splitlines()
            if x.strip()} if dst.exists() else set()  # fmt: skip
    for r in todo:
        cid = r.get("case_id") or r.get("part_id")
        if cid in done:
            continue
        folder = a.jobs / (r.get("part_id") or cid)
        step = folder / "job" / "outputs" / "result.step"
        row: dict = {"case_id": cid, "tier": a.tier, "step": str(step.relative_to(a.jobs))}
        t0 = time.perf_counter()
        try:
            res = build_nx_features(step, folder / "nx" / "features.prt",
                                    tolerance=a.tier, timeout_s=a.timeout_s)  # fmt: skip
            row.update(nx_available=res.available, built=res.prt is not None,
                       verified=bool(res.verified), native=res.native, message=res.message,
                       features=[f.get("nx_type") for f in (res.record.get("features") or [])],
                       edits=res.record.get("edits"), checks=res.checks,
                       error=res.record.get("error"))  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - a case failure is a row
            row.update(error=f"{type(exc).__name__}: {exc}")
        row["seconds"] = time.perf_counter() - t0
        with dst.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(cid, "built" if row.get("built") else "NOT BUILT",
              "verified" if row.get("verified") else "not verified", f"{row['seconds']:.0f}s",
              row.get("error") or "", flush=True)  # fmt: skip
    rows = [json.loads(x) for x in dst.read_text(encoding="utf-8").splitlines() if x.strip()]
    trees = sum(r.get("verified", False) and r.get("native", True) for r in rows)
    print(f"{trees} of {len(rows)} NX feature trees verified ({len(todo)} replay-verified cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
