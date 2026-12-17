"""Compare two redesign benchmark tags per case group (segmentation or Mode 1).

python benchmarks/scripts/compare_redesign.py --job seg --base v130 --new p1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

SEG_KEYS = ("accuracy_mean", "extra_segments", "merged_faces", "boundary_precision_1ring_mean",
            "boundary_recall_1ring_mean", "type_accuracy_area_mean", "seconds_median",
            "seconds_max", "seconds_total", "timeouts", "errors")  # fmt: skip
MODE1_KEYS = (
    "complete_cad",
    "valid_results",
    "true_error_max_median_complete",
    "face_ratio_median_complete",
    "wall_median",
    "wall_max",
    "timeouts",
    "errors",
)


def _rows(tag: str, job: str) -> list[dict]:
    p = ROOT / "benchmarks" / "manifests" / "redesign" / f"{tag}_{job}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> int:
    from rsbench.redesign.summary import summarise

    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("seg", "mode1"), required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    a = ap.parse_args()
    base, new = _rows(a.base, a.job), _rows(a.new, a.job)
    common = {r["case"] for r in base} & {r["case"] for r in new}
    base = [r for r in base if r["case"] in common]
    new = [r for r in new if r["case"] in common]
    sb, sn = summarise(base, a.job), summarise(new, a.job)
    keys = SEG_KEYS if a.job == "seg" else MODE1_KEYS
    print(f"{len(common)} common cases")
    for g in sorted(sb["groups"]):
        print(f"== {g}")
        for k in keys:
            x, y = sb["groups"][g].get(k), sn["groups"][g].get(k)
            fx = f"{x:.4g}" if isinstance(x, float) else str(x)
            fy = f"{y:.4g}" if isinstance(y, float) else str(y)
            print(f"   {k:34s} {fx:>12s} -> {fy:>12s}")
    if a.job == "seg":
        nb = {r["case"]: r for r in new}
        win = lose = 0
        for r in base:
            q = nb[r["case"]]
            if "accuracy" in r and "accuracy" in q:
                win += q["accuracy"] > r["accuracy"] + 0.01
                lose += q["accuracy"] < r["accuracy"] - 0.01
        print(f"accuracy: better on {win}, worse on {lose} (by more than 0.01)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
