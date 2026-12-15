"""Build the benchmark subsets: select, extract only the selected members, write manifests.

Usage (repo root, project environment):
    python benchmarks/scripts/build_subsets.py [--select-only] <dataset|all> ...

Datasets: abc, fusion_recon, fusion_seg, simjeb, thingi, fit4cad.
Deterministic and idempotent: files already present with the recorded size are not extracted
again, and every extracted file is hashed (sha256) into benchmarks/manifests/subset_<name>.json.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsbench.datasets import subsets  # noqa: E402


def main(argv: list[str]) -> int:
    select_only = "--select-only" in argv
    names = [a for a in argv if not a.startswith("--")]
    if not names:
        print(__doc__)
        return 2
    if names == ["all"]:
        names = list(subsets.SELECTORS)
    for name in names:
        if select_only:
            sel = subsets.SELECTORS[name]()
            print(
                name,
                sel["n_candidates"],
                "candidates ->",
                len(sel["items"]),
                dict(Counter(i["stratum"] for i in sel["items"])),
                dict(Counter(i["split"] for i in sel["items"])),
            )
        else:
            print("built", subsets.build(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
