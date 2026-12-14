"""Generate the synthetic CAD benchmark catalogue.

Example:
    python benchmarks/scripts/generate_synthetic.py --per-family 3
    python benchmarks/scripts/generate_synthetic.py --families shaft flange --variants coarse fine
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsbench.manifest import MANIFEST_ROOT  # noqa: E402
from rsbench.synth import DEFAULT_VARIANTS, FAMILIES, generate_catalogue  # noqa: E402
from rsbench.synth.generate import SYNTH_ROOT  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--per-family", type=int, default=3, help="parts per family (default 3)")
    ap.add_argument("--families", nargs="+", choices=sorted(FAMILIES), default=None)
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(DEFAULT_VARIANTS),
        default=None,
        help="tessellation variants (default: all); the far-from-origin variant is always added",
    )
    ap.add_argument("--out", type=Path, default=SYNTH_ROOT, help="output directory")
    ap.add_argument("--seed", type=int, default=0, help="base seed")
    ap.add_argument("--manifest", type=Path, default=MANIFEST_ROOT / "synthetic_catalogue.json")
    args = ap.parse_args()
    variants = (
        {k: DEFAULT_VARIANTS[k] for k in args.variants} if args.variants else dict(DEFAULT_VARIANTS)
    )
    t0 = time.perf_counter()
    cat = generate_catalogue(
        args.per_family,
        args.families,
        variants,
        args.out,
        args.seed,
        args.manifest,
    )
    print(
        f"parts: {cat['n_parts']}  failures: {len(cat['failures'])}  "
        f"total time: {time.perf_counter() - t0:.1f} s"
    )
    for f in cat["failures"]:
        print("  FAILED", f)
    return 1 if cat["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
