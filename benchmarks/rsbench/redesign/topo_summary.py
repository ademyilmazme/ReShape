"""Per-group means of topology-experiment rows (``exp_topology.py``)."""

from __future__ import annotations

import collections
import json
import statistics as st
import sys

from rsbench.redesign.summary import group_of

KEYS = ("precision", "recall_c0", "recall_g1", "regions_per_face", "leaky_area")


def table(rows: list[dict], methods: tuple[str, ...]) -> str:
    groups = collections.defaultdict(list)
    for r in rows:
        if r.get("status_run") == "ok":
            groups[group_of(r)].append(r)
    out = [f"{'group':15s} {'method':6s} " + " ".join(f"{k[:9]:>9s}" for k in KEYS)]
    for g, rs in sorted(groups.items()):
        for m in methods:
            vals = []
            for k in KEYS:
                xs = [r[m][k] for r in rs if m in r and r[m].get(k) is not None]
                vals.append(f"{st.fmean(xs):9.3f}" if xs else f"{'-':>9s}")
            out.append(f"{g:15s} {m:6s} " + " ".join(vals))
    return "\n".join(out)


if __name__ == "__main__":
    rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    print(table(rows, tuple(sys.argv[2].split(","))))
