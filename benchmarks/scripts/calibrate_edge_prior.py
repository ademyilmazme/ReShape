"""Calibrate P(face boundary | edge evidence class) on ground-truth cases.

Classes: the 1.3 edge label after crease confirmation (sharp, tangent) and, for the other
edges, the dihedral angle in bins. Counts over the synthetic, ABC and Fusion 360 cases of
redesign_cases.json (NASA and SimJEB stay held out); Laplace-smoothed probabilities go to
benchmarks/manifests/redesign/edge_prior.json.

    python benchmarks/scripts/calibrate_edge_prior.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]
WORK = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "benchmarks" / "redesign"
BINS_DEG = (0.0, 1.0, 3.0, 10.0, 30.0, 180.0)


def classes(table, labels) -> np.ndarray:
    """Evidence class per edge: 0 sharp, 1 tangent, 2.. dihedral bins of the other edges."""
    from reshape.recon.edges import SHARP, TANGENT

    a = np.degrees(table.alpha)
    b = np.clip(np.searchsorted(BINS_DEG, a, side="right") - 1, 0, len(BINS_DEG) - 2)
    return np.where(labels == SHARP, 0, np.where(labels == TANGENT, 1, 2 + b))


def main() -> int:
    from rsbench.redesign.cases import build, tolerance_context
    from rsbench.redesign.topo_eval import gt_edge_kinds

    from reshape.recon.creases import confirm_creases
    from reshape.recon.edges import classify_ta
    from reshape.recon.meshgraph import build_edge_table

    cases = json.loads((ROOT / "benchmarks" / "manifests" / "redesign_cases.json").read_text())
    n_cls = 2 + len(BINS_DEG) - 1
    tot, bnd = np.zeros(n_cls), np.zeros(n_cls)
    used = 0
    for cid in cases["cases"]:
        if not cid.startswith(("synth:", "step:")):
            continue
        try:
            c = build(cid, WORK / "meshes")
        except Exception as exc:  # noqa: BLE001 - an unreadable case is skipped
            print("skip", cid, exc)
            continue
        table = build_edge_table(c.V, c.T)
        lab = confirm_creases(table, np.asarray(classify_ta(table)),
                              tolerance_context(c).surface_budget_mm)  # fmt: skip
        k = classes(table, lab)
        b = gt_edge_kinds(c.shape, table, c.gt) > 0
        tot += np.bincount(k, minlength=n_cls)
        bnd += np.bincount(k[b], minlength=n_cls)
        used += 1
    p = (bnd + 1.0) / (tot + 2.0)  # Laplace
    names = ["sharp", "tangent"] + [f"dihedral_{BINS_DEG[i]:g}_{BINS_DEG[i + 1]:g}_deg"
                                    for i in range(len(BINS_DEG) - 1)]  # fmt: skip
    out = {"rule": __doc__.split("\n\n")[1], "cases": used, "bins_deg": list(BINS_DEG),
           "classes": {n: {"edges": int(t), "boundary": int(x), "p": float(q)}
                       for n, t, x, q in zip(names, tot, bnd, p, strict=True)}}  # fmt: skip
    path = ROOT / "benchmarks" / "manifests" / "redesign" / "edge_prior.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["classes"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
