"""Phase 7: Mode 1 As-Is (closed STL -> valid B-Rep) on the synthetic families.

    python benchmarks/scripts/run_mode1_p7.py --split devval --tier standard
    python benchmarks/scripts/run_mode1_p7.py --split test --tier standard   # once, at the end
    python benchmarks/scripts/run_mode1_p7.py --split devval --tag v11       # 1.1: freeform faces

Cases: the first dev and the first val part of each of the 12 synthetic families (or the first
test part). The STL is a 0.01 mm / 0.1 rad tessellation of the exact part (float32). Each case
runs in its own process (timeout 600 s, tree kill). Recorded: status, level (analytic or
faceted), the product's shape verdict (two-sided distance to the STL), the true error against
the original CAD (area samples of each to the other, exact B-Rep distance), face counts and
surface types of the original and the result. Rows: ``data/benchmarks/experiments/phase7/``;
summary: ``benchmarks/manifests/p7_mode1_<split>_<tier>.json`` (``--tag T``: rows
``T_mode1_<split>_<tier>.jsonl`` and summary ``T_mode1_<split>_<tier>.json``, so a later run
does not overwrite the Phase 7 record). The parts are generated from their family and index
(``rsbench.synth``): no input data is read.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTINUITY_MAX_FACES = 2000
G1_DEG = 1.0  # an edge whose faces' normals agree within this is tangent (G1 or G2)
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "data" / "benchmarks" / "experiments" / "phase7"
TIMEOUT_S = 600.0


def _cases(split: str) -> list[dict]:
    from rsbench.mode3_vs2 import _first
    from rsbench.mode3_vs5 import first_test_index
    from rsbench.synth.families import FAMILIES
    from rsbench.synth.generate import part_id_of

    out = []
    for fam in FAMILIES:
        idx = {"test": first_test_index(fam)} if split == "test" else _first(fam)
        for sp, i in sorted(idx.items()):
            out.append({"case_id": part_id_of(fam, i), "family": fam, "index": i, "split": sp})
    return out


def run_one(spec: dict, root: str, tier: str) -> dict:
    import numpy as np
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
    from rsbench.deform import UniformExpansion, make_mode2_input
    from rsbench.metrics.continuity import edge_continuity
    from rsbench.synth.generate import generate_part

    from reshape.api import reconstruct_mesh
    from reshape.kernel import BRepDistance, ShapeHandle, read_step
    from reshape.kernel.sampling import area_samples

    work = Path(root) / spec["case_id"]
    work.mkdir(parents=True, exist_ok=True)
    shape = generate_part(spec["family"], spec["index"]).shape
    ref = ShapeHandle.from_shape(shape, "orig")
    make_mode2_input(BRepBuilderAPI_Copy(shape, True, False).Shape(), UniformExpansion(0.0, 10.0),
                     work / "part.stl", deflection_mm=0.01, angular_rad=0.1)  # fmt: skip
    t0 = time.perf_counter()
    intent = os.environ.get("RESHAPE_BENCH_INTENT") == "1"
    r = reconstruct_mesh(work / "part.stl", tolerance=tier, output_dir=work / "job",
                         design_intent=intent)  # fmt: skip
    wall = time.perf_counter() - t0
    rec = r.report.sections.get("reconstruction") or {}
    row = {**spec, "tier": tier, "status": r.status.value, "wall_s": wall,
           "issue_codes": sorted({i.code for i in r.issues}), "verdicts": dict(r.report.verdicts),
           "level": rec.get("level"), "region_types": rec.get("region_types"),
           "fallback_reason": rec.get("fallback_reason"),
           "deviation": (r.report.sections.get("deviation") or {}).get("combined_max_error"),
           "original_faces": len(ref.index.faces),
           "design_intent": {k: v for k, v in (r.report.sections.get("design_intent") or {}).items()
                             if k != "graph"} or None,
           "features": [f["kind"] for f in ((r.report.sections.get("design_intent") or {})
                                            .get("graph") or {}).get("features", [])],
           "original_types": ref.index.surface_type_counts()}  # fmt: skip
    res = r.outputs.get("step") or r.outputs.get("partial_step")
    if res is not None:
        out = read_step(res).handle
        row["result_faces"] = len(out.index.faces)
        row["result_edges"] = len(out.index.edges)
        row["result_vertices"] = len(out.index.vertices)
        row["result_types"] = out.index.surface_type_counts()
        if len(out.index.faces) <= CONTINUITY_MAX_FACES:  # not over a faceted solid's facets
            row["continuity"] = edge_continuity(out.shape, g1_tol_deg=G1_DEG).summary()
        rng = np.random.default_rng(0)

        def sub(P):
            return P[rng.choice(len(P), 20000, replace=False)] if len(P) > 20000 else P

        d1 = BRepDistance(out).distance(sub(area_samples(ref, 0.5)[0])).distance
        d2 = BRepDistance(ref).distance(sub(area_samples(out, 0.5)[0])).distance
        row["true_error_max_mm"] = float(max(d1.max(), d2.max()))
        row["true_error_rms_mm"] = float(np.sqrt(np.mean(np.concatenate([d1, d2]) ** 2)))
    row["original_edges"] = len(ref.index.edges)
    row["original_vertices"] = len(ref.index.vertices)
    row["original_continuity"] = edge_continuity(shape, g1_tol_deg=G1_DEG).summary()
    row["peak_working_set_mb"] = _peak_mb()
    return row


def _peak_mb() -> float | None:
    """Peak working set of this process (one case per process), MiB."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_segmentation_bench import _peak_mb as peak

    return peak()


def _worker(spec: dict, root: Path, tier: str) -> dict:
    from rsbench.mode3_simjeb import run_tree

    cmd = [sys.executable, __file__, "--one", json.dumps(spec), str(root), tier]
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
    t0 = time.perf_counter()
    try:
        p = run_tree(cmd, TIMEOUT_S, env)
    except subprocess.TimeoutExpired:
        return {**spec, "tier": tier, "status": "timeout", "wall_s": time.perf_counter() - t0}
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line:
        return json.loads(line[4:])
    return {**spec, "tier": tier, "status": "error", "error": (p.stderr or p.stdout)[-600:]}


def summarise(rows: list[dict], split: str, tier: str, tag: str = "") -> dict:
    from run_mode3_vs5 import git_head, sha_tree

    target = {"standard": 0.05, "coarse": 0.1, "engineering": 0.01}.get(tier, 1e9)
    walls = sorted(r["wall_s"] for r in rows if r.get("wall_s"))
    by: dict[str, int] = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    ok = [r for r in rows if r["status"] == "success"]
    return {"increment": "P7 Mode 1 As-Is" + (f" ({tag})" if tag else ""), "split": split,
            "tier": tier,
            "code": {"git_head": git_head(), "src_tree_sha256": sha_tree(ROOT / "src" / "reshape")},
            "n_cases": len(rows), "status_counts": by, "success": len(ok),
            "valid_solid_rate": sum(r.get("verdicts", {}).get("S1") == "pass" and
                                    r.get("verdicts", {}).get("S3") == "pass" for r in rows)
                                / len(rows) if rows else None,
            "analytic_level": sum(r.get("level") == "analytic" for r in rows),
            "analytic_freeform_level": sum(r.get("level") == "analytic_freeform" for r in rows),
            "faceted_level": sum(r.get("level") == "faceted" for r in rows),
            "r3_verified": sum((r.get("design_intent") or {}).get("level") == "R3" for r in rows),
            "success_with_true_error_within_target": sum(
                (r.get("true_error_max_mm") or 1e9) <= target for r in ok),
            "wall_s_median": walls[len(walls) // 2] if walls else None,
            "wall_s_max": walls[-1] if walls else None,
            "faces_total": [sum(r.get("original_faces") or 0 for r in rows),
                            sum(r.get("result_faces") or 0 for r in rows)],
            "cases": [{k: r.get(k) for k in ("case_id", "split", "status", "level",
                                             "fallback_reason", "original_faces",
                                             "result_faces", "original_edges", "result_edges",
                                             "original_vertices", "result_vertices",
                                             "result_types", "true_error_max_mm",
                                             "true_error_rms_mm", "wall_s",
                                             "peak_working_set_mb")}
                      for r in rows]}  # fmt: skip


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print("ROW:" + json.dumps(run_one(json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]),
                                  default=str))  # fmt: skip
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["devval", "test"], required=True)
    ap.add_argument("--tier", default="standard")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--design-intent", action="store_true", help="Phase 8: Mode 1 + intent")
    ap.add_argument("--tag", default="", help="prefix of the rows file and the summary manifest")
    a = ap.parse_args()
    if a.design_intent:
        os.environ["RESHAPE_BENCH_INTENT"] = "1"
    tag = "_intent" if a.design_intent else ""
    from rsbench.manifest import write_manifest
    from run_mode3_bench import _jsonl

    pre = f"{a.tag}_" if a.tag else ""
    path = OUT / f"{pre}mode1{tag}_{a.split}_{a.tier}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in _jsonl(path)} if path.exists() else set()
    todo = [c for c in _cases(a.split) if c["case_id"] not in done]
    root = OUT / f"{pre}mode1{tag}_{a.split}_{a.tier}"
    t_end = time.perf_counter() + 60 * a.budget_min

    def job(c):
        if time.perf_counter() > t_end:
            return
        row = _worker(c, root, a.tier)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(c["case_id"], row.get("status"), row.get("level"),
              f"{row.get('wall_s') or 0:.0f}s", row.get("true_error_max_mm"),
              flush=True)  # fmt: skip

    with ThreadPoolExecutor(max(1, min(a.workers, 2))) as ex:
        list(ex.map(job, todo))
    rows = _jsonl(path)
    name = f"p8_intent_{a.split}_{a.tier}.json" if tag else f"p7_mode1_{a.split}_{a.tier}.json"
    if a.tag:
        name = f"{a.tag}_{'intent' if tag else 'mode1'}_{a.split}_{a.tier}.json"
    out = write_manifest(ROOT / "benchmarks" / "manifests" / name,
                         summarise(rows, a.split, a.tier, a.tag))  # fmt: skip
    print("manifest:", out, f"{len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
