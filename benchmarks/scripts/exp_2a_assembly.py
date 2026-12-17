"""Phase 2a / R4 experiment: arrangement assembly vs the 1.3 label-based assembly.

All assemble the same input: ground-truth regions of the mesh, each with the analytic surface
ReShape fits to it (cases with a region no analytic type fits are reported, not assembled).
Per case: ``v13`` the label assembly (``kernel.build.analytic_solid``), ``hybrid`` the
production ``kernel.arrangement.arrangement_solid`` (the arrangement, the label assembly where
the arrangement is rejected) and ``arr`` the arrangement alone (its own solid's metrics also
when the hybrid rejected it, for diagnosis). Rows: benchmarks/manifests/redesign/exp2a_<tag>.jsonl.

    python benchmarks/scripts/exp_2a_assembly.py --tag a1 [--filter synth] [--workers 4]
    python benchmarks/scripts/exp_2a_assembly.py --summary a1 [--base a2]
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
OUT = ROOT / "benchmarks" / "manifests" / "redesign"
WORK = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "benchmarks" / "redesign"
TIMEOUT_S = 600


def _metrics(shape, ref, V, T) -> dict:
    import numpy as np
    from rsbench.metrics.continuity import edge_continuity

    from reshape.kernel import BRepDistance, ShapeHandle, analyzer_report, solid_report
    from reshape.kernel.sampling import area_samples

    h = ShapeHandle.from_shape(shape, "x")
    so = solid_report(h)
    row = {"valid": analyzer_report(h).valid,
           "one_closed_solid": bool(so.n_solids == 1 and all(so.shells_closed)
                                    and so.far_point_outside),
           "faces": len(h.index.faces), "edges": len(h.index.edges),
           "vertices": len(h.index.vertices), "types": h.index.surface_type_counts()}  # fmt: skip
    rng = np.random.default_rng(0)

    def sub(P):
        return P[rng.choice(len(P), 20000, replace=False)] if len(P) > 20000 else P

    try:
        d1 = BRepDistance(h).distance(sub(area_samples(ref, 0.5)[0])).distance
        d2 = BRepDistance(ref).distance(sub(area_samples(h, 0.5)[0])).distance
    except Exception as exc:  # noqa: BLE001 - a face that cannot be tessellated
        row["metric_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["valid"] = False
        return row
    d = np.concatenate([d1, d2])
    row.update(true_error_max_mm=float(d.max()), true_error_rms_mm=float(np.sqrt(np.mean(d * d))),
               missing_max_mm=float(d1.max()))  # fmt: skip
    if row["faces"] <= 2000:
        row["continuity"] = edge_continuity(shape, g1_tol_deg=1.0).summary()
    return row


def _scalars(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None}


def run(case_id: str) -> dict:
    from rsbench.metrics.continuity import edge_continuity
    from rsbench.redesign import arrangement as A
    from rsbench.redesign.cases import build, tolerance_context

    from reshape.kernel import ShapeHandle
    from reshape.kernel.arrangement import arrangement_solid, assemble
    from reshape.kernel.build import analytic_solid

    c = build(case_id, WORK / "meshes")
    tc = tolerance_context(c)
    tol, cap = tc.surface_budget_mm, 2.0 * c.sagitta_mm + 1e-4
    sew = max(1e-4, 0.1 * tol)
    ref = ShapeHandle.from_shape(c.shape, "gt")
    row = {"case": case_id, "triangles": int(len(c.T)), "gt_faces": len(ref.index.faces),
           "gt_edges": len(ref.index.edges), "gt_vertices": len(ref.index.vertices),
           "gt_types": ref.index.surface_type_counts(),
           "gt_continuity": edge_continuity(c.shape, g1_tol_deg=1.0).summary()}  # fmt: skip
    t0 = time.perf_counter()
    fits, unfit, _table = A.fit_regions(c.V, c.T, c.gt, tol, cap)
    row.update(fit_s=time.perf_counter() - t0, unfit_regions=len(unfit), tol_mm=tol)
    if unfit:
        row["skipped"] = "regions without an analytic fit"
        return row
    t0 = time.perf_counter()
    try:
        h, binfo = analytic_solid(c.V, c.T, c.gt, fits, sew_tolerance_mm=sew, origin="mode1")
        row["v13"] = {"seconds": time.perf_counter() - t0, "build": _scalars(binfo)}
        if h is not None:
            row["v13"].update(_metrics(h.shape, ref, c.V, c.T))
    except Exception as exc:  # noqa: BLE001 - recorded
        row["v13"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    t0 = time.perf_counter()
    try:
        h, info = arrangement_solid(c.V, c.T, c.gt, fits, tol_mm=tol, sew_tolerance_mm=sew,
                                    origin="mode1")  # fmt: skip
        row["hybrid"] = {"seconds": time.perf_counter() - t0, "method": info.get("method"),
                         "rejected": info.get("arrangement_rejected")}  # fmt: skip
        if h is not None:
            row["hybrid"].update(_metrics(h.shape, ref, c.V, c.T))
        ainfo = info.get("arrangement", {})
        attempts = ainfo.get("attempts", [])
        row["arr"] = {**_scalars(ainfo), "accepted": info.get("method") == "arrangement",
                      "rejected": info.get("arrangement_rejected"),
                      "seconds": sum(a.get("build_s", 0.0) for a in attempts),
                      "attempts": [{**_scalars(a), "fillet_failed": a.get("fillet_failed"),
                                    "check": a.get("check")} for a in attempts]}  # fmt: skip
        if info.get("method") == "arrangement":
            row["arr"].update(_metrics(h.shape, ref, c.V, c.T))
        else:  # the rejected arrangement solid, for diagnosis
            shape, _ = assemble(c.V, c.T, c.gt, fits, tol)
            if shape is not None:
                row["arr"]["rejected_metrics"] = _metrics(shape, ref, c.V, c.T)
    except Exception as exc:  # noqa: BLE001 - recorded
        row["hybrid"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return row


def correct(m: dict | None) -> bool:
    """Valid, one closed solid, true two-sided error <= 0.05 mm."""
    err = (m or {}).get("true_error_max_mm")
    return bool(m and m.get("valid") and m.get("one_closed_solid") and err is not None
                and err <= 0.05)  # fmt: skip


def summary(tag: str, base: str | None) -> None:
    import statistics

    rows = [json.loads(x) for x in (OUT / f"exp2a_{tag}.jsonl").read_text().splitlines() if x]
    rows = [r for r in rows if r.get("status_run") == "ok" and not r.get("skipped")]
    print(f"{len(rows)} assembled cases ({tag})")
    print("| method | valid closed | correct | exact F/V | median s | max s |")
    print("|---|---|---|---|---|---|")
    for k in ("v13", "arr", "hybrid"):
        ms = [r.get(k) or {} for r in rows]
        valid = sum(bool(m.get("valid") and m.get("one_closed_solid")) for m in ms)
        ok = sum(correct(m) for m in ms)
        fv = sum(bool(m.get("valid") and m.get("faces") == r["gt_faces"]
                      and m.get("vertices") == r["gt_vertices"])
                 for m, r in zip(ms, rows, strict=True))  # fmt: skip
        t = [m["seconds"] for m in ms if "seconds" in m]
        print(f"| {k} | {valid} | {ok} | {fv} | {statistics.median(t):.2f} | {max(t):.1f} |")
    lost = [r["case"] for r in rows if correct(r.get("v13")) and not correct(r.get("hybrid"))]
    print("1.3 correct, hybrid not:", lost or "none")
    g1 = [
        r["case"]
        for r in rows
        if (r.get("hybrid") or {}).get("continuity")
        and r["hybrid"]["continuity"]["counts"]["G1"] < r["gt_continuity"]["counts"]["G1"]
    ]
    print("hybrid with fewer G1 edges than the truth:", g1 or "none")
    if base:
        old = {json.loads(x)["case"]: json.loads(x) for x in
               (OUT / f"exp2a_{base}.jsonl").read_text().splitlines() if x}  # fmt: skip
        for r in rows:
            o = old.get(r["case"], {})
            if correct(o.get("arr")) != correct(r.get("arr")):
                print(
                    f"  arr {base} -> {tag}: {r['case']} {correct(o.get('arr'))} -> "
                    f"{correct(r.get('arr'))}"
                )


def _worker(case_id: str) -> dict:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from rsbench.mode3_simjeb import run_tree

    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
    t0 = time.perf_counter()
    try:
        p = run_tree([sys.executable, __file__, "--one", case_id], TIMEOUT_S, env)
    except subprocess.TimeoutExpired:
        return {"case": case_id, "status_run": "timeout", "seconds": time.perf_counter() - t0}
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line:
        return json.loads(line[4:])
    return {"case": case_id, "status_run": "error", "error": (p.stderr or p.stdout)[-800:]}


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--summary":
        summary(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--base" else None)
        return 0
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "src")]
        try:
            row = {**run(sys.argv[2]), "status_run": "ok"}
        except Exception as exc:  # noqa: BLE001
            row = {"case": sys.argv[2], "status_run": "error",
                   "error": f"{type(exc).__name__}: {exc}"[:400]}  # fmt: skip
        print("ROW:" + json.dumps(row, default=str), flush=True)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--filter", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cases = json.loads((ROOT / "benchmarks" / "manifests" / "redesign_cases.json").read_text())
    pats = [p for p in a.filter.split(",") if p]
    todo = [c for c in cases["cases"] if (not pats or any(p in c for p in pats))
            and not c.startswith("fe:")]  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"exp2a_{a.tag}.jsonl"
    done = set()
    if path.is_file():
        done = {json.loads(x)["case"] for x in path.read_text().splitlines() if x.strip()}
    todo = [c for c in todo if c not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as fh:
        for row in ex.map(_worker, todo):
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            brief = {k: {q: row[k].get(q) for q in ("valid", "faces", "true_error_max_mm",
                                                     "seconds", "method", "rejected", "error")}
                     for k in ("v13", "hybrid") if isinstance(row.get(k), dict)}  # fmt: skip
            print(row["case"], row.get("status_run"), row.get("gt_faces"),
                  row.get("skipped", ""), brief, flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
