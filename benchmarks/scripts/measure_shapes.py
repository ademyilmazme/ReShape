"""How well the faces, edges and vertices of delivered shapes fit each other (report 39).

    python benchmarks/scripts/measure_shapes.py --tag r39 --workers 4 FOLDER [FOLDER ...]

Every ``outputs/result.brep`` below the folders (or ``unverified_result.brep``, or
``partial_result.brep`` of a failed run) is read in a process of its own and measured by the same
code, whatever version of ReShape made it: validity, open edges, largest entity tolerances, the
*proved* distance of every edge from its faces (``kernel.certify.boundary_spans``), the gaps between
consecutive trimming curves at the corners of every loop, and the kinds of faces. One row per
shape goes to ``benchmarks/manifests/shapes_<tag>.jsonl``; ``--summary`` prints the totals.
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
SRC = Path(os.environ.get("RESHAPE_BENCH_SRC", str(ROOT / "src")))
NAMES = ("result.brep", "unverified_result.brep", "partial_result.brep")
OVER_MM = (0.0125, 0.025, 0.05, 0.1)
ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")
TIMEOUT_S = 600.0
MAX_PIECES = 3_000_000


def loop_corner_gaps(handle) -> list[float]:
    """At every corner of every trimming loop: the distance in space between the point of the
    surface where one trimming curve ends and the one where the next begins."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepTools import BRepTools_WireExplorer
    from OCC.Core.TopAbs import TopAbs_REVERSED, TopAbs_WIRE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    out = []
    for name in handle.index.faces:
        face = handle.index.face(name)
        surface = BRep_Tool.Surface(face)
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        while wires.More():
            walk = BRepTools_WireExplorer(topods.Wire(wires.Current()), face)
            wires.Next()
            ends = []
            while walk.More():
                edge = topods.Edge(walk.Current())
                walk.Next()
                curve, a, b = BRep_Tool.CurveOnSurface(edge, face)
                if curve is None:
                    ends.append(None)
                    continue
                pts = [surface.Value(*curve.Value(t).Coord()) for t in (a, b)]
                ends.append(pts[::-1] if edge.Orientation() == TopAbs_REVERSED else pts)
            for one, two in zip(ends, ends[1:] + ends[:1], strict=True):
                out.append(float("inf") if None in (one, two) else one[1].Distance(two[0]))
    return out


def measure(path: str) -> dict:
    from reshape.kernel import analyzer_report, closure_report, read_brep, tolerance_report
    from reshape.kernel.certify import boundary_spans

    h = read_brep(path)
    h = getattr(h, "handle", h)
    closure, tol = closure_report(h), tolerance_report(h)
    kinds = h.index.surface_type_counts()
    uses, left = boundary_spans(h, max_pieces=MAX_PIECES)
    upper = [u.bound.upper_mm for u in uses]
    corners = loop_corner_gaps(h)
    return {
        "faces": len(h.index.faces), "edges": len(h.index.edges),
        "analytic_faces": sum(n for k, n in kinds.items() if k in ANALYTIC), "kinds": kinds,
        "valid": analyzer_report(h).valid,
        "open_edges": len(closure.free_edges),
        "non_manifold_edges": len(closure.non_manifold_edges),
        "vertex_tolerance_mm": tol.vertex_max, "edge_tolerance_mm": tol.edge_max,
        "face_tolerance_mm": tol.face_max,
        "edge_uses": len(uses), "uses_left": left,
        "gap_max_mm": max(upper, default=0.0),
        "gap_at_least_mm": max((u.bound.lower_mm for u in uses), default=0.0),
        "uses_over": {str(x): sum(g > x for g in upper) for x in OVER_MM},
        "tolerance_below_gap": sum(u.bound.lower_mm > u.tolerance_mm + 1e-9 for u in uses),
        "loop_corners": len(corners), "loop_gap_max_mm": max(corners, default=0.0),
        "loop_gaps_over_1um": sum(c > 1e-3 for c in corners),
    }  # fmt: skip


def shapes(folders: list[str]) -> list[Path]:
    out = []
    for folder in folders:
        for outputs in sorted(p for p in Path(folder).rglob("outputs") if p.is_dir()):
            found = [outputs / n for n in NAMES if (outputs / n).is_file()]
            out += found[:1]
    return out


def run_one(path: Path) -> dict:
    from rsbench.mode3_simjeb import run_tree

    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{SRC}"}
    row = {"shape": path.name, "job": path.parents[1].as_posix()}
    t0 = time.perf_counter()
    try:
        p = run_tree([sys.executable, __file__, "--one", str(path)], TIMEOUT_S, env)
    except subprocess.TimeoutExpired:
        return row | {"error": "timeout"}
    line = next((x for x in p.stdout.splitlines() if x.startswith("ROW:")), None)
    if line is None:
        return row | {"error": (p.stderr or p.stdout)[-300:]}
    return row | json.loads(line[4:]) | {"seconds": round(time.perf_counter() - t0, 1)}


def summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    gaps = sorted(r["gap_max_mm"] for r in ok)
    tols = sorted(max(r["edge_tolerance_mm"], r["vertex_tolerance_mm"]) for r in ok)
    return {
        "shapes": len(rows), "measured": len(ok), "valid": sum(r["valid"] for r in ok),
        "closed": sum(not r["open_edges"] and not r["non_manifold_edges"] for r in ok),
        "gap_median_mm": gaps[len(gaps) // 2] if gaps else None,
        "gap_max_mm": gaps[-1] if gaps else None,
        "shapes_with_gap_over": {str(x): sum(g > x for g in gaps) for x in OVER_MM},
        "tolerance_median_mm": tols[len(tols) // 2] if tols else None,
        "tolerance_max_mm": tols[-1] if tols else None,
        "shapes_with_tolerance_below_gap": sum(r["tolerance_below_gap"] > 0 for r in ok),
        "shapes_with_open_loops_1um": sum(r["loop_gaps_over_1um"] > 0 for r in ok),
        "analytic_faces": sum(r["analytic_faces"] for r in ok),
        "faces": sum(r["faces"] for r in ok),
    }  # fmt: skip


def main() -> int:
    if sys.argv[1:2] == ["--one"]:
        print("ROW:" + json.dumps(measure(sys.argv[2]), default=lambda x: x.item()))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("folders", nargs="*")
    a = ap.parse_args()
    out = ROOT / "benchmarks" / "manifests" / f"shapes_{a.tag}.jsonl"
    rows = [json.loads(x) for x in out.read_text("utf-8").splitlines()] if out.is_file() else []
    if not a.summary:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        done = {r["job"] for r in rows}
        todo = [p for p in shapes(a.folders) if p.parents[1].as_posix() not in done]
        print(f"{len(todo)} shapes, {a.workers} workers", flush=True)
        with ThreadPoolExecutor(a.workers) as pool, out.open("a", encoding="utf-8") as f:
            for row in pool.map(run_one, todo):
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
    print(json.dumps(summary(rows), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
