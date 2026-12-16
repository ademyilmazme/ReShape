"""Mode 1 segmentation against ground truth (1.2): the production regions (``reshape.recon``)
of tessellated synthetic parts, at a fine and a coarse tessellation.

Each part of every synthetic family (``rsbench.synth``) is tessellated by the kernel with exact
per-triangle face labels (fine, coarse, and fine with noise along the vertex normals), written
as an STL and read back as Mode 1 reads it; the regions are
those Mode 1 builds faces from (standard tier, the run's own tolerance). Metrics per mesh
(``rsbench.metrics.segmentation``): accuracy, mean IoU, regions against faces, extra segments,
over-segmented and merged faces, surface-type accuracy, boundary precision and recall, time and
the peak working set of the process (one process per part).

    python benchmarks/scripts/run_segmentation_bench.py --tag v12 [--src TREE/src]

``--src`` runs another source tree (the baseline). Rows go to
data/benchmarks/experiments/segmentation12/<tag>.jsonl, the summary to
benchmarks/manifests/segmentation12_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# linear deflection (mm), angular deflection (rad), noise along the vertex normals (sigma, mm)
SETTINGS = {"fine": (0.05, 0.5, 0.0), "coarse": (0.5, 0.5, 0.0), "noisy": (0.05, 0.5, 0.005)}
ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")
TIMEOUT_S = 600


def _init(src: str) -> None:
    for p in (src, str(ROOT / "benchmarks")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _peak_mb() -> float | None:
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t)] + [
                (f"f{k}", ctypes.c_size_t) for k in range(6)]  # fmt: skip

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        proc = ctypes.c_void_p(-1)  # GetCurrentProcess(): the pseudo-handle, pointer-sized
        psapi = ctypes.WinDLL("psapi")  # its own function objects: others set their argtypes
        if not psapi.GetProcessMemoryInfo(proc, ctypes.byref(c), c.cb):
            return None
        return c.PeakWorkingSetSize / 2**20
    except AttributeError, OSError:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _write_stl(path: Path, V, T) -> None:
    import numpy as np

    t = V[T].astype(np.float32)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, t
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + np.uint32(len(T)).tobytes() + rec.tobytes())


def _vertex_normals(V, T):
    import numpy as np

    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    acc = np.zeros_like(V)
    for k in range(3):
        np.add.at(acc, T[:, k], n)
    return acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-30)[:, None]


def _regions(V, T, tol: float, cap: float):
    """Labels, kind per region and segmentation info, from this source tree (1.2: the shared
    region finder; 1.1: segmentation and the reconstruction's fit re-test)."""
    try:
        from reshape.recon.regions import find_regions

        r = find_regions(V, T, fit_tol_mm=tol, facet_cap_mm=cap)
        kinds = {k: (r.fits[k][0] if k in r.fits else "freeform") for k in r.types}
        return r.labels, kinds, r.seg
    except ImportError:
        import numpy as np

        from reshape.recon import reconstruct as rc
        from reshape.recon.edges import INTERIOR, SHARP, classify_ta
        from reshape.recon.meshgraph import build_edge_table
        from reshape.recon.segment import SegParams, segment

        table = build_edge_table(V, T)
        lab = np.asarray(classify_ta(table))
        labels, types, seg = segment(table, lab != INTERIOR,
                                     SegParams(tau_mm=tol, deadline_s=120.0, facet_cap_mm=cap),
                                     sharp=lab == SHARP)  # fmt: skip
        fits, _free, _m = rc._fits(seg.pop("fits"), types, table, labels, tol, cap)
        kinds = {k: (fits[k][0] if k in fits else "freeform") for k in types}
        return labels, kinds, seg


def run_part(spec: dict) -> list[dict]:
    import numpy as np
    from rsbench import occ_utils as ou
    from rsbench.metrics.segmentation import segmentation_metrics
    from rsbench.synth.generate import generate_part
    from scipy.spatial import cKDTree

    from reshape.core.tolerance import EPS64, InputCharacteristics, ToleranceContext, ToleranceSpec
    from reshape.mesh.stl import read_stl

    part = generate_part(spec["family"], spec["index"])
    gt_types = {f.index: (f.surface_type if f.surface_type in ANALYTIC else "freeform")
                for f in part.gt.faces}  # fmt: skip
    rows = []
    for name, (lin, ang, sigma) in SETTINGS.items():
        row = {**spec, "setting": name}
        try:
            mesh = ou.tessellate(part.shape, lin, ang)
            V0 = np.asarray(mesh.vertices, float)
            if sigma > 0:  # the same noise for every code version (seeded by the part)
                rng = np.random.default_rng(1000 * spec["index"] + len(spec["family"]))
                V0 = V0 + _vertex_normals(V0, mesh.triangles) * rng.normal(0, sigma, (len(V0), 1))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "part.stl"
                _write_stl(path, V0, mesh.triangles)
                stl = read_stl(path)
            V, T = stl.vertices, stl.triangles
            # ground truth of the triangles as read (degenerate and duplicate ones dropped)
            c0 = V0[mesh.triangles].mean(axis=1)
            d, idx = cKDTree(c0).query(V[T].mean(axis=1))
            gt = np.asarray(mesh.face_ids)[idx]
            lo, hi = V.min(axis=0), V.max(axis=0)
            ch = InputCharacteristics(
                max_abs_coordinate_mm=float(abs(V).max()),
                diagonal_mm=float(math.dist(lo.tolist(), hi.tolist())),
                coordinate_epsilon=EPS64,
                input_uncertainty_mm=math.hypot(stl.quantisation_mm, stl.sagitta_mm),
            )
            tc = ToleranceContext.from_spec(ToleranceSpec.tier("standard"), ch)
            t0 = time.perf_counter()
            labels, kinds, seg = _regions(V, T, tc.surface_budget_mm, 2.0 * stl.sagitta_mm + 1e-4)
            secs = time.perf_counter() - t0
            pred = {
                k: ("freeform" if v in ("bspline", "freeform") else v) for k, v in kinds.items()
            }
            rep = segmentation_metrics(gt, labels, mesh=(V, T), gt_types=gt_types,
                                       pred_types=pred)  # fmt: skip
            count: dict[str, int] = {}
            for v in kinds.values():
                count[v] = count.get(v, 0) + 1
            row.update(
                n_triangles=int(len(T)), gt_match_max_mm=float(d.max()),
                fit_tol_mm=tc.surface_budget_mm, accuracy=rep.accuracy, mean_iou=rep.mean_iou,
                n_gt_faces=rep.n_gt_faces, n_regions=rep.n_pred_segments,
                extra_segments=rep.extra_segments,
                over_segmented_faces=rep.over_segmented_faces, merged_faces=rep.merged_faces,
                under_segmenting_segments=rep.under_segmenting_segments,
                type_accuracy=rep.type_accuracy, type_accuracy_area=rep.type_accuracy_area,
                boundary_precision=(rep.boundary or {}).get("length_precision"),
                boundary_recall=(rep.boundary or {}).get("length_recall"),
                region_types=count, n_groups=seg.get("n_groups"),
                n_merged=seg.get("n_merged_across_groups"),
                n_reassigned=seg.get("n_triangles_reassigned"), seconds=secs, status="ok",
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - recorded per mesh
            row.update(status="error", error=f"{type(exc).__name__}: {exc}"[:400])
        rows.append(row)
    peak = _peak_mb()
    for r in rows:
        r["peak_working_set_mb"] = peak
    return rows


def _cases(per_family: int) -> list[dict]:
    from rsbench.manifest import split_of
    from rsbench.synth.families import FAMILIES
    from rsbench.synth.generate import part_id_of

    return [{"part_id": part_id_of(f, i), "family": f, "index": i,
             "split": split_of(part_id_of(f, i))}
            for f in sorted(FAMILIES) for i in range(per_family)]  # fmt: skip


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for name in SETTINGS:
        ok = [r for r in rows if r["setting"] == name and r["status"] == "ok"]
        if not ok:
            continue
        n = len(ok)
        out[name] = {
            "n_meshes": n,
            "errors": sum(r["setting"] == name and r["status"] != "ok" for r in rows),
            "n_gt_faces": sum(r["n_gt_faces"] for r in ok),
            "n_regions": sum(r["n_regions"] for r in ok),
            "accuracy_mean": sum(r["accuracy"] for r in ok) / n,
            "mean_iou_mean": sum(r["mean_iou"] for r in ok) / n,
            "extra_segments": sum(r["extra_segments"] for r in ok),
            "over_segmented_faces": sum(r["over_segmented_faces"] for r in ok),
            "merged_faces": sum(r["merged_faces"] for r in ok),
            "type_accuracy_mean": sum(r["type_accuracy"] or 0.0 for r in ok) / n,
            "exact_face_count": sum(r["n_regions"] == r["n_gt_faces"] for r in ok),
            "seconds_total": sum(r["seconds"] for r in ok),
            "peak_working_set_mb_max": max(r["peak_working_set_mb"] or 0.0 for r in ok),
            "by_family": {
                f: {"regions": sum(r["n_regions"] for r in ok if r["family"] == f),
                    "faces": sum(r["n_gt_faces"] for r in ok if r["family"] == f),
                    "accuracy": sum(r["accuracy"] for r in ok if r["family"] == f)
                    / max(1, sum(r["family"] == f for r in ok))}
                for f in sorted({r["family"] for r in ok})
            },
        }  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--src", default=str(ROOT / "src"))
    ap.add_argument("--per-family", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    _init(args.src)
    cases = _cases(args.per_family)
    out_dir = ROOT / "data" / "benchmarks" / "experiments" / "segmentation12"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / f"{args.tag}.jsonl"
    rows: list[dict] = []
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(args.workers, initializer=_init, initargs=(args.src,), maxtasksperchild=1)
    with pool, rows_path.open("w", encoding="utf-8") as fh:
        pending = [(c, pool.apply_async(run_part, (c,))) for c in cases]
        for c, res in pending:
            try:
                got = res.get(TIMEOUT_S)
            except mp.TimeoutError:
                got = [{**c, "setting": s, "status": "timeout"} for s in SETTINGS]
            for r in got:
                fh.write(json.dumps(r, default=str) + "\n")
                fh.flush()
            rows += got
            print(c["part_id"], [(r["setting"], r.get("n_regions"), r.get("n_gt_faces"),
                                  r["status"]) for r in got], flush=True)  # fmt: skip
    summary = {"tag": args.tag, "src": Path(args.src).as_posix().rsplit("/", 2)[-2],
               "settings": SETTINGS, "per_family": args.per_family,
               "wall_s": time.perf_counter() - t0, "summary": summarise(rows)}  # fmt: skip
    man = ROOT / "benchmarks" / "manifests" / f"segmentation12_{args.tag}.json"
    man.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["summary"], indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
