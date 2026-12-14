"""E9: closest-point queries on triangle meshes, trimesh+rtree vs SciPy cKDTree candidates.

Run from the repository root:
    python research/prototypes/e9_proximity/run_e9.py [--quick]

Candidate method (exact, KD-tree on triangle centroids):
1. ``ub``: nearest centroid per query point, exact point-triangle distance to that
   triangle -> an upper bound ``d_ub`` of the distance to the mesh;
2. ``cand``: all triangles whose centroid lies within ``d_ub + r_max`` of the point,
   where ``r_max`` is the largest centroid-to-vertex distance over all triangles
   (every triangle lies inside the ball of radius ``r_max`` around its centroid, so the
   closest triangle is guaranteed to be a candidate);
3. exact point-triangle distance (``trimesh.triangles.closest_point``) to all
   candidates; the minimum is the answer.
The circumradius is *not* a valid bound: for the right triangle (0,0),(1,0),(0,1) the
circumradius is 0.707 but the farthest vertex is 0.745 from the centroid.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "benchmarks"))

from rsbench import manifest, occ_utils  # noqa: E402
from rsbench.metrics import perf  # noqa: E402

PAIR_BUDGET = 500_000  # candidate pairs processed per chunk


def triangle_stats(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    t = vertices[triangles]
    e = np.stack(
        [
            np.linalg.norm(t[:, 1] - t[:, 0], axis=1),
            np.linalg.norm(t[:, 2] - t[:, 1], axis=1),
            np.linalg.norm(t[:, 0] - t[:, 2], axis=1),
        ],
        axis=1,
    )
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    lmax = e.max(axis=1)
    ok = area > 0
    aspect = lmax[ok] ** 2 / (2.0 * area[ok])  # longest edge / altitude on it
    cen = t.mean(axis=1)
    r_c = np.linalg.norm(t - cen[:, None, :], axis=2).max(axis=1)
    return {
        "n_triangles": len(triangles),
        "aspect_max": float(aspect.max()),
        "aspect_median": float(np.median(aspect)),
        "aspect_p99": float(np.percentile(aspect, 99)),
        "degenerate_triangles": int((~ok).sum()),
        "longest_edge_max_mm": float(lmax.max()),
        "r_max_mm": float(r_c.max()),
        "r_median_mm": float(np.median(r_c)),
    }


def tri_dist(tri: np.ndarray, pts: np.ndarray) -> np.ndarray:
    cp = trimesh.triangles.closest_point(tri, pts)
    return np.linalg.norm(cp - pts, axis=1)


def query_trimesh(vertices, triangles, pts) -> np.ndarray:
    tm = trimesh.Trimesh(vertices, triangles, process=False)
    _, d, _ = trimesh.proximity.closest_point(tm, pts)
    return d


def query_kdtree(vertices, triangles, pts) -> np.ndarray:
    tri = vertices[triangles]
    cen = tri.mean(axis=1)
    r_max = float(np.linalg.norm(tri - cen[:, None, :], axis=2).max())
    tree = cKDTree(cen)
    _, k = tree.query(pts)
    d_ub = tri_dist(tri[k], pts)
    out = np.empty(len(pts))
    start = 0
    n = len(pts)
    while start < n:
        # choose a chunk whose candidate pairs fit the budget
        stop = min(n, start + 4096)
        while True:
            cnt = tree.query_ball_point(
                pts[start:stop], d_ub[start:stop] + r_max, return_length=True
            )
            if cnt.sum() <= PAIR_BUDGET or stop - start == 1:
                break
            stop = start + max(1, (stop - start) // 2)
        lists = tree.query_ball_point(pts[start:stop], d_ub[start:stop] + r_max)
        lens = np.array([len(x) for x in lists])
        flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
        owner = np.repeat(np.arange(stop - start), lens)
        d = tri_dist(tri[flat], pts[start:stop][owner])
        offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
        out[start:stop] = np.minimum.reduceat(d, offs)
        start = stop
    return out


def brute_force(vertices, triangles, pts) -> np.ndarray:
    tri = vertices[triangles]
    out = np.empty(len(pts))
    chunk = max(1, 2_000_000 // len(tri))
    for i in range(0, len(pts), chunk):
        p = pts[i : i + chunk]
        t = np.tile(tri, (len(p), 1, 1))
        q = np.repeat(p, len(tri), axis=0)
        out[i : i + chunk] = tri_dist(t, q).reshape(len(p), len(tri)).min(axis=1)
    return out


def make_meshes(quick: bool) -> dict:
    meshes: dict = {}
    for sub in (4,) if quick else (5,):
        m = trimesh.creation.icosphere(subdivisions=sub, radius=10.0)
        meshes[f"regular_icosphere_sub{sub}"] = (m.vertices, m.faces, "regular")
    grid = 100 if quick else 150
    xs = np.linspace(0, 100, grid)
    gx, gy = np.meshgrid(xs, xs)
    gz = 3.0 * np.sin(gx / 15.0) * np.cos(gy / 11.0)
    v = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    idx = np.arange(grid * grid).reshape(grid, grid)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    f = np.concatenate(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)]
    )
    meshes[f"regular_height_field_{grid}"] = (v, f, "regular")
    # CAD tessellations: long thin strips
    cyl = BRepPrimAPI_MakeCylinder(2.0, 200.0).Shape()
    for lin, ang, tag in ((0.5, 0.5, "coarse"), (0.01, 0.1, "fine"), (1e-3, 0.01, "very_fine")):
        shape = BRepPrimAPI_MakeCylinder(2.0, 200.0).Shape()
        mg = occ_utils.tessellate(shape, lin, ang)
        meshes[f"cad_cylinder_L200_R2_{tag}"] = (mg.vertices, mg.triangles, "cad_needle")
    del cyl
    box = BRepPrimAPI_MakeBox(200.0, 20.0, 20.0).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    exp = TopExp_Explorer(box, TopAbs_EDGE)
    seen = []
    while exp.More():
        e = topods.Edge(exp.Current())
        if not any(e.IsSame(s) for s in seen):
            seen.append(e)
            lo, hi = occ_utils.bounding_box(e)
            if (hi - lo)[0] > 100.0:  # edges along X
                mk.Add(2.0, e)
        exp.Next()
    fil = mk.Shape()
    for lin, ang, tag in ((0.5, 0.5, "coarse"), (0.02, 0.1, "fine"), (1e-3, 0.01, "very_fine")):
        mg = occ_utils.tessellate(fil, lin, ang)
        meshes[f"cad_filleted_bar_200x20x20_{tag}"] = (mg.vertices, mg.triangles, "cad_needle")
    return meshes


def query_points(vertices, triangles, n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    pad = 0.1 * np.linalg.norm(hi - lo)
    box = rng.uniform(lo - pad, hi + pad, size=(n, 3))
    tm = trimesh.Trimesh(vertices, triangles, process=False)
    surf, _ = trimesh.sample.sample_surface(tm, n, seed=seed)
    near = surf + rng.normal(scale=0.01 * np.linalg.norm(hi - lo), size=surf.shape)
    return {"uniform_bbox": box, "near_surface": near}


def run(quick: bool) -> dict:
    n_q = 3000 if quick else 5000
    n_ref = 100 if quick else 200
    results = []
    for name, (v, f, kind) in make_meshes(quick).items():
        v = np.asarray(v, dtype=np.float64)
        f = np.asarray(f, dtype=np.int64)
        stats = triangle_stats(v, f)
        for qname, pts in query_points(v, f, n_q, seed=7).items():
            ref_idx = np.random.default_rng(3).choice(len(pts), n_ref, replace=False)
            t0 = time.perf_counter()
            ref = brute_force(v, f, pts[ref_idx])
            t_ref = time.perf_counter() - t0
            row = {
                "mesh": name,
                "kind": kind,
                "queries": qname,
                "n_queries": len(pts),
                "n_reference": n_ref,
                "reference_time_s": t_ref,
                **stats,
                "methods": {},
            }
            outs = {}
            for mname, fn in (("trimesh_rtree", query_trimesh), ("kdtree_centroid", query_kdtree)):
                # timing and working set without tracemalloc (tracing distorts both)
                d, rec = perf.measure(fn, v, f, pts, trace_python=False)
                outs[mname] = d
                # Python/NumPy allocation peak on a 1000-query subset (tracing is slow)
                _, rec_tm = perf.measure(fn, v, f, pts[:1000])
                row["methods"][mname] = {
                    "time_s": rec.runtime_s,
                    "us_per_query": 1e6 * rec.runtime_s / len(pts),
                    "tracemalloc_peak_mb_1000_queries": rec_tm.tracemalloc_peak_bytes / 2**20,
                    "peak_working_set_mb": rec.peak_working_set_bytes / 2**20,
                    "working_set_before_mb": rec.working_set_before_bytes / 2**20,
                    "max_abs_diff_to_brute_force_mm": float(np.abs(d[ref_idx] - ref).max()),
                }
            row["max_abs_diff_between_methods_mm"] = float(
                np.abs(outs["trimesh_rtree"] - outs["kdtree_centroid"]).max()
            )
            results.append(row)
            m = row["methods"]
            print(
                f"{name:38s} {qname:13s} T={stats['n_triangles']:7d} "
                f"aspect_max={stats['aspect_max']:9.1f} "
                f"trimesh {m['trimesh_rtree']['time_s']:7.2f}s "
                f"kd {m['kdtree_centroid']['time_s']:7.2f}s "
                f"err {m['trimesh_rtree']['max_abs_diff_to_brute_force_mm']:.1e}/"
                f"{m['kdtree_centroid']['max_abs_diff_to_brute_force_mm']:.1e}",
                flush=True,
            )
    return {"quick": quick, "n_queries": n_q, "results": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller meshes and fewer queries")
    ap.add_argument("--out", default=str(manifest.MANIFEST_ROOT / "e9_proximity_results.json"))
    args = ap.parse_args()
    payload = {
        "experiment": "E9 closest-point queries: trimesh+rtree vs cKDTree centroid candidates",
        "notes": [
            "distances in mm; times are wall clock of build + query on this machine",
            "reference = brute force over all triangles on a random subset of the queries",
            "tracemalloc excludes OCC/rtree native memory; working set is process-wide",
        ],
        **run(args.quick),
    }
    out = manifest.write_manifest(args.out, payload)
    print("wrote", out)


if __name__ == "__main__":
    main()
