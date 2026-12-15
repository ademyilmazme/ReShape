"""Child process for p5_throughput.py: runs the mesh-scale operations on one binary STL."""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import MB, process_memory  # noqa: E402

N_QUERY = 100_000


def stage(name: str) -> None:
    print(f"STAGE {name}", flush=True)


def read_stl_numpy(path: str) -> np.ndarray:
    """Binary STL -> (F, 3, 3) float64 triangle soup (header 80 B, count 4 B, 50 B records)."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    arr = np.frombuffer(raw[84 : 84 + 50 * n], dtype=rec)
    return arr["v"].astype(np.float64)


def weld_unique(soup: np.ndarray):
    """Exact-duplicate vertex welding with np.unique(axis=0)."""
    v = soup.reshape(-1, 3)
    u, inv = np.unique(v, axis=0, return_inverse=True)
    return u, inv.reshape(-1, 3).astype(np.int32)


def weld_lexsort(soup: np.ndarray):
    """Same result, via lexsort on the three columns (avoids np.unique's structured sort)."""
    v = soup.reshape(-1, 3)
    order = np.lexsort((v[:, 2], v[:, 1], v[:, 0]))
    s = v[order]
    new = np.empty(len(s), bool)
    new[0] = True
    new[1:] = np.any(s[1:] != s[:-1], axis=1)
    grp = np.cumsum(new) - 1
    inv = np.empty(len(v), np.int64)
    inv[order] = grp
    return s[new], inv.reshape(-1, 3).astype(np.int32)


def edge_adjacency(faces: np.ndarray, nv: int):
    """Unique edges, per-edge face count, and face pairs of interior (count == 2) edges."""
    f = faces
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    key = e[:, 0].astype(np.int64) * nv + e[:, 1]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    first = np.empty(len(ks), bool)
    first[0] = True
    first[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(ks)))
    nf = len(f)
    face_of = (order % nf).astype(np.int32)
    two = counts == 2
    s2 = starts[two]
    pairs = np.column_stack([face_of[s2], face_of[s2 + 1]])
    edges_unique = e[order[starts]]
    return edges_unique, counts, pairs


def dihedrals(verts: np.ndarray, faces: np.ndarray, pairs: np.ndarray):
    t = verts[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n /= np.maximum(2 * area, 1e-300)[:, None]
    cosang = np.einsum("ij,ij->i", n[pairs[:, 0]], n[pairs[:, 1]])
    return np.arccos(np.clip(cosang, -1.0, 1.0)), n, area


def components(pairs: np.ndarray, nf: int) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(nf, nf))
    return int(connected_components(g, directed=False)[0])


def main(path: str, label: str, repeats: int, slow_repeats: int) -> None:
    import trimesh
    from scipy.spatial import cKDTree

    res: dict = {"label": label, "file_MB": Path(path).stat().st_size / MB}
    res["ws_after_imports_mb"] = process_memory()["current"] / MB
    timings: dict[str, list[float]] = {}

    def run(op: str, fn, reps: int):
        out = None
        for i in range(reps):
            stage(op if i == 0 else f"rep_{op}")
            t0 = time.perf_counter()
            out = fn()
            timings.setdefault(op, []).append(time.perf_counter() - t0)
        return out

    soup = run("load_numpy_stl", lambda: read_stl_numpy(path), repeats)
    nf = len(soup)
    res["triangles"] = nf

    def tm(process):
        return trimesh.load(path, process=process, force="mesh")

    m = run("load_trimesh_process_false", lambda: tm(False), repeats)
    del m
    m = run("load_trimesh_process_true_merge", lambda: tm(True), slow_repeats)
    res["trimesh_vertices_after_merge"] = len(m.vertices)
    del m

    verts, faces = run("weld_np_unique_axis0", lambda: weld_unique(soup), slow_repeats)
    nv = len(verts)
    res["vertices_welded"] = nv
    v2, f2 = run("weld_lexsort", lambda: weld_lexsort(soup), slow_repeats)
    res["weld_methods_agree"] = bool(len(v2) == nv and np.array_equal(v2, verts))
    del v2, f2
    soup = None  # release

    eu, counts, pairs = run("edge_face_adjacency", lambda: edge_adjacency(faces, nv), repeats)
    ne = len(eu)
    res["edges"] = ne
    res["edges_boundary"] = int((counts == 1).sum())
    res["edges_manifold"] = int((counts == 2).sum())
    res["edges_nonmanifold"] = int((counts > 2).sum())
    res["watertight_and_manifold"] = bool((counts == 2).all())
    res["euler_characteristic"] = int(nv - ne + nf)

    dih, normals, area = run("dihedral_angles", lambda: dihedrals(verts, faces, pairs), repeats)
    res["dihedral_gt_30deg_fraction"] = float((dih > np.radians(30)).mean())
    res["components"] = run("connected_components", lambda: components(pairs, nf), repeats)
    res["degenerate_triangles(area<1e-12)"] = int((area < 1e-12).sum())

    cent = verts[faces].mean(axis=1)
    rng = np.random.default_rng(0)
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    q = cent[rng.integers(0, nf, N_QUERY)] + rng.normal(0, 0.01 * diag, (N_QUERY, 3))

    tree = run("ckdtree_build_centroids", lambda: cKDTree(cent), repeats)
    run("ckdtree_query_1e5_workers1", lambda: tree.query(q, workers=1), repeats)
    run("ckdtree_query_1e5_workers4", lambda: tree.query(q, workers=4), repeats)
    tree = None  # release

    from rtree import index

    boxes = np.concatenate([verts[faces].min(axis=1), verts[faces].max(axis=1)], axis=1)

    def rt_build():
        def gen():
            for i in range(nf):
                yield (i, tuple(boxes[i]), None)

        p = index.Property()
        p.dimension = 3
        return index.Index(gen(), properties=p)

    rt = run("rtree_build_triangle_boxes", rt_build, 1)

    def rt_query():
        out = np.empty(N_QUERY, np.int64)
        for i, p in enumerate(q):
            out[i] = next(iter(rt.nearest((*p, *p), 1)))
        return out

    nq = N_QUERY if nf <= 1_500_000 else 20_000
    res["rtree_query_count"] = nq
    q_full = q
    q = q_full[:nq]
    run("rtree_nearest_bbox_query", rt_query, 1)
    rt = None  # release

    # exact closest-point with trimesh (rtree + per-candidate exact distance), few queries
    tmesh = trimesh.Trimesh(verts, faces, process=False)
    qe = q_full[:1000]
    run("trimesh_closest_point_1e3_exact", lambda: trimesh.proximity.closest_point(tmesh, qe), 1)

    stage("done")
    res["timings_s"] = timings
    res["median_s"] = {k: statistics.median(v) for k, v in timings.items()}
    res["ws_final_mb"] = process_memory()["current"] / MB
    # analytic size of the persistent indexed-mesh layout actually built here
    layout = {
        "vertices_f64": verts.nbytes,
        "faces_i32": faces.nbytes,
        "edges_unique_i32": eu.nbytes,
        "edge_counts_i64": counts.nbytes,
        "interior_face_pairs_i32": pairs.nbytes,
        "face_normals_f64": normals.nbytes,
        "face_areas_f64": area.nbytes,
        "dihedrals_f64": dih.nbytes,
    }
    res["layout_bytes"] = layout
    res["layout_bytes_per_triangle"] = {k: v / nf for k, v in layout.items()}
    res["layout_bytes_per_triangle_total"] = sum(layout.values()) / nf
    print("RESULT " + json.dumps(res), flush=True)
    print("END", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
