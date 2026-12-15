"""Dataset audit driver (experiment E1). Each subcommand writes JSON under data/benchmarks/audit/.

Usage (from the repo root, inside the project environment):
    python benchmarks/scripts/audit_datasets.py <command> [args]

Commands:
    simjeb-nodes <0|1>   node-order check for one CSV half (all models, streamed)
    simjeb-summary       merge the halves into benchmarks/manifests/dataset_audit.json (SimJEB part)
Other commands are added below as the audit proceeds.
"""

from __future__ import annotations

import collections
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsbench import occ_utils  # noqa: E402
from rsbench.datasets import SIMJEB_DIR, abc, brep_checks, miniyaml, simjeb, subsets  # noqa: E402
from rsbench.manifest import DATA_ROOT, MANIFEST_ROOT  # noqa: E402

AUDIT_DIR = DATA_ROOT / "audit"


def cmd_simjeb_nodes(half: int) -> None:
    csv_zip = simjeb.CSV_ZIPS[half]
    csv_members = simjeb.model_ids(csv_zip, r"(\d+)field\.csv")
    obj_members = simjeb.model_ids(simjeb.OBJ_ZIP, r"(\d+)\.obj")
    out = AUDIT_DIR / f"simjeb_nodes_{half}.json"
    results: dict[str, dict] = {}
    t0 = time.time()
    with (
        zipfile.ZipFile(SIMJEB_DIR / csv_zip) as zc,
        zipfile.ZipFile(SIMJEB_DIR / simjeb.OBJ_ZIP) as zo,
    ):
        for k, mid in enumerate(sorted(csv_members)):
            if mid not in obj_members:
                results[str(mid)] = {"error": "missing OBJ"}
                continue
            try:
                results[str(mid)] = simjeb.check_model(
                    zo.read(obj_members[mid]), zc.read(csv_members[mid])
                )
            except Exception as exc:  # recorded, not hidden
                results[str(mid)] = {"error": f"{type(exc).__name__}: {exc}"}
            if k % 10 == 0:
                print(
                    f"half {half}: {k + 1}/{len(csv_members)} {time.time() - t0:.0f}s", flush=True
                )
    only_obj = sorted(set(obj_members) - set(csv_members))
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"csv_zip": csv_zip, "models": results, "obj_ids_not_in_this_half": only_obj}),
        encoding="utf-8",
    )
    print("done", out)


def cmd_simjeb_fem(half: int) -> None:
    out = AUDIT_DIR / f"simjeb_fem_{half}.json"
    res: dict[str, dict] = {}
    members = simjeb.model_ids(simjeb.FEM_ZIPS[half], r"(\d+)\.fem")
    with zipfile.ZipFile(SIMJEB_DIR / simjeb.FEM_ZIPS[half]) as z:
        for k, mid in enumerate(sorted(members)):
            res[str(mid)] = simjeb.parse_deck_loads(z.read(members[mid]))
            if k % 10 == 0:
                print(f"fem half {half}: {k + 1}/{len(members)}", flush=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    print("done", out)


# ------------------------------------------------------------------ ABC

FEAT_TO_OCC = {
    "Plane": "plane",
    "Cylinder": "cylinder",
    "Cone": "cone",
    "Sphere": "sphere",
    "Torus": "torus",
    "BSpline": "bspline",
    "Revolution": "revolution",
    "Extrusion": "extrusion",
}


def _stl_stats(v: np.ndarray, tri: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    wv, wt = abc.weld(v, tri)
    e = np.sort(np.concatenate([wt[:, [0, 1]], wt[:, [1, 2]], wt[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    area2 = np.linalg.norm(
        np.cross(wv[wt[:, 1]] - wv[wt[:, 0]], wv[wt[:, 2]] - wv[wt[:, 0]]), axis=1
    )
    return (
        {
            "n_triangles": int(len(wt)),
            "n_vertices_welded": int(len(wv)),
            "edges_shared_by_2": int((cnt == 2).sum()),
            "edges_boundary": int((cnt == 1).sum()),
            "edges_nonmanifold": int((cnt > 2).sum()),
            "watertight": bool((cnt == 2).all()),
            "n_degenerate_triangles": int((area2 < 1e-12).sum()),
            "bbox_min": wv.min(axis=0).tolist(),
            "bbox_max": wv.max(axis=0).tolist(),
        },
        wv,
        wt,
    )


def _step_units(path: Path) -> str:
    """Declared length unit(s) of a STEP file, e.g. "SI $ METRE" or "CONVERSION 'METRE'"."""
    text = path.read_bytes().decode("latin-1")
    out = []
    for m in re.finditer(r"#\d+\s*=\s*\(([^;]*?LENGTH_UNIT[^;]*?)\)\s*;", text):
        body = re.sub(r"\s+", " ", m.group(1))
        si = re.search(r"SI_UNIT\(\s*([^,]*),\s*\.(\w+)\.", body)
        conv = re.search(r"CONVERSION_BASED_UNIT\(\s*'([^']*)'", body)
        if conv:
            out.append(f"CONVERSION '{conv.group(1)}'")
        elif si:
            out.append(f"SI {si.group(1).strip()} {si.group(2)}")
    return "|".join(sorted(set(out))) or "none"


def audit_abc_model(it: dict, deep: bool) -> dict:
    root = subsets.SUBSET_ROOT / "abc"
    name = lambda r: root / r / Path(it["members"][r]["name"]).name  # noqa: E731
    rec: dict = {
        "id": it["id"],
        "stratum": it["stratum"],
        "step_bytes": it["members"]["step"]["size"],
    }
    t0 = time.time()
    v, tri, binary = abc.read_stl(name("stl2").read_bytes())
    v = v * abc.STL2_TO_MM  # stl2 numbers are metres (measured, see docs/research/18)
    st, wv, wt = _stl_stats(v, tri)
    rec["stl"] = {"binary": binary, **st}
    rec["step_units_declared"] = _step_units(name("step"))
    shape = occ_utils.read_step(name("step"))
    faces = occ_utils.face_map(shape)
    rec["step"] = {
        "n_faces": faces.Size(),
        "valid": occ_utils.is_valid(shape),
        "volume_mm3": occ_utils.volume_mm3(shape),
        "area_mm2": occ_utils.area_mm2(shape),
        "surface_types": dict(
            collections.Counter(
                occ_utils.surface_type(faces.FindKey(i)) for i in range(1, faces.Size() + 1)
            )
        ),
    }
    lo, hi = occ_utils.bounding_box(shape)
    rec["step"]["bbox_min"], rec["step"]["bbox_max"] = lo.tolist(), hi.tolist()
    diag_step = float(np.linalg.norm(hi - lo))
    diag_stl = float(np.linalg.norm(np.array(st["bbox_max"]) - np.array(st["bbox_min"])))
    rec["diag_ratio_stl_over_step"] = diag_stl / diag_step
    rec["diag_step_mm"] = diag_step
    # mesh volume (divergence theorem) against the B-Rep volume
    p = wv[wt]
    vol = float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)
    rec["stl_signed_volume_over_step_volume"] = vol / rec["step"]["volume_mm3"]
    if deep:
        dv = brep_checks.distances(shape, wv, 100)
        cent = p.mean(axis=1)
        dc = brep_checks.distances(shape, cent, 100)
        rec["dist_vertices_to_brep_mm"] = brep_checks.summarize(dv)
        rec["dist_centroids_to_brep_mm"] = brep_checks.summarize(dc)
        rec["dist_vertices_rel_diag_max"] = float(np.nanmax(dv) / diag_step)
    # feature file
    fpath = name("feat")
    rec["feat_bytes"] = fpath.stat().st_size
    if rec["feat_bytes"] > 60_000_000:
        rec["feat"] = {"skipped": "larger than 60 MB"}
    else:
        try:
            d = miniyaml.loads(fpath.read_text(encoding="utf-8"))
            surfs, curves = d.get("surfaces") or [], d.get("curves") or []
            nface = sum(len(s["face_indices"]) for s in surfs)
            mx_f = max((max(s["face_indices"]) for s in surfs if s["face_indices"]), default=-1)
            mx_v = max((max(s["vert_indices"]) for s in surfs if s["vert_indices"]), default=-1)
            ftypes = collections.Counter(s["type"] for s in surfs)
            step_hist = collections.Counter()
            for k, c in ftypes.items():
                step_hist[FEAT_TO_OCC.get(k, k.lower())] += c
            rec["feat"] = {
                "n_surfaces": len(surfs),
                "n_curves": len(curves),
                "surface_types": dict(ftypes),
                "curve_types": dict(collections.Counter(c["type"] for c in curves)),
                "n_labelled_faces": nface,
                "max_face_index": mx_f,
                "max_vert_index": mx_v,
                "labelled_faces_over_stl_triangles": nface / len(wt),
                "max_vert_index_over_stl_welded_vertices": (mx_v + 1) / len(wv),
                "face_indices_fit_stl2": bool(mx_f < len(wt)),
                "surfaces_equal_step_faces": len(surfs) == rec["step"]["n_faces"],
                "type_hist_equal_step": dict(step_hist) == rec["step"]["surface_types"],
                "keys_surface": sorted({k for s in surfs for k in s}),
            }
            if rec["feat"]["face_indices_fit_stl2"]:
                res = []
                for s in surfs:
                    if s["type"] == "Plane" and s["face_indices"]:
                        a, b, c, dd = s["coefficients"]
                        n = np.array([a, b, c])
                        cen = p[np.array(s["face_indices"])].mean(axis=1)
                        res.append(float(np.abs(cen @ n + dd).max() / np.linalg.norm(n)))
                rec["feat"]["plane_residual_max_mm_if_indices_were_stl2"] = (
                    max(res) if res else None
                )
        except Exception as exc:
            rec["feat"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        o = (
            miniyaml.loads(name("ofs").read_text(encoding="utf-8"))
            if "ofs" in it["members"]
            else None
        )
        if o:
            feats = o.get("features") or []
            rec["ofs"] = {
                "n_features": len(feats),
                "feature_types": dict(
                    collections.Counter(
                        (f.get("message") or {}).get("featureType", f.get("typeName"))
                        for f in feats
                    )
                ),
            }
    except Exception as exc:
        rec["ofs"] = {"error": f"{type(exc).__name__}: {exc}"}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cmd_abc(shard: int = 0, n_shards: int = 1, deep_every: int = 5) -> None:
    doc = json.loads(subsets.manifest_path("abc").read_text(encoding="utf-8"))
    out = AUDIT_DIR / f"abc_models_{shard}.json"
    res = []
    items = list(enumerate(doc["items"]))[shard::n_shards]
    for n, (k, it) in enumerate(items):
        try:
            res.append(audit_abc_model(it, deep=(k % deep_every == 0)))
        except Exception as exc:
            res.append({"id": it["id"], "error": f"{type(exc).__name__}: {exc}"})
        if n % 5 == 0:
            print(f"abc shard {shard}: {n + 1}/{len(items)}", flush=True)
            out.write_text(json.dumps(res), encoding="utf-8")
    out.write_text(json.dumps(res), encoding="utf-8")
    print("done", out)


# ------------------------------------------------------------------ SimJEB geometry


def cmd_simjeb_geom() -> None:
    doc = json.loads(subsets.manifest_path("simjeb").read_text(encoding="utf-8"))
    root = subsets.SUBSET_ROOT / "simjeb"
    res = []
    for it in doc["items"]:
        mid = it["id"]
        t0 = time.time()
        shape = occ_utils.read_step(root / "step" / f"{mid}.stp")
        lo, hi = occ_utils.bounding_box(shape)
        v, tri = simjeb.parse_obj((root / "obj" / f"{mid}.obj").read_bytes())
        vcen = v[tri].mean(axis=1)
        d_v = brep_checks.distances(shape, v, 200)
        d_c = brep_checks.distances(shape, vcen, 200)
        faces = occ_utils.face_map(shape)
        res.append(
            {
                "id": mid,
                "category": it["stratum"],
                "step_faces": faces.Size(),
                "step_valid": occ_utils.is_valid(shape),
                "step_bbox_min": lo.tolist(),
                "step_bbox_max": hi.tolist(),
                "obj_bbox_min": v.min(axis=0).tolist(),
                "obj_bbox_max": v.max(axis=0).tolist(),
                "step_volume_mm3": occ_utils.volume_mm3(shape),
                "step_surface_types": dict(
                    collections.Counter(
                        occ_utils.surface_type(faces.FindKey(i)) for i in range(1, faces.Size() + 1)
                    )
                ),
                "dist_obj_vertices_to_brep_mm": brep_checks.summarize(d_v),
                "dist_obj_centroids_to_brep_mm": brep_checks.summarize(d_c),
                "seconds": round(time.time() - t0, 1),
            }
        )
        print("simjeb-geom", mid, res[-1]["dist_obj_vertices_to_brep_mm"], flush=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / "simjeb_geom.json").write_text(json.dumps(res), encoding="utf-8")


# ------------------------------------------------------------------ Fusion 360


def _face_areas(shape) -> np.ndarray:
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps

    faces = occ_utils.face_map(shape)
    out = []
    for i in range(1, faces.Size() + 1):
        props = GProp_GProps()
        brepgprop.SurfaceProperties(faces.FindKey(i), props)
        out.append(props.Mass())
    return np.array(out)


def _parse_obj_simple(text: str) -> tuple[np.ndarray, np.ndarray]:
    v, f = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            v.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(v, dtype=np.float64).reshape(-1, 3), np.array(f, dtype=np.int64).reshape(-1, 3)


def _mesh_manifold_stats(v: np.ndarray, t: np.ndarray) -> dict:
    u, inv = np.unique(np.round(v, 9), axis=0, return_inverse=True)
    wt = inv.reshape(-1)[t]
    e = np.sort(np.concatenate([wt[:, [0, 1]], wt[:, [1, 2]], wt[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return {
        "n_vertices_raw": int(len(v)),
        "n_vertices_welded": int(len(u)),
        "n_triangles": int(len(t)),
        "edges_boundary": int((cnt == 1).sum()),
        "edges_nonmanifold": int((cnt > 2).sum()),
        "watertight": bool((cnt == 2).all()),
    }


def cmd_fusion_recon() -> None:
    doc = json.loads(subsets.manifest_path("fusion_recon").read_text(encoding="utf-8"))
    root = subsets.SUBSET_ROOT / "fusion_recon"
    res = []
    for k, it in enumerate(doc["items"]):
        stem = it["id"]
        try:
            j = json.loads((root / "json" / f"{stem}.json").read_text(encoding="utf-8"))
            prop = j["properties"]
            shape = occ_utils.read_step(root / "step" / f"{stem}.step")
            lo, hi = occ_utils.bounding_box(shape)
            faces = occ_utils.face_map(shape)
            jb = prop["bounding_box"]
            jlo = np.array([jb["min_point"][c] for c in "xyz"])
            jhi = np.array([jb["max_point"][c] for c in "xyz"])
            v, tri = _parse_obj_simple((root / "obj" / f"{stem}.obj").read_text())
            ents = collections.Counter(e["type"] for e in j["entities"].values())
            seq = collections.Counter(s["type"] for s in j["sequence"])
            ops = collections.Counter(
                e.get("operation") for e in j["entities"].values() if e["type"] == "ExtrudeFeature"
            )
            res.append(
                {
                    "id": stem,
                    "stratum": it["stratum"],
                    "json_face_count": prop.get("face_count"),
                    "step_face_count": faces.Size(),
                    "json_volume": prop.get("volume"),
                    "step_volume_mm3": occ_utils.volume_mm3(shape),
                    "json_diag": float(np.linalg.norm(jhi - jlo)),
                    "step_diag_mm": float(np.linalg.norm(hi - lo)),
                    "obj_diag": float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))),
                    "step_valid": occ_utils.is_valid(shape),
                    "entity_types": dict(ents),
                    "sequence_types": dict(seq),
                    "extrude_operations": dict(ops),
                    "n_timeline": len(j["timeline"]),
                    "surface_types_json": {
                        s["surface_type"]: s["face_count"] for s in prop.get("surface_types", [])
                    },
                    "obj": _mesh_manifold_stats(v, tri),
                }
            )
        except Exception as exc:
            res.append({"id": stem, "error": f"{type(exc).__name__}: {exc}"})
        if k % 25 == 0:
            print("fusion_recon", k + 1, flush=True)
    (AUDIT_DIR / "fusion_recon.json").write_text(json.dumps(res), encoding="utf-8")


def cmd_fusion_seg() -> None:
    doc = json.loads(subsets.manifest_path("fusion_seg").read_text(encoding="utf-8"))
    root = subsets.SUBSET_ROOT / "fusion_seg"
    res = []
    for k, it in enumerate(doc["items"]):
        stem = it["id"]
        try:

            def lines(role: str, stem: str = stem, it: dict = it) -> np.ndarray:
                m = it["members"][role]
                txt = (root / role / Path(m["name"]).name).read_text()
                return np.array(txt.split(), dtype=np.int64)

            shape = occ_utils.read_step(root / "step" / f"{stem}.stp")
            lo, hi = occ_utils.bounding_box(shape)
            faces = occ_utils.face_map(shape)
            v, tri = _parse_obj_simple((root / "mesh_obj" / f"{stem}.obj").read_text())
            seg_b, seg_m, fidx_m = lines("brep_seg"), lines("mesh_seg"), lines("mesh_fidx")
            vlo, vhi = v.min(axis=0), v.max(axis=0)
            ext_ratio = (hi - lo) / np.maximum(vhi - vlo, 1e-12)
            scale = float(np.median(ext_ratio))  # measured; expected 10 (cm -> mm)
            vv = v * 10.0  # mesh coordinates are centimetres in the STEP frame
            offset = float(np.linalg.norm((vv.max(axis=0) + vv.min(axis=0)) / 2 - (hi + lo) / 2))
            tv = vv[tri]
            tri_area = 0.5 * np.linalg.norm(
                np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1
            )
            fa = _face_areas(shape)
            nf = faces.Size()
            area_by_f = np.bincount(fidx_m, weights=tri_area, minlength=nf)[:nf]
            rel = np.abs(area_by_f - fa) / np.maximum(fa, 1e-9)
            # same test with faces sorted by area (order-free): do the areas agree as sets?
            rel_sorted = np.abs(np.sort(area_by_f) - np.sort(fa)) / np.maximum(np.sort(fa), 1e-9)
            d = brep_checks.distances(shape, vv, 100)
            res.append(
                {
                    "id": stem,
                    "official_split": it.get("official_split"),
                    "step_faces": nf,
                    "brep_seg_lines": int(len(seg_b)),
                    "mesh_triangles": int(len(tri)),
                    "mesh_seg_lines": int(len(seg_m)),
                    "mesh_fidx_lines": int(len(fidx_m)),
                    "fidx_max": int(fidx_m.max()),
                    "fidx_distinct": int(len(np.unique(fidx_m))),
                    "labels_brep": np.bincount(seg_b, minlength=8).tolist(),
                    "labels_mesh": np.bincount(seg_m, minlength=8).tolist(),
                    "mesh_label_equals_brep_label_of_fidx": bool(
                        len(seg_b) == nf
                        and np.array_equal(seg_m, seg_b[np.minimum(fidx_m, nf - 1)])
                    ),
                    "mesh_scale_to_step": scale,
                    "mesh_bbox_center_offset_mm_after_x10": offset,
                    "mesh_scale_axis_spread": float(ext_ratio.max() / max(ext_ratio.min(), 1e-12)),
                    "face_area_rel_err_max_in_step_order": float(rel.max()),
                    "face_area_rel_err_max_sorted": float(rel_sorted.max()),
                    "dist_mesh_vertices_to_brep_after_rescale": brep_checks.summarize(d),
                    "step_diag_mm": float(np.linalg.norm(hi - lo)),
                    "mesh_manifold": _mesh_manifold_stats(v, tri),
                    "n_pc_points": int(len(lines("pc_seg"))),
                }
            )
        except Exception as exc:
            res.append({"id": stem, "error": f"{type(exc).__name__}: {exc}"})
        if k % 25 == 0:
            print("fusion_seg", k + 1, flush=True)
    (AUDIT_DIR / "fusion_seg.json").write_text(json.dumps(res), encoding="utf-8")


# ------------------------------------------------------------------ Fit4CAD, Thingi10K, inventory


def cmd_fit4cad() -> None:
    from rsbench.datasets import fit4cad

    res = []
    for split in ("train", "test"):
        for name in fit4cad.list_clouds(split):
            pts = fit4cad.read_points(name, split)
            prims = fit4cad.read_primitives(name, split)
            pidx = fit4cad.read_primitive_points(name, split)
            allidx = np.concatenate(list(pidx.values())) if pidx else np.zeros(0, dtype=np.int64)
            res.append(
                {
                    "name": name,
                    "split": split,
                    "n_points": int(len(pts)),
                    "bbox_extent": (pts.max(axis=0) - pts.min(axis=0)).tolist(),
                    "n_malformed_parametric_lines": fit4cad.count_malformed_primitives(name, split),
                    "n_primitives_parametric": len(prims),
                    "n_primitives_indices": len(pidx),
                    "types": dict(collections.Counter(p["type"] for p in prims)),
                    "param_lengths": {p["type"]: len(p["params"]) for p in prims},
                    "index_min": int(allidx.min()) if len(allidx) else None,
                    "index_max": int(allidx.max()) if len(allidx) else None,
                    "points_in_some_primitive": int(len(np.unique(allidx))),
                    "points_in_several_primitives": int(len(allidx) - len(np.unique(allidx))),
                }
            )
    (AUDIT_DIR / "fit4cad.json").write_text(json.dumps(res), encoding="utf-8")
    print("fit4cad", len(res))


def _n_components(faces: np.ndarray, n_vertices: int) -> int:
    """Connected components of the welded mesh (vertex connectivity), without networkx."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n_vertices, n_vertices))
    n, labels = connected_components(g, directed=False)
    used = np.unique(labels[np.unique(faces)])
    return int(len(used)) if n else 0


def cmd_thingi() -> None:
    import trimesh

    doc = json.loads(subsets.manifest_path("thingi").read_text(encoding="utf-8"))
    root = subsets.SUBSET_ROOT / "thingi" / "mesh"
    res = []
    for k, it in enumerate(doc["items"]):
        p = root / Path(it["members"]["mesh"]["name"]).name
        rec = {
            "id": it["id"],
            "stratum": it["stratum"],
            "ext": p.suffix.lower(),
            "bytes": p.stat().st_size,
        }
        try:
            if p.suffix.lower() == ".stl":
                head = p.read_bytes()[:84]
                n = int.from_bytes(head[80:84], "little")
                rec["stl_binary"] = bool(84 + 50 * n == p.stat().st_size)
            if p.suffix.lower() == ".obj":  # trimesh's OBJ loader needs PIL, which is not installed
                ov, of = _parse_obj_simple(p.read_text(errors="replace"))
                m = trimesh.Trimesh(ov, of, process=False)
            else:
                m = trimesh.load(p, force="mesh", process=False)
            raw_f = len(m.faces)
            m2 = trimesh.Trimesh(m.vertices, m.faces, process=True)
            rec.update(
                {
                    "n_faces_raw": int(raw_f),
                    "n_vertices_welded": int(len(m2.vertices)),
                    "watertight": bool(m2.is_watertight),
                    "winding_consistent": bool(m2.is_winding_consistent),
                    "euler_number": int(m2.euler_number),
                    "bodies": _n_components(m2.faces, len(m2.vertices)),
                    "bbox_diag": float(np.linalg.norm(m2.bounds[1] - m2.bounds[0])),
                    "volume": float(m2.volume) if m2.is_watertight else None,
                }
            )
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        res.append(rec)
        if k % 25 == 0:
            print("thingi", k + 1, flush=True)
    (AUDIT_DIR / "thingi.json").write_text(json.dumps(res), encoding="utf-8")


def cmd_inventory() -> None:
    from rsbench.datasets import FUSION_DIR, fusion, thingi

    inv: dict = {}
    for zp in sorted(FUSION_DIR.glob("*.zip")) + sorted(SIMJEB_DIR.glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            ext: dict[str, list[int]] = {}
            for i in z.infolist():
                if i.is_dir():
                    continue
                e = Path(i.filename).suffix.lower() or "(none)"
                ext.setdefault(e, [0, 0])
                ext[e][0] += 1
                ext[e][1] += i.file_size
            inv[zp.name] = {"files_by_ext": {e: {"n": v[0], "bytes": v[1]} for e, v in ext.items()}}
    for kind in abc.KINDS:
        idx = abc.load_index(kind)
        inv[abc.KINDS[kind][0]] = {
            "n_models": len(idx),
            "bytes_uncompressed": sum(e["size"] for e in idx.values()),
        }
    mem = thingi.load_members()
    ext_c: dict[str, list[int]] = {}
    for m in mem:
        e = Path(m["name"]).suffix.lower()
        ext_c.setdefault(e, [0, 0])
        ext_c[e][0] += 1
        ext_c[e][1] += m["size"]
    inv["Thingi10K.tar.gz"] = {
        "files_by_ext": {e: {"n": v[0], "bytes": v[1]} for e, v in ext_c.items()}
    }
    seg = fusion.seg_inventory()
    with zipfile.ZipFile(fusion.SEG_EXT_ZIP) as z:
        ext_stems = {
            Path(i.filename).stem for i in z.infolist() if i.filename.endswith((".stp", ".seg"))
        }
    inv["fusion_seg_vs_extended"] = {
        "seg_parts": len(seg),
        "extended_stems": len(ext_stems),
        "common": len(set(seg) & ext_stems),
    }
    recon = fusion.recon_inventory()
    inv["fusion_recon_designs"] = len(recon)
    (AUDIT_DIR / "inventory.json").write_text(json.dumps(inv, indent=1), encoding="utf-8")
    print("inventory written")


# ------------------------------------------------------------------ summary


def _q(a, qs=(0, 0.5, 0.95, 1.0)) -> list[float]:
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], dtype=float)
    return [float(np.quantile(a, q)) for q in qs] if len(a) else []


def _load(name: str):
    p = AUDIT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def summarize_simjeb() -> dict:
    models: dict[str, dict] = {}
    for h in (0, 1):
        d = _load(f"simjeb_nodes_{h}.json")
        if d:
            models.update(d["models"])
    ok = {k: v for k, v in models.items() if "error" not in v}
    out: dict = {
        "n_models_checked": len(models),
        "n_errors": len(models) - len(ok),
        "max_coord_diff_quantiles_min_med_p95_max": _q([v["max_coord_diff"] for v in ok.values()]),
        "models_with_diff_gt_1e-3": [k for k, v in ok.items() if v["max_coord_diff"] > 1e-3],
        "models_ids_not_contiguous": [k for k, v in ok.items() if not v["ids_contiguous_1_n"]],
        "all_surface_nodes_are_first_rows": all(v["surf_nodes_are_first_ids"] for v in ok.values()),
        "n_obj_vertices_equals_n_surf_nodes_all": all(
            v["n_obj_vertices"] == v["n_surf_nodes"] for v in ok.values()
        ),
        "obj_faces_use_only_surface_nodes_all": all(
            v["obj_faces_use_only_surf_nodes"] for v in ok.values()
        ),
        "obj_unreferenced_vertices_total": sum(v["obj_unreferenced_vertices"] for v in ok.values()),
        "surf_flag_values": sorted({k for v in ok.values() for k in v["surf_counts"]}),
        "max_abs_u_mm_min_med_p95_max": {
            c: _q([v[f"max_u_{c}"] for v in ok.values()]) for c in simjeb.CASES
        },
        "max_abs_u_vs_csv_magdisp_column_max_diff": max(
            v[f"max_u_{c}_vs_csv_mag"] for v in ok.values() for c in simjeb.CASES
        ),
        "max_stress_n_per_mm2_min_med_p95_max": {
            c: _q([v[f"max_stress_{c}"] for v in ok.values()]) for c in simjeb.CASES
        },
        "n_surface_nodes_min_med_max": _q([v["n_surf_nodes"] for v in ok.values()], (0, 0.5, 1.0)),
    }
    fem: dict[str, dict] = {}
    for h in (0, 1):
        d = _load(f"simjeb_fem_{h}.json")
        if d:
            fem.update(d)
    if fem:

        def sig(d: dict):
            return (
                d["subcases"],
                tuple((f[0], *f[2:]) for f in d["forces"]),
                tuple((f[0], *f[2:]) for f in d["moments"]),
                tuple(tuple(m) for m in d["mat1"]),
                d["n_spc"],
                d["n_rbe2"],
            )

        groups = collections.Counter(sig(d) for d in fem.values())
        common = groups.most_common(1)[0]
        out["fem"] = {
            "n_decks": len(fem),
            "n_decks_with_common_loadcase_signature": common[1],
            "empty_or_unparsed_decks": [k for k, d in fem.items() if d["subcases"] == 0],
            "common_signature": {
                "subcases": common[0][0],
                "forces_sid_cid_scale_fx_fy_fz": [list(f) for f in common[0][1]],
                "moments_sid_cid_scale_mx_my_mz": [list(f) for f in common[0][2]],
                "mat1_id_E_G_nu_rho": [list(m) for m in common[0][3]],
                "n_spc": common[0][4],
                "n_rbe2": common[0][5],
            },
        }
    g = _load("simjeb_geom.json")
    if g:
        out["geometry_subset"] = {
            "n_models": len(g),
            "obj_vertex_to_brep_max_mm_quantiles": _q(
                [x["dist_obj_vertices_to_brep_mm"]["max"] for x in g]
            ),
            "obj_vertex_to_brep_p95_mm_quantiles": _q(
                [x["dist_obj_vertices_to_brep_mm"]["p95"] for x in g]
            ),
            "obj_centroid_to_brep_max_mm_quantiles": _q(
                [x["dist_obj_centroids_to_brep_mm"]["max"] for x in g]
            ),
            "obj_centroid_to_brep_median_mm_quantiles": _q(
                [x["dist_obj_centroids_to_brep_mm"]["median"] for x in g]
            ),
            "step_invalid": [x["id"] for x in g if not x["step_valid"]],
        }
    return out


def summarize_abc() -> dict | None:
    r = []
    for p in sorted(AUDIT_DIR.glob("abc_models_*.json")):
        r += json.loads(p.read_text(encoding="utf-8"))
    if not r:
        return None
    ok = [x for x in r if "error" not in x]
    deep = [x for x in ok if "dist_vertices_to_brep_mm" in x]
    feats = [x["feat"] for x in ok if "n_surfaces" in x.get("feat", {})]
    stypes: collections.Counter = collections.Counter()
    for x in ok:
        stypes.update(x["step"]["surface_types"])
    ftypes: collections.Counter = collections.Counter()
    for f in feats:
        ftypes.update(f["surface_types"])
    ofs_types: collections.Counter = collections.Counter()
    for x in ok:
        ofs_types.update(x.get("ofs", {}).get("feature_types", {}))
    return {
        "n_models": len(r),
        "n_errors": len(r) - len(ok),
        "errors": [x for x in r if "error" in x][:5],
        "stl_binary_fraction": float(np.mean([x["stl"]["binary"] for x in ok])),
        "stl_watertight_fraction": float(np.mean([x["stl"]["watertight"] for x in ok])),
        "stl_nonmanifold_edge_models": int(sum(x["stl"]["edges_nonmanifold"] > 0 for x in ok)),
        "stl_boundary_edge_models": int(sum(x["stl"]["edges_boundary"] > 0 for x in ok)),
        "stl_degenerate_triangle_models": int(
            sum(x["stl"]["n_degenerate_triangles"] > 0 for x in ok)
        ),
        "step_units_declared": dict(collections.Counter(x["step_units_declared"] for x in ok)),
        "step_valid_fraction": float(np.mean([x["step"]["valid"] for x in ok])),
        "step_faces_quantiles": _q([x["step"]["n_faces"] for x in ok]),
        "step_surface_type_totals": dict(stypes),
        "diag_ratio_stl_over_step_quantiles": _q([x["diag_ratio_stl_over_step"] for x in ok]),
        "stl_volume_over_step_volume_quantiles": _q(
            [x["stl_signed_volume_over_step_volume"] for x in ok]
        ),
        "n_deep": len(deep),
        "vertex_to_brep_max_mm_quantiles": _q([x["dist_vertices_to_brep_mm"]["max"] for x in deep]),
        "vertex_to_brep_p95_mm_quantiles": _q([x["dist_vertices_to_brep_mm"]["p95"] for x in deep]),
        "vertex_to_brep_max_rel_diag_quantiles": _q(
            [x["dist_vertices_rel_diag_max"] for x in deep]
        ),
        "centroid_to_brep_max_mm_quantiles": _q(
            [x["dist_centroids_to_brep_mm"]["max"] for x in deep]
        ),
        "feat_n_parsed": len(feats),
        "feat_n_failed_or_skipped": len(ok) - len(feats),
        "feat_surface_type_totals": dict(ftypes),
        "feat_curve_type_totals": dict(
            sum((collections.Counter(f["curve_types"]) for f in feats), collections.Counter())
        ),
        "feat_surfaces_equal_step_faces_fraction": float(
            np.mean([f["surfaces_equal_step_faces"] for f in feats])
        )
        if feats
        else None,
        "feat_type_hist_equal_step_fraction": float(
            np.mean([f["type_hist_equal_step"] for f in feats])
        )
        if feats
        else None,
        "feat_face_indices_fit_stl2_fraction": float(
            np.mean([f["face_indices_fit_stl2"] for f in feats])
        )
        if feats
        else None,
        "feat_labelled_faces_over_stl_triangles_quantiles": _q(
            [f["labelled_faces_over_stl_triangles"] for f in feats]
        ),
        "feat_max_vert_index_over_stl_vertices_quantiles": _q(
            [f["max_vert_index_over_stl_welded_vertices"] for f in feats]
        ),
        "feat_labelled_faces_equal_stl_triangles_n": int(
            sum(f["labelled_faces_over_stl_triangles"] == 1.0 for f in feats)
        ),
        "ofs_feature_type_totals": dict(ofs_types.most_common(15)),
    }


def summarize_fusion() -> dict:
    out: dict = {}
    r = _load("fusion_recon.json")
    if r:
        ok = [x for x in r if "error" not in x]
        out["recon"] = {
            "n": len(r),
            "n_errors": len(r) - len(ok),
            "errors": [x for x in r if "error" in x][:3],
            "step_valid_fraction": float(np.mean([x["step_valid"] for x in ok])),
            "face_count_json_equals_step_fraction": float(
                np.mean([x["json_face_count"] == x["step_face_count"] for x in ok])
            ),
            "step_volume_mm3_over_json_volume_quantiles": _q(
                [x["step_volume_mm3"] / x["json_volume"] for x in ok if x["json_volume"]]
            ),
            "step_diag_over_json_diag_quantiles": _q(
                [x["step_diag_mm"] / x["json_diag"] for x in ok]
            ),
            "obj_diag_over_step_diag_quantiles": _q(
                [x["obj_diag"] / x["step_diag_mm"] for x in ok]
            ),
            "obj_watertight_fraction": float(np.mean([x["obj"]["watertight"] for x in ok])),
            "obj_nonmanifold_models": int(sum(x["obj"]["edges_nonmanifold"] > 0 for x in ok)),
            "obj_vertices_raw_over_welded_quantiles": _q(
                [x["obj"]["n_vertices_raw"] / x["obj"]["n_vertices_welded"] for x in ok]
            ),
            "entity_type_totals": dict(
                sum((collections.Counter(x["entity_types"]) for x in ok), collections.Counter())
            ),
            "extrude_operation_totals": dict(
                sum(
                    (collections.Counter(x["extrude_operations"]) for x in ok),
                    collections.Counter(),
                )
            ),
            "n_faces_quantiles": _q([x["step_face_count"] for x in ok]),
            "surface_type_totals": dict(
                sum(
                    (collections.Counter(x["surface_types_json"]) for x in ok),
                    collections.Counter(),
                )
            ),
        }
    r = _load("fusion_seg.json")
    if r:
        ok = [x for x in r if "error" not in x]
        out["seg"] = {
            "n": len(r),
            "n_errors": len(r) - len(ok),
            "errors": [x for x in r if "error" in x][:3],
            "brep_seg_lines_equal_step_faces_fraction": float(
                np.mean([x["brep_seg_lines"] == x["step_faces"] for x in ok])
            ),
            "mesh_seg_lines_equal_triangles_fraction": float(
                np.mean([x["mesh_seg_lines"] == x["mesh_triangles"] for x in ok])
            ),
            "mesh_label_equals_brep_label_of_fidx_fraction": float(
                np.mean([x["mesh_label_equals_brep_label_of_fidx"] for x in ok])
            ),
            "fidx_max_lt_step_faces_fraction": float(
                np.mean([x["fidx_max"] < x["step_faces"] for x in ok])
            ),
            "mesh_scale_to_step_quantiles": _q([x["mesh_scale_to_step"] for x in ok]),
            "mesh_bbox_center_offset_mm_quantiles": _q(
                [x["mesh_bbox_center_offset_mm_after_x10"] for x in ok]
            ),
            "mesh_scale_axis_spread_quantiles": _q([x["mesh_scale_axis_spread"] for x in ok]),
            "face_area_rel_err_max_step_order_quantiles": _q(
                [x["face_area_rel_err_max_in_step_order"] for x in ok]
            ),
            "face_area_rel_err_max_sorted_quantiles": _q(
                [x["face_area_rel_err_max_sorted"] for x in ok]
            ),
            "frac_step_order_area_err_lt_5pct": float(
                np.mean([x["face_area_rel_err_max_in_step_order"] < 0.05 for x in ok])
            ),
            "mesh_vertex_to_brep_max_mm_quantiles": _q(
                [x["dist_mesh_vertices_to_brep_after_rescale"].get("max") for x in ok]
            ),
            "label_totals_brep": np.sum([x["labels_brep"] for x in ok], axis=0).tolist(),
            "mesh_watertight_fraction": float(
                np.mean([x["mesh_manifold"]["watertight"] for x in ok])
            ),
            "n_faces_quantiles": _q([x["step_faces"] for x in ok]),
        }
    return out


def summarize_other() -> dict:
    out: dict = {}
    f = _load("fit4cad.json")
    if f:
        types: collections.Counter = collections.Counter()
        for x in f:
            types.update(x["types"])
        out["fit4cad"] = {
            "n_clouds": len(f),
            "split_counts": dict(collections.Counter(x["split"] for x in f)),
            "n_points_quantiles": _q([x["n_points"] for x in f]),
            "primitive_type_totals": dict(types),
            "primitives_per_cloud_quantiles": _q([x["n_primitives_indices"] for x in f]),
            "param_lengths": {
                t: n for t, n in {t: v for x in f for t, v in x["param_lengths"].items()}.items()
            },
            "bbox_max_extent_quantiles": _q([max(x["bbox_extent"]) for x in f]),
            "index_base": sorted({x["index_min"] for x in f if x["index_min"] is not None}),
            "mean_fraction_points_in_no_primitive": float(
                np.mean([1 - x["points_in_some_primitive"] / x["n_points"] for x in f])
            ),
            "clouds_with_parametric_count_mismatch": [
                x["name"] for x in f if x["n_primitives_parametric"] != x["n_primitives_indices"]
            ],
            "malformed_parametric_lines": int(sum(x["n_malformed_parametric_lines"] for x in f)),
        }
    t = _load("thingi.json")
    if t:
        ok = [x for x in t if "error" not in x]
        out["thingi"] = {
            "n": len(t),
            "n_errors": len(t) - len(ok),
            "errors": [x for x in t if "error" in x][:3],
            "ext_counts": dict(collections.Counter(x["ext"] for x in t)),
            "stl_binary_fraction": float(
                np.mean([x["stl_binary"] for x in ok if "stl_binary" in x])
            ),
            "watertight_fraction": float(np.mean([x["watertight"] for x in ok])),
            "winding_consistent_fraction": float(np.mean([x["winding_consistent"] for x in ok])),
            "multi_body_fraction": float(
                np.mean([x["bodies"] > 1 for x in ok if x["bodies"] is not None])
            ),
            "faces_quantiles": _q([x["n_faces_raw"] for x in ok]),
            "bbox_diag_quantiles": _q([x["bbox_diag"] for x in ok]),
        }
    return out


def cmd_summary() -> None:
    inv = _load("inventory.json") or {}
    doc = {
        "purpose": "E1 dataset audit (docs/research/12 section 8); generated by audit_datasets.py",
        "inventory": inv,
        "simjeb": summarize_simjeb(),
        "abc": summarize_abc(),
        "fusion360": summarize_fusion(),
        **summarize_other(),
        "subset_manifests": {
            n: {
                k: v
                for k, v in json.loads(subsets.manifest_path(n).read_text(encoding="utf-8")).items()
                if k in ("n_candidates", "n_items", "split_counts", "total_extracted_bytes")
            }
            for n in subsets.SELECTORS
            if subsets.manifest_path(n).is_file()
        },
    }
    from rsbench.manifest import write_manifest

    write_manifest(MANIFEST_ROOT / "dataset_audit.json", doc)
    print("wrote", MANIFEST_ROOT / "dataset_audit.json")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "simjeb-nodes":
        cmd_simjeb_nodes(int(args[0]))
    elif cmd == "summary":
        cmd_summary()
    elif cmd == "simjeb-geom":
        cmd_simjeb_geom()
    elif cmd == "fusion-recon":
        cmd_fusion_recon()
    elif cmd == "fusion-seg":
        cmd_fusion_seg()
    elif cmd == "fit4cad":
        cmd_fit4cad()
    elif cmd == "thingi":
        cmd_thingi()
    elif cmd == "inventory":
        cmd_inventory()
    elif cmd == "abc":
        cmd_abc(int(args[0]), int(args[1])) if args else cmd_abc()
    elif cmd == "simjeb-fem":
        cmd_simjeb_fem(int(args[0]))
    else:
        print(f"unknown command {cmd}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
