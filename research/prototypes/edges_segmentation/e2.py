"""E2 driver: per-part evaluation of edge classifiers over tessellation settings."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_BENCH = Path(__file__).resolve().parents[3] / "benchmarks"
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

from rsbench import occ_utils as ou  # noqa: E402

from . import catalogue as cat  # noqa: E402
from . import classifiers as cl  # noqa: E402
from . import evaluation as ev  # noqa: E402
from .gt_edges import edge_ground_truth  # noqa: E402
from .meshgraph import build_edge_table  # noqa: E402

SMI_MAX_TRIANGLES = 150_000
SMI_GRID = [0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6]
THR_GRID = [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60]
MERIT_GRID = np.geomspace(1e-3, 1.0, 50)


def spec_name(spec: dict) -> str:
    kind = spec["kind"]
    if kind == "thr":
        return f"thr_{spec['deg']:g}"
    if kind == "smi":
        t = spec["thr"]
        return f"smi_h{spec['h']}_" + ("merit" if t == "merit" else f"{t:g}")
    items = ",".join(f"{k}={v:g}" for k, v in sorted(spec.get("params", {}).items()))
    return f"ta[{items}]"


def _labels(spec: dict, table, smi_cache: dict, adj_cache: dict):
    kind = spec["kind"]
    if kind == "thr":
        return cl.classify_threshold(table, spec["deg"])
    if kind == "ta":
        return cl.classify_ta(table, cl.TAParams(**spec.get("params", {})))
    h = spec["h"]
    if h not in smi_cache:
        smi_cache[h] = (
            cl.smi_vertices(table, h) if len(table.triangles) <= SMI_MAX_TRIANGLES else None
        )
    smi = smi_cache[h]
    if smi is None:
        return None
    thr = spec["thr"]
    if thr == "merit":
        if "adj" not in adj_cache:
            adj_cache["adj"] = cl.vertex_adjacency(table)
        thr = cl.merit_threshold(smi, adj_cache["adj"], MERIT_GRID)
    return cl.classify_smi(table, smi, thr)


def mesh_record(
    part, st: cat.Setting, specs: list[dict], detail: bool, target_deg: float | None = None
) -> dict:
    mesh = ou.tessellate(part.shape, st.linear_mm, st.angular_rad, relative=st.relative)
    table = build_edge_table(mesh.vertices, mesh.triangles)
    gt = edge_ground_truth(part, mesh, table)
    cls = gt["cls"]
    alpha_deg = np.degrees(table.alpha)
    interior_curved = (cls == 0) & (alpha_deg > 0.25)
    tang = cls == 2
    rec = {
        "n_triangles": int(len(mesh.triangles)),
        "n_edges": int(table.n_edges),
        "gt_counts": np.bincount(cls[cls >= 0], minlength=3).tolist(),
        "interior_alpha_p99_deg": float(np.percentile(alpha_deg[interior_curved], 99))
        if interior_curved.any()
        else None,
        "interior_alpha_median_deg": float(np.median(alpha_deg[interior_curved]))
        if interior_curved.any()
        else None,
        "tangent_alpha_median_deg": float(np.median(alpha_deg[tang])) if tang.any() else None,
        "configs": {},
    }
    smi_cache: dict = {}
    adj_cache: dict = {}
    for spec in specs:
        lab = _labels(spec, table, smi_cache, adj_cache)
        if lab is None:
            continue
        entry = {"conf": ev.confusion(cls, lab).tolist()}
        if detail:
            entry["facets"] = {
                k: v.tolist()
                for k, v in ev.binned_conf(cls, lab, gt["facets_across"], ev.FACET_BINS).items()
            }
            entry["aspect"] = {
                k: v.tolist()
                for k, v in ev.binned_conf(cls, lab, table.aspect, ev.ASPECT_BINS).items()
            }
            entry["dihedral"] = {
                k: v.tolist()
                for k, v in ev.binned_conf(cls, lab, gt["dihedral_deg"], ev.DIHEDRAL_BINS).items()
            }
        if target_deg is not None:
            sel = (cls == 1) & (np.abs(gt["dihedral_deg"] - target_deg) < 0.05)
            entry["kink"] = np.bincount(lab[sel], minlength=3).tolist()
        rec["configs"][spec_name(spec)] = entry
    return rec


def part_task(args) -> dict:
    """Worker: all settings of one part. ``args`` = (rec, setting names, specs, detail)."""
    rec, setting_names, specs, detail = args
    if rec.get("kind"):
        part = cat.build_shallow(rec)
    else:
        part = cat.build_part(rec["family"], rec["index"])
    out = {"part_id": rec["part_id"], "family": rec["family"], "split": rec["split"], "meshes": {}}
    out["errors"] = {}
    for name in setting_names:
        try:
            out["meshes"][name] = mesh_record(
                part, cat.SETTING_BY_NAME[name], specs, detail, rec.get("phi")
            )
        except RuntimeError as exc:  # kernel could not triangulate this face at this setting
            out["errors"][name] = str(exc)
    return out
