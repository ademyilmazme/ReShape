"""Deterministic benchmark subsets: selection rules (pure) and builders (extract + manifest).

Selection depends only on identifiers and on cheap archive metadata (sizes, counts), never on
any benchmark result. Within a stratum, items are ranked by ``stable_fraction`` of their key,
so the choice is independent of listing order and reproducible on any machine.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from rsbench.manifest import (
    DATA_ROOT,
    MANIFEST_ROOT,
    environment_record,
    sha256_file,
    split_of,
    stable_fraction,
)

from . import FIT4CAD_DIR, SIMJEB_DIR, abc, fit4cad, fusion, simjeb, thingi
from .archives import sevenzip_extract, write_verified

SUBSET_ROOT = DATA_ROOT / "subsets"
SALT = "reshape-subset-v1"
DIRS = {
    "abc": "abc",
    "fusion_recon": "fusion_recon",
    "fusion_seg": "fusion_seg",
    "simjeb": "simjeb",
    "thingi": "thingi",
}


def dataset_key(name: str) -> str:
    """Key prefix used for split hashing (the selector's dataset tag)."""
    return name


def manifest_path(dataset: str) -> Path:
    return MANIFEST_ROOT / f"subset_{dataset}.json"


# ----------------------------------------------------------------- generic selection


def rank_key(dataset: str, key: str) -> float:
    return stable_fraction(f"{dataset}:{key}", SALT)


def stratified_pick(
    dataset: str, items: Iterable[tuple[str, str]], quotas: dict[str, int]
) -> list[tuple[str, str]]:
    """Pick ``quotas[s]`` items of each stratum ``s`` with the smallest hash rank.

    ``items`` are (key, stratum). Returns (key, stratum) sorted by key. If a stratum has fewer
    items than its quota, all of them are taken.
    """
    by: dict[str, list[str]] = {}
    for key, stratum in items:
        by.setdefault(stratum, []).append(key)
    chosen: list[tuple[str, str]] = []
    for stratum, n in quotas.items():
        keys = sorted(by.get(stratum, []), key=lambda k: (rank_key(dataset, k), k))
        chosen += [(k, stratum) for k in keys[:n]]
    return sorted(chosen)


def bin_label(value: float, edges: Sequence[float], labels: Sequence[str]) -> str:
    """Label of the half-open bin [edges[i-1], edges[i]) containing ``value``."""
    for edge, label in zip(edges, labels, strict=False):
        if value < edge:
            return label
    return labels[len(edges)]


def rank_terciles(values: dict[str, float]) -> dict[str, str]:
    """Split keys into three equal-count strata by value (ties broken by key)."""
    order = sorted(values, key=lambda k: (values[k], k))
    n = len(order)
    return {k: ("small", "medium", "large")[min(2, 3 * i // n)] for i, k in enumerate(order)}


def _record(dataset: str, key: str, stratum: str, members: dict[str, Any], **extra) -> dict:
    return {
        "id": key,
        "stratum": stratum,
        "split": split_of(f"{dataset}:{key}"),
        "members": members,
        **extra,
    }


# ----------------------------------------------------------------- ABC

ABC_TRI_EDGES = (2_000, 10_000, 50_000, 200_000)
ABC_TRI_LABELS = ("t0_lt2k", "t1_2k_10k", "t2_10k_50k", "t3_50k_200k", "t4_ge200k")
ABC_PER_STRATUM = 60
ABC_MAX_STEP_BYTES = 30_000_000
ABC_MAX_TRIANGLES = 1_000_000


def stl_triangles(size_bytes: int) -> int:
    """Triangle count of a binary STL from its size (80-byte header, 4-byte count, 50 B/tri)."""
    return (size_bytes - 84) // 50


def select_abc(index: dict[str, dict[str, dict]] | None = None) -> dict:
    index = index or {k: abc.load_index(k) for k in abc.KINDS}
    cands = []
    for key, e in index["step"].items():
        if key not in index["stl2"] or key not in index["feat"]:
            continue
        ntri = stl_triangles(index["stl2"][key]["size"])
        if e["size"] > ABC_MAX_STEP_BYTES or ntri > ABC_MAX_TRIANGLES or ntri < 4:
            continue
        cands.append((key, bin_label(ntri, ABC_TRI_EDGES, ABC_TRI_LABELS)))
    quotas = dict.fromkeys(ABC_TRI_LABELS, ABC_PER_STRATUM)
    items = []
    for key, stratum in stratified_pick("abc", cands, quotas):
        members = {
            role: {
                "name": index[role][key]["path"].replace("\\", "/"),
                "size": index[role][key]["size"],
            }
            for role in abc.KINDS
            if key in index[role]
        }
        items.append(
            _record(
                "abc",
                key,
                stratum,
                members,
                stl_triangles=stl_triangles(index["stl2"][key]["size"]),
            )
        )
    return {
        "dataset": "abc_chunk0000",
        "rule": (
            "candidates: models present in step, stl2 and feat archives, STEP <= 30 MB and "
            "stl2 <= 1e6 triangles (triangles from binary STL size); strata by stl2 triangle "
            "count (<2k, 2k-10k, 10k-50k, 50k-200k, >=200k); 60 per stratum with the smallest "
            "stable_fraction('abc:<key>', 'reshape-subset-v1'); ofs added where present"
        ),
        "n_candidates": len(cands),
        "items": items,
    }


# ----------------------------------------------------------------- Fusion 360 reconstruction

FUSION_RECON_N = 150


def select_fusion_recon(inv: dict | None = None) -> dict:
    inv = inv or fusion.recon_inventory()
    complete = {k: v for k, v in inv.items() if all(r in v for r in ("json", "step", "obj"))}
    terc = rank_terciles({k: v["step"][1] for k, v in complete.items()})
    quotas = {"small": 50, "medium": 50, "large": 50}
    items = []
    for key, stratum in stratified_pick("fusion_recon", terc.items(), quotas):
        members = {
            r: {"name": complete[key][r][0], "size": complete[key][r][1]}
            for r in ("json", "step", "obj", "smt")
            if r in complete[key]
        }
        items.append(_record("fusion_recon", key, stratum, members))
    return {
        "dataset": "fusion360_reconstruction_r1.0.1",
        "rule": (
            "candidates: final designs with json, step and obj; strata = terciles of STEP file "
            "size; 50 per stratum by smallest stable_fraction"
        ),
        "n_candidates": len(complete),
        "items": items,
    }


# ----------------------------------------------------------------- Fusion 360 segmentation

SEG_ROLES_EXTRACT = (
    "step",
    "brep_seg",
    "timeline",
    "mesh_obj",
    "mesh_seg",
    "mesh_fidx",
    "pc_xyz",
    "pc_seg",
    "pc_fidx",
)


def select_fusion_seg(inv: dict | None = None, official: dict[str, str] | None = None) -> dict:
    inv = inv or fusion.seg_inventory()
    complete = {k: v for k, v in inv.items() if all(r in v for r in SEG_ROLES_EXTRACT)}
    terc = rank_terciles({k: v["step"][1] for k, v in complete.items()})
    quotas = {"small": 50, "medium": 50, "large": 50}
    items = []
    for key, stratum in stratified_pick("fusion_seg", terc.items(), quotas):
        members = {
            r: {"name": complete[key][r][0], "size": complete[key][r][1]} for r in SEG_ROLES_EXTRACT
        }
        extra = {"official_split": official.get(key)} if official else {}
        items.append(_record("fusion_seg", key, stratum, members, **extra))
    return {
        "dataset": "fusion360_segmentation_s2.0.1",
        "rule": (
            "candidates: parts with all of step, brep seg, timeline, mesh (obj, seg, fidx) and "
            "point cloud (xyz, seg, fidx); strata = terciles of STEP size; 50 per stratum by "
            "smallest stable_fraction; official train/test recorded as official_split"
        ),
        "n_candidates": len(complete),
        "items": items,
    }


def fusion_official_split() -> dict[str, str]:
    with zipfile.ZipFile(fusion.SEG_ZIP) as z:
        tt = json.loads(z.read("s2.0.1/train_test.json"))
    return {k: name for name, keys in tt.items() for k in keys}


# ----------------------------------------------------------------- SimJEB

SIMJEB_QUOTAS = {"flat": 15, "block": 10, "beam": 5, "butterfly": 5, "arch": 4, "other": 1}


def simjeb_metadata(root: Path = SIMJEB_DIR) -> list[dict]:
    with open(root / "all_bracket_metadata.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def select_simjeb(meta: list[dict] | None = None) -> dict:
    meta = meta or simjeb_metadata()
    cands = [(m["id"], m["category"]) for m in meta]
    by_id = {m["id"]: m for m in meta}
    items = []
    for key, stratum in stratified_pick("simjeb", cands, SIMJEB_QUOTAS):
        members = {
            "step": f"{key}.stp",
            "obj": f"{key}.obj",
            "vtk": f"{key}.vtk",
            "fem": f"{key}.fem",
            "csv": f"{key}field.csv",
        }
        items.append(
            _record(
                "simjeb",
                key,
                stratum,
                {r: {"name": n} for r, n in members.items()},
                num_vertices=int(by_id[key]["num_vertices"]),
                official_test_split_0=by_id[key]["test_split_0"] == "True",
            )
        )
    return {
        "dataset": "simjeb",
        "rule": (
            "candidates: all 381 models; strata = metadata category (flat 15, block 10, beam 5, "
            "butterfly 5, arch 4, other 1 = 40, roughly proportional to category frequency); "
            "smallest stable_fraction within the stratum"
        ),
        "n_candidates": len(cands),
        "items": items,
    }


# ----------------------------------------------------------------- Thingi10K

THINGI_EDGES = (100_000, 1_000_000, 10_000_000)
THINGI_LABELS = ("s0_lt100k", "s1_100k_1M", "s2_1M_10M", "s3_10M_60M")
THINGI_MAX_BYTES = 60_000_000


def select_thingi(members: list[dict] | None = None) -> dict:
    members = members or thingi.load_members()
    by_name = {thingi.file_id(m["name"]): m for m in members}
    cands = []
    for fid, m in by_name.items():
        if m["size"] > THINGI_MAX_BYTES or m["size"] < 200:
            continue
        if m["name"].lower().endswith(".stl"):
            cands.append((fid, bin_label(m["size"], THINGI_EDGES, THINGI_LABELS)))
        else:
            cands.append((fid, "nonstl"))
    quotas = {**dict.fromkeys(THINGI_LABELS, 35), "nonstl": 10}
    items = []
    for key, stratum in stratified_pick("thingi", cands, quotas):
        m = by_name[key]
        items.append(
            _record("thingi", key, stratum, {"mesh": {"name": m["name"], "size": m["size"]}})
        )
    return {
        "dataset": "thingi10k",
        "rule": (
            "candidates: files 200 B - 60 MB; strata: STL by size (<100 kB, 100 kB-1 MB, 1-10 MB, "
            "10-60 MB; 35 each) and all non-STL formats (OBJ, OFF, PLY; 10); smallest "
            "stable_fraction within the stratum"
        ),
        "n_candidates": len(cands),
        "items": items,
    }


# ----------------------------------------------------------------- Fit4CAD (manifest only)


def select_fit4cad() -> dict:
    items = []
    for official in ("train", "test"):
        for name in fit4cad.list_clouds(official):
            key = f"{official}/{name}"
            files = {
                kind or "points": f"{name}{'_' + kind if kind else ''}.txt"
                for kind in ("", "implicit", "parametric", "primitives")
            }
            items.append(
                _record(
                    "fit4cad",
                    key,
                    official,
                    {r: {"name": n} for r, n in files.items()},
                    official_split=official,
                )
            )
    return {
        "dataset": "fit4cad",
        "rule": "all 225 point clouds (190 train, 35 test as shipped); no extraction needed",
        "n_candidates": len(items),
        "items": items,
    }


SELECTORS: dict[str, Callable[[], dict]] = {
    "abc": select_abc,
    "fusion_recon": select_fusion_recon,
    "fusion_seg": lambda: select_fusion_seg(official=fusion_official_split()),
    "simjeb": select_simjeb,
    "thingi": select_thingi,
    "fit4cad": select_fit4cad,
}


# ----------------------------------------------------------------- builders


def _dest(dataset: str, role: str) -> Path:
    return SUBSET_ROOT / dataset / role


def _previous_hashes(dataset: str) -> dict[str, str]:
    p = manifest_path(dataset)
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text(encoding="utf-8"))
    return {
        f"{it['id']}|{role}": m["sha256"]
        for it in doc.get("items", [])
        for role, m in it["members"].items()
        if "sha256" in m
    }


def _file_ok(path: Path, size: int | None) -> bool:
    return path.is_file() and (size is None or path.stat().st_size == size)


def _finish(dataset: str, sel: dict, path_of: Callable[[dict, str], Path]) -> dict:
    """Hash extracted files (reusing recorded hashes when the file is unchanged) and write JSON."""
    prev = _previous_hashes(dataset)
    total = 0
    for it in sel["items"]:
        for role, m in it["members"].items():
            p = path_of(it, role)
            m["size"] = p.stat().st_size
            m["sha256"] = sha256_file(p)
            if prev.get(f"{it['id']}|{role}") not in (None, m["sha256"]):
                raise RuntimeError(f"hash changed for {p}")
            total += m["size"]
    sel["layout"] = f"data/benchmarks/subsets/{DIRS[dataset]}/<role>/<basename of member name>"
    sel["total_extracted_bytes"] = total
    sel["split_counts"] = {
        s: sum(1 for i in sel["items"] if i["split"] == s) for s in ("dev", "val", "test")
    }
    sel["n_items"] = len(sel["items"])
    return sel


def _name(m: dict) -> str:
    return Path(m["name"].replace("\\", "/")).name


def build_abc(sel: dict) -> dict:
    for role, (archive, _) in abc.KINDS.items():
        todo = [
            it["members"][role]["name"].replace("/", "\\")
            for it in sel["items"]
            if role in it["members"]
            and not _file_ok(
                _dest("abc", role) / _name(it["members"][role]), it["members"][role]["size"]
            )
        ]
        if todo:
            print(f"abc: extracting {len(todo)} {role} members from {archive}", flush=True)
            sevenzip_extract(abc.ABC_DIR / archive, todo, _dest("abc", role))
    return _finish("abc", sel, lambda it, role: _dest("abc", role) / _name(it["members"][role]))


def build_fusion_recon(sel: dict) -> dict:
    with zipfile.ZipFile(fusion.RECON_ZIP) as z:
        for it in sel["items"]:
            for role, m in it["members"].items():
                out = _dest("fusion_recon", role) / _name(m)
                if not _file_ok(out, m["size"]):
                    write_verified(out, z.read(m["name"]))
    return _finish(
        "fusion_recon", sel, lambda it, r: _dest("fusion_recon", r) / _name(it["members"][r])
    )


def build_fusion_seg(sel: dict) -> dict:
    with zipfile.ZipFile(fusion.SEG_ZIP) as z:
        for it in sel["items"]:
            for role, m in it["members"].items():
                out = _dest("fusion_seg", role) / _name(m)
                if not _file_ok(out, m["size"]):
                    write_verified(out, z.read(m["name"]))
    return _finish(
        "fusion_seg", sel, lambda it, r: _dest("fusion_seg", r) / _name(it["members"][r])
    )


def build_simjeb(sel: dict) -> dict:
    sources = {
        "step": [simjeb.STP_ZIP],
        "obj": [simjeb.OBJ_ZIP],
        "vtk": [simjeb.VTK_ZIP],
        "fem": list(simjeb.FEM_ZIPS),
        "csv": list(simjeb.CSV_ZIPS),
    }
    for role, zips in sources.items():
        for zn in zips:
            with zipfile.ZipFile(SIMJEB_DIR / zn) as z:
                names = set(z.namelist())
                for it in sel["items"]:
                    m = it["members"][role]
                    out = _dest("simjeb", role) / m["name"]
                    if m["name"] in names and not out.is_file():
                        write_verified(out, z.read(m["name"]))
    return _finish("simjeb", sel, lambda it, r: _dest("simjeb", r) / it["members"][r]["name"])


def build_thingi(sel: dict) -> dict:
    todo = [
        it["members"]["mesh"]["name"]
        for it in sel["items"]
        if not _file_ok(
            _dest("thingi", "mesh") / _name(it["members"]["mesh"]), it["members"]["mesh"]["size"]
        )
    ]
    if todo:
        print(f"thingi: streaming {len(todo)} members from the tar.gz", flush=True)
        thingi.extract(todo, _dest("thingi", "mesh"))
    return _finish("thingi", sel, lambda it, r: _dest("thingi", r) / _name(it["members"][r]))


def build_fit4cad(sel: dict) -> dict:
    """No extraction: hash the files in place (they are already local)."""
    base = FIT4CAD_DIR / "dataset"
    prev = _previous_hashes("fit4cad")
    total = 0
    for it in sel["items"]:
        official, name = it["id"].split("/")
        d = base / ("training_set" if official == "train" else "test_set")
        for role, m in it["members"].items():
            sub = {"points": "pointCloud"}.get(role, f"pointCloud_{role}")
            p = d / m["name"]
            if not p.is_file():
                p = d / sub / m["name"]
            m["size"] = p.stat().st_size
            m["sha256"] = sha256_file(p)
            if prev.get(f"{it['id']}|{role}") not in (None, m["sha256"]):
                raise RuntimeError(f"hash changed for {p}")
            total += m["size"]
    sel["layout"] = (
        "references/datasets/Fit4CAD/export_abe2693/dataset/<training_set|test_set>/"
        "[pointCloud_<role>/]<member name>"
    )
    sel["total_extracted_bytes"] = 0
    sel["total_referenced_bytes"] = total
    sel["split_counts"] = {
        s: sum(1 for i in sel["items"] if i["split"] == s) for s in ("dev", "val", "test")
    }
    sel["n_items"] = len(sel["items"])
    return sel


BUILDERS: dict[str, Callable[[dict], dict]] = {
    "abc": build_abc,
    "fusion_recon": build_fusion_recon,
    "fusion_seg": build_fusion_seg,
    "simjeb": build_simjeb,
    "thingi": build_thingi,
    "fit4cad": build_fit4cad,
}


def build(dataset: str) -> Path:
    sel = SELECTORS[dataset]()
    sel = BUILDERS[dataset](sel)
    return write_compact(manifest_path(dataset), sel)


def write_compact(path: Path, payload: dict) -> Path:
    """Manifest JSON with one line per item (keeps the committed files small)."""
    from datetime import UTC, datetime

    head = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment_record(),
        **{k: v for k, v in payload.items() if k != "items"},
    }
    text = json.dumps(head, indent=1)
    lines = ",\n".join("  " + json.dumps(i, separators=(",", ":")) for i in payload["items"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text[:-2] + ',\n "items": [\n' + lines + "\n ]\n}\n", encoding="utf-8")
    return path
