"""SimJEB readers: OBJ surface mesh, nodal CSV, node-order checks."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np

from . import SIMJEB_DIR

CASES = ("ver", "hor", "dia", "tor")
CSV_ZIPS = ("SimJEB_simresults_(csv)_firsthalf.zip", "SimJEB_simresults_(csv)_secondhalf.zip")
FEM_ZIPS = ("SimJEB_fea_(fem)_firsthalf.zip", "SimJEB_fea_(fem)_secondhalf.zip")
OBJ_ZIP = "SimJEB_surfmesh_(obj).zip"
STP_ZIP = "SimJEB_cad_(stp).zip"
VTK_ZIP = "SimJEB_volmesh_(vtk).zip"


def parse_obj(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n,3) float64 and 0-based triangles (m,3) from a VTK-written OBJ."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in data.decode("ascii", "replace").splitlines():
        if line.startswith("v "):
            verts.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):  # fan triangulation of any polygon
                faces.append([idx[0], idx[k], idx[k + 1]])
    return np.array(verts, dtype=np.float64).reshape(-1, 3), np.array(
        faces, dtype=np.int64
    ).reshape(-1, 3)


def parse_csv(data: bytes) -> tuple[list[str], np.ndarray]:
    """Header names and the float64 table of a SimJEB ``<id>field.csv``."""
    header = data[: data.index(b"\n")].decode().strip().split(",")
    table = np.loadtxt(io.BytesIO(data), delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    return header, table


def csv_columns(header: list[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(header)}


def check_model(obj_data: bytes, csv_data: bytes) -> dict:
    """Node-order and result summary for one model (OBJ vertex i vs CSV node i)."""
    v, tri = parse_obj(obj_data)
    header, tab = parse_csv(csv_data)
    col = csv_columns(header)
    ids = tab[:, col["id"]].astype(np.int64)
    surf = tab[:, col["surf"]].astype(np.int64)
    xyz = tab[:, [col["x"], col["y"], col["z"]]]
    nv = len(v)
    rec: dict = {
        "n_obj_vertices": nv,
        "n_obj_triangles": len(tri),
        "n_csv_nodes": len(tab),
        "ids_contiguous_1_n": bool(np.array_equal(ids, np.arange(1, len(tab) + 1))),
        "surf_counts": {int(k): int((surf == k).sum()) for k in np.unique(surf)},
        "n_surf_nodes": int((surf > 0).sum()),
        "surf_nodes_are_first_ids": bool((surf[:nv] > 0).all() and not (surf[nv:] > 0).any())
        if nv <= len(tab)
        else False,
        "obj_faces_max_index": int(tri.max()) if len(tri) else -1,
        "obj_faces_use_only_surf_nodes": bool(
            len(tri) == 0 or (tri.max() < len(tab) and (surf[np.unique(tri)] > 0).all())
        ),
        "obj_unreferenced_vertices": int(nv - len(np.unique(tri))) if len(tri) else nv,
    }
    if nv <= len(tab):
        diff = np.abs(v - xyz[:nv])
        rec["max_coord_diff"] = float(diff.max())
        rec["n_diff_gt_1e-3"] = int((diff.max(axis=1) > 1e-3).sum())
    else:
        rec["max_coord_diff"] = None
        rec["n_diff_gt_1e-3"] = None
    rec["bbox_min"] = xyz.min(axis=0).tolist()
    rec["bbox_max"] = xyz.max(axis=0).tolist()
    for c in CASES:
        u = tab[:, [col[f"{c}_xdisp"], col[f"{c}_ydisp"], col[f"{c}_zdisp"]]]
        mag = np.linalg.norm(u, axis=1)
        rec[f"max_u_{c}"] = float(mag.max())
        rec[f"max_u_{c}_vs_csv_mag"] = float(np.abs(mag - tab[:, col[f"{c}_magdisp"]]).max())
        rec[f"max_stress_{c}"] = float(tab[:, col[f"{c}_stress"]].max())
    return rec


def model_ids(zip_name: str, pattern: str, root: Path = SIMJEB_DIR) -> dict[int, str]:
    """Map model id -> member name for zip members matching ``pattern`` (one capture group)."""
    rx = re.compile(pattern)
    out: dict[int, str] = {}
    with zipfile.ZipFile(root / zip_name) as z:
        for n in z.namelist():
            m = rx.fullmatch(n)
            if m:
                out[int(m.group(1))] = n
    return out


def _field(line: str, k: int) -> str:
    return line[8 * k : 8 * (k + 1)].strip()


def parse_deck_loads(data: bytes) -> dict:
    """Load cases, material, SPC and rigid-element summary of an OptiStruct ``.fem`` deck.

    Only the card types needed for the audit are read (fixed 8-character fields).
    """
    forces, moments, mats, spc_nodes, rbe2, rbe3, subcases = [], [], [], [], 0, [], 0
    for raw in data.splitlines():
        if raw[:1] in (b"$", b" ", b"+", b"*") or not raw:
            continue
        line = raw.decode("latin-1")
        card = line[:8].strip()
        if card == "FORCE":
            forces.append([_field(line, k) for k in range(1, 8)])
        elif card == "MOMENT":
            moments.append([_field(line, k) for k in range(1, 8)])
        elif card == "MAT1":
            mats.append([_field(line, k) for k in range(1, 6)])
        elif card == "SPC":
            spc_nodes.append(_field(line, 2))
        elif card == "RBE2":
            rbe2 += 1
        elif card == "RBE3":
            rbe3.append(_field(line, 2))
        elif card == "SUBCASE":
            subcases += 1
    return {
        "subcases": subcases,
        "forces": forces,
        "moments": moments,
        "mat1": mats,
        "n_spc": len(spc_nodes),
        "n_rbe2": rbe2,
        "rbe3_nodes": rbe3,
    }
