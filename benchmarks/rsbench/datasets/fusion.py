"""Fusion 360 Gallery: inventories of the reconstruction and segmentation archives."""

from __future__ import annotations

import os
import zipfile

from . import FUSION_DIR

RECON_ZIP = FUSION_DIR / "r1.0.1.zip"
SEG_ZIP = FUSION_DIR / "s2.0.1.zip"
SEG_EXT_ZIP = FUSION_DIR / "s2.0.1_extended_step.zip"

SEGMENT_NAMES = [
    "ExtrudeSide",
    "ExtrudeEnd",
    "CutSide",
    "CutEnd",
    "Fillet",
    "Chamfer",
    "RevolveSide",
    "RevolveEnd",
]


def recon_inventory() -> dict[str, dict[str, tuple[str, int]]]:
    """Design stem -> {role: (member name, size)} for final designs (json/step/obj/smt/png)."""
    out: dict[str, dict[str, tuple[str, int]]] = {}
    with zipfile.ZipFile(RECON_ZIP) as z:
        for i in z.infolist():
            if i.is_dir() or "/reconstruction/" not in i.filename:
                continue
            stem, ext = os.path.splitext(os.path.basename(i.filename))
            if stem.count("_") != 2:  # intermediate steps carry a 4th field
                continue
            out.setdefault(stem, {})[ext[1:]] = (i.filename, i.file_size)
    return {k: v for k, v in out.items() if "json" in v}


def seg_inventory() -> dict[str, dict[str, tuple[str, int]]]:
    """Part stem -> {role: (member name, size)} for the segmentation archive."""
    out: dict[str, dict[str, tuple[str, int]]] = {}
    with zipfile.ZipFile(SEG_ZIP) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            parts = i.filename.split("/")
            if len(parts) < 3:
                continue
            stem, ext = os.path.splitext(parts[-1])
            sub = "/".join(parts[1:-1])
            if sub == "breps/step":
                role = "step"
            elif sub == "breps/seg":
                role = "brep_seg"
            elif sub == "breps/smt":
                role = "smt"
            elif sub == "timeline_info":
                role = "timeline"
            elif sub == "meshes":
                role = {"obj": "mesh_obj", "seg": "mesh_seg", "fidx": "mesh_fidx"}.get(ext[1:], "")
            elif sub == "point_clouds":
                role = {"xyz": "pc_xyz", "seg": "pc_seg", "fidx": "pc_fidx"}.get(ext[1:], "")
            else:
                role = ""
            if role:
                out.setdefault(stem, {})[role] = (i.filename, i.file_size)
    return out
