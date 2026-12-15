"""ABC chunk 0000: archive index, member naming, STL and feature readers."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

from rsbench.manifest import DATA_ROOT

from . import ABC_DIR
from .archives import sevenzip_list

KINDS = {  # kind -> (archive file, name suffix)
    "step": ("abc_0000_step_v00.7z", "step"),
    "stl2": ("abc_0000_stl2_v00.7z", "trimesh"),
    "feat": ("abc_0000_feat_v00.7z", "features"),
    "ofs": ("abc_0000_ofs_v00.7z", "featurescript"),
}
_NAME = re.compile(r"(\d{8})[\\/](\d{8})_([0-9a-f]{24})_([a-z]+)_(\d{3})\.(\w+)")
INDEX_DIR = DATA_ROOT / "audit"
# Measured in the audit: stl2 coordinates are in metres, STEP (as read by OpenCascade) and the
# feat files are in millimetres.
STL2_TO_MM = 1000.0


def parse_member(path: str) -> dict | None:
    m = _NAME.fullmatch(path)
    if not m:
        return None
    folder, num, h, kind, part, ext = m.groups()
    return {"folder": folder, "num": num, "hash": h, "kind": kind, "part": part, "ext": ext}


def model_key(path: str) -> str | None:
    """Stable key shared by the four representations of one model (``<id>_<hash>_<part>``)."""
    d = parse_member(path)
    return None if d is None else f"{d['num']}_{d['hash']}_{d['part']}"


def load_index(kind: str, refresh: bool = False) -> dict[str, dict]:
    """Map model key -> {'path', 'size'} for one archive kind; cached as JSON."""
    cache = INDEX_DIR / f"abc_index_{kind}.json"
    if cache.is_file() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for rec in sevenzip_list(ABC_DIR / KINDS[kind][0]):
        if rec.get("Attributes", "").startswith("D") or "Path" not in rec:
            continue
        key = model_key(rec["Path"])
        if key is not None:
            out[key] = {"path": rec["Path"], "size": int(rec["Size"])}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def read_stl(data: bytes) -> tuple[np.ndarray, np.ndarray, bool]:
    """Parse binary or ASCII STL; return (vertices unwelded (3m,3), triangles (m,3), is_binary)."""
    if len(data) >= 84:
        (n,) = struct.unpack("<I", data[80:84])
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(
                data,
                dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")],
                count=n,
                offset=84,
            )
            v = rec["v"].astype(np.float64).reshape(-1, 3)
            return v, np.arange(3 * n).reshape(-1, 3), True
    toks = data.decode("ascii", "replace").split()
    pts = [
        [float(toks[i + 1]), float(toks[i + 2]), float(toks[i + 3])]
        for i, t in enumerate(toks)
        if t == "vertex"
    ]
    v = np.array(pts, dtype=np.float64).reshape(-1, 3)
    return v, np.arange(len(v)).reshape(-1, 3), False


def weld(v: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld exactly coincident vertices."""
    u, inv = np.unique(v, axis=0, return_inverse=True)
    return u, inv.reshape(-1)[tri]


def parse_yaml_light(text: str) -> dict:
    """Parse ABC feature YAML with PyYAML if present, else raise (no silent fallback)."""
    import yaml  # type: ignore[import-untyped]

    return yaml.safe_load(text)


def have_yaml() -> bool:
    try:
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True


def archive_path(kind: str) -> Path:
    return ABC_DIR / KINDS[kind][0]
