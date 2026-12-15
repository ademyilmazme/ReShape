"""Fit4CAD reader: point clouds, primitive point-index lists and parametric ground truth."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import FIT4CAD_DIR

# A few training files repeat the type name ("[Torus, [Torus, [...]]"); the lazy skip tolerates it.
_PRIM = re.compile(r"Primitive(\d+)\s*:?=\s*\[\s*([A-Za-z]+)\s*,[^\]]*?\[([^\[\]]*)\]")
_PRIM_DUP = re.compile(r"Primitive\d+\s*:?=\s*\[\s*([A-Za-z]+)\s*,\s*\[\s*\1\s*,")
_PRIM_IDX = re.compile(r"Primitive(\d+)\s*:?=\s*\[([^\]]*)\]")


def split_dirs(root: Path = FIT4CAD_DIR) -> dict[str, Path]:
    return {"train": root / "dataset" / "training_set", "test": root / "dataset" / "test_set"}


def list_clouds(split: str, root: Path = FIT4CAD_DIR) -> list[str]:
    """Cloud names (``PC<n>``) of a split, sorted numerically."""
    base = split_dirs(root)[split]
    pc_dir = base / "pointCloud" if (base / "pointCloud").is_dir() else base
    names = [p.stem for p in pc_dir.glob("PC*.txt") if re.fullmatch(r"PC\d+", p.stem)]
    return sorted(names, key=lambda s: int(s[2:]))


def _file(name: str, split: str, kind: str, root: Path) -> Path:
    base = split_dirs(root)[split]
    sub = {"": "pointCloud"}.get(kind, f"pointCloud_{kind}")
    suffix = f"_{kind}" if kind else ""
    flat = base / f"{name}{suffix}.txt"
    return flat if flat.is_file() else base / sub / f"{name}{suffix}.txt"


def read_points(name: str, split: str, root: Path = FIT4CAD_DIR) -> np.ndarray:
    text = _file(name, split, "", root).read_text()
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text.split("=", 1)[1])
    return np.array(nums, dtype=np.float64).reshape(-1, 3)


def read_primitives(name: str, split: str, root: Path = FIT4CAD_DIR) -> list[dict]:
    """Parametric ground truth: list of {'index', 'type', 'params' (floats)}."""
    text = _file(name, split, "parametric", root).read_text()
    return [
        {"index": int(i), "type": t, "params": [float(x) for x in p.split()]}
        for i, t, p in _PRIM.findall(text)
    ]


def read_primitive_points(name: str, split: str, root: Path = FIT4CAD_DIR) -> dict[int, np.ndarray]:
    """Primitive index -> point indices into the cloud (as stored; base checked by audit)."""
    text = _file(name, split, "primitives", root).read_text()
    return {int(i): np.array(p.split(), dtype=np.int64) for i, p in _PRIM_IDX.findall(text)}


def count_malformed_primitives(name: str, split: str, root: Path = FIT4CAD_DIR) -> int:
    """Number of parametric lines that repeat the type name (a known quirk of the files)."""
    return len(_PRIM_DUP.findall(_file(name, split, "parametric", root).read_text()))
