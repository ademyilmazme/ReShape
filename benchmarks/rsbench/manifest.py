"""Reproducibility: paths, checksums, environment record and JSON manifests."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = (
    Path(os.environ.get("RESHAPE_BENCH_DATA", str(REPO_ROOT / "data"))) / "benchmarks"
)  # Git-ignored generated data
DATASETS_ROOT = REPO_ROOT / "references" / "datasets"  # downloaded datasets (read-only)
MANIFEST_ROOT = REPO_ROOT / "benchmarks" / "manifests"  # small committed manifests


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def stable_fraction(key: str, salt: str = "reshape-phase2") -> float:
    """Deterministic number in [0, 1) from a string (used for splits and sampling)."""
    digest = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_of(
    key: str, fractions=(("dev", 0.6), ("val", 0.2), ("test", 0.2)), salt="reshape-split-v1"
) -> str:
    """Deterministic dataset split by hashing; independent of list order."""
    x = stable_fraction(key, salt)
    acc = 0.0
    for name, frac in fractions:
        acc += frac
        if x < acc:
            return name
    return fractions[-1][0]


def environment_record() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "trimesh", "rtree"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception as exc:  # pragma: no cover - informational only
            versions[mod] = f"unavailable ({exc.__class__.__name__})"
    try:
        from OCC import VERSION as occ_version

        versions["pythonocc-core"] = occ_version
    except Exception:  # pragma: no cover
        versions["pythonocc-core"] = "unavailable"
    return versions


def write_manifest(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a JSON manifest with a timestamp and the environment record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment_record(),
        **payload,
    }
    path.write_text(
        json.dumps(doc, indent=1, sort_keys=False, default=_json_default) + "\n", encoding="utf-8"
    )
    return path


def _json_default(obj: Any) -> Any:
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")
