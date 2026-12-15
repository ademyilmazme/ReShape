"""Thingi10K: member inventory of the tar.gz (single streaming pass, cached) and extraction."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from rsbench.manifest import DATA_ROOT

from . import THINGI_DIR

TAR = THINGI_DIR / "Thingi10K.tar.gz"
MEMBER_CACHE = DATA_ROOT / "audit" / "thingi_members.json"


def load_members(refresh: bool = False) -> list[dict]:
    """File members as {'name','size'}; one pass over the 9.6 GB archive, then cached."""
    if MEMBER_CACHE.is_file() and not refresh:
        raw = json.loads(MEMBER_CACHE.read_text(encoding="utf-8"))
    else:
        raw = []
        with tarfile.open(TAR, "r|gz") as t:
            for m in t:
                raw.append([m.name, m.size, m.isfile()])
        MEMBER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        MEMBER_CACHE.write_text(json.dumps(raw), encoding="utf-8")
    return [{"name": n, "size": s} for n, s, is_file in raw if is_file and "raw_meshes/" in n]


def file_id(name: str) -> str:
    return Path(name).stem


def extract(names: list[str], dest: Path) -> None:
    """Extract the named members (flattened) in one streaming pass."""
    wanted = set(names)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR, "r|gz") as t:
        for m in t:
            if m.name in wanted:
                data = t.extractfile(m).read()
                (dest / Path(m.name).name).write_bytes(data)
                wanted.discard(m.name)
                if not wanted:
                    break
