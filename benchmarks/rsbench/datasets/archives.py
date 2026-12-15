"""Streaming access to archive members without extracting whole archives."""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

from rsbench.manifest import sha256_file


def sevenzip_list(archive: str | Path) -> list[dict[str, str]]:
    """Member records from ``7z l -slt`` (one dict per member)."""
    out = subprocess.run(
        ["7z", "l", "-slt", str(archive)], capture_output=True, text=True, check=True
    ).stdout
    records: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    in_body = False
    for line in out.splitlines():
        if line.startswith("----------"):
            in_body = True
            continue
        if not in_body:
            continue
        if not line.strip():
            if cur:
                records.append(cur)
                cur = {}
            continue
        key, _, val = line.partition(" = ")
        cur[key] = val
    if cur:
        records.append(cur)
    return records


def sevenzip_read(archive: str | Path, member: str) -> bytes:
    """Read one member of a 7z archive through a pipe (solid archives are slow)."""
    return subprocess.run(
        ["7z", "e", "-so", str(archive), member], capture_output=True, check=True
    ).stdout


def sevenzip_extract(archive: str | Path, members: list[str], dest: str | Path) -> None:
    """Extract selected members, flattening paths (``7z e``), in one pass over the archive."""
    if not members:
        return
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    listfile = dest / ".members.txt"
    listfile.write_text("\n".join(members) + "\n", encoding="utf-8")
    try:
        subprocess.run(
            ["7z", "e", str(archive), f"-o{dest}", f"@{listfile}", "-y", "-bso0", "-bsp0"],
            check=True,
        )
    finally:
        listfile.unlink(missing_ok=True)


def zip_read(archive: str | Path, member: str) -> bytes:
    with zipfile.ZipFile(archive) as z:
        return z.read(member)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_verified(path: str | Path, data: bytes, expected_sha: str | None = None) -> str:
    """Write ``data`` unless ``path`` already holds identical content; return the sha256."""
    path = Path(path)
    sha = sha256_bytes(data)
    if path.is_file() and sha256_file(path) == sha:
        return sha
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha
