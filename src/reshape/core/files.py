"""Input file records: name, size and SHA-256 (reports carry names and checksums, not paths)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .errors import InputError


@dataclass(frozen=True, slots=True)
class FileRecord:
    """An input file as recorded in reports. The directory is deliberately not stored."""

    name: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "sha256": self.sha256, "size_bytes": self.size_bytes}


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: str | Path, *, stage: str = "import") -> FileRecord:
    """Checksum an input file; a missing or empty file is an ``InputError``, never silent."""
    p = Path(path)
    if not p.is_file():
        raise InputError.create(
            "INPUT.FILE_NOT_FOUND", f"input file {p.name!r} does not exist", stage=stage
        )
    size = p.stat().st_size
    if size == 0:
        raise InputError.create("INPUT.EMPTY_FILE", f"input file {p.name!r} is empty", stage=stage)
    try:
        digest = sha256_file(p)
    except OSError as exc:
        raise InputError.create(
            "INPUT.UNREADABLE", f"input file {p.name!r} cannot be read: {exc.strerror}", stage=stage
        ) from exc
    return FileRecord(p.name, digest, size)
