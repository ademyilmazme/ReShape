"""Kernel version record for run reports."""

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path

from OCC import VERSION as PYTHONOCC_VERSION
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer

from .guard import quiet_occ


@lru_cache(maxsize=1)
def occt_version() -> str:
    """OpenCascade version (major.minor). pythonocc exposes no version call, so it is read from
    the STEP processor string that the writer puts into the file header."""
    try:
        with tempfile.TemporaryDirectory() as tmp, quiet_occ():
            path = Path(tmp) / "v.step"
            writer = STEPControl_Writer()
            writer.Transfer(BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape(), STEPControl_AsIs)
            writer.Write(str(path))
            header = path.read_text(errors="replace")[:2000]
        m = re.search(r"Open CASCADE STEP processor ([0-9.]+)", header)
        return m.group(1) if m else "unknown"
    except RuntimeError, TypeError, OSError:
        return "unknown"


def versions() -> dict[str, str]:
    """``{"pythonocc-core": ..., "occt": ...}`` for the environment record."""
    return {"pythonocc-core": PYTHONOCC_VERSION, "occt": occt_version()}
