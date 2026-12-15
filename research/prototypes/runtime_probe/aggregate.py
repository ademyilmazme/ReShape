"""Collect the raw probe outputs into benchmarks/manifests/p3_runtime_probe.json."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import OUT, ROOT  # noqa: E402


def main() -> None:
    import numpy
    import OCC
    import scipy
    import trimesh
    from OCC.Core.Standard import Standard_Failure  # noqa: F401

    version_h = ROOT / ".venv" / "Library" / "include" / "opencascade" / "Standard_Version.hxx"
    occt = "unknown"
    if version_h.exists():
        for ln in version_h.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("#define OCC_VERSION_COMPLETE"):
                occt = ln.split('"')[1]
    manifest: dict = {
        "environment": {
            "os": platform.platform(),
            "cpu_logical": os.cpu_count(),
            "python": platform.python_version(),
            "pythonocc_core": OCC.VERSION,
            "occt": occt,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "trimesh": trimesh.__version__,
            "note": "shared workstation; other jobs were running, timings are indicative",
        }
    }
    for name in (
        "p1_progress",
        "p1b_cooperative",
        "p2_gil",
        "p2b_parallel",
        "p3_startup",
        "p3_process",
        "p4_memory",
        "p4b_extra",
        "p5_throughput",
    ):
        p = OUT / f"{name}.json"
        manifest[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    dest = ROOT / "benchmarks" / "manifests" / "p3_runtime_probe.json"
    dest.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("wrote", dest.name, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
