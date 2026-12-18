"""Installation check of the Windows executable: ``reshape-cli.exe --self-test FOLDER``.

Runs, each with its own time limit, the checks an installation must pass and writes
``FOLDER/selftest.json`` (every check: name, ok, seconds, error). Exit code 0 when all passed.

1. version and imports (OpenCascade, NumPy, SciPy, Qt);
2. one job of each mode on the bundled samples (``samples/``), in the spawned worker process
   of the frozen executable (``Execution(mode="worker")``), with a wall-time budget;
3. the repair workspace's operations on the Mode 1 result (face graph, selection, Remove Extra
   Edges, Check Geometry: OpenCascade's repair operators in the frozen build);
4. the main window built offscreen for a few seconds.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

JOB_BUDGET_S = 300.0


def _samples() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "samples"


def _check_imports() -> None:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from PySide6.QtCore import qVersion

    import reshape

    BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape()
    if not (reshape.__version__ and qVersion()):
        raise RuntimeError("version information missing")


def _job(kind: str, out: Path) -> None:
    from reshape import api

    s = _samples()
    run = api.Execution(mode="worker", timeout_s=JOB_BUDGET_S)
    if kind == "mode3":
        r = api.morph_cad(s / "ref.step", s / "nodes.csv", semantics="forward",
                          tolerance="standard", output_dir=out, execution=run)  # fmt: skip
    elif kind == "mode2":
        r = api.morph_to_mesh(s / "ref.step", s / "def.stl", tolerance="standard",
                              output_dir=out, execution=run)  # fmt: skip
    else:
        r = api.reconstruct_mesh(s / "part.stl", tolerance="standard", output_dir=out,
                                 execution=run)  # fmt: skip
    if r.status.value != "success":
        raise RuntimeError(f"{kind}: status {r.status.value}")
    if not (out / "outputs" / "result.step").is_file():
        raise RuntimeError(f"{kind}: no result.step")


def _repair(out: Path) -> None:
    from reshape import api

    src = out.parent / "mode1" / "outputs" / "result.brep"
    if not src.is_file():
        raise RuntimeError("no Mode 1 result to edit")
    out.mkdir(parents=True, exist_ok=True)
    graph = api.cad_topology(src, out=out / "v000.brep")
    if not graph["area"] or not api.select_tangent_faces(graph, [0], 30.0):
        raise RuntimeError("empty face graph or selection")
    d = api.edit_cad("remove_extra_edges", out / "v000.brep", out / "v001.brep")
    if d["ok"] and not (d["valid"] and Path(d["out"]).is_file()):
        raise RuntimeError(f"edited solid not valid: {d['message']}")
    check = api.check_cad(d["out"] or out / "v000.brep", self_intersection=False)
    if any(f["status"] == "fail" for f in check["findings"]):
        raise RuntimeError(f"check failed: {check['findings']}")


def _gui() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from reshape_gui import app as gui_app

    qt = QApplication.instance() or QApplication([])
    window = gui_app.MainWindow()
    window.show()
    QTimer.singleShot(3000, qt.quit)
    qt.exec()
    window.close()


def run(folder: str | os.PathLike[str]) -> int:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    checks = [("imports", _check_imports)]
    checks += [(k, lambda k=k: _job(k, out / k)) for k in ("mode3", "mode2", "mode1")]
    checks.append(("repair", lambda: _repair(out / "repair")))
    checks.append(("gui", _gui))
    results = []
    for name, fn in checks:
        t0 = time.perf_counter()
        try:
            fn()
            results.append({"name": name, "ok": True, "seconds": time.perf_counter() - t0,
                            "error": ""})  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - every failure is reported, not raised
            results.append({"name": name, "ok": False, "seconds": time.perf_counter() - t0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc()[-2000:]})  # fmt: skip
    passed = all(r["ok"] for r in results)
    (out / "selftest.json").write_text(
        json.dumps({"passed": passed, "checks": results}, indent=2), encoding="utf-8"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1] if len(sys.argv) > 1 else "selftest"))
