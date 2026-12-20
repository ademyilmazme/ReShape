"""The Retopology workspace in the GUI (report 34), offscreen: open it on the project's mesh
(Mode 1's segmentation, in a worker process), select regions with view rays as clicks deliver
them, merge, undo and redo, draw a curve across a region and split it, build the solid in a worker
process, show its deviation, close."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

import reshape.api as api
from reshape_gui.app import MainWindow


def _spin_while(cond, timeout_ms: int = 600_000) -> None:
    loop, timer = QEventLoop(), QTimer()
    timer.setInterval(50)
    waited = {"ms": 0}

    def tick():
        waited["ms"] += 50
        if not cond() or waited["ms"] > timeout_ms:
            loop.quit()

    timer.timeout.connect(tick)
    timer.start()
    loop.exec()
    timer.stop()
    QApplication.processEvents()
    assert not cond(), "timed out"


def _box_stl(path: Path, size: float = 10.0, n: int = 6) -> Path:
    """A closed box tessellated as an n x n grid per side (outward winding), ASCII STL."""
    g = np.linspace(0.0, size, n + 1)
    tris = []
    for axis in range(3):
        for side in (0.0, size):
            u, v = [k for k in range(3) if k != axis]
            for i in range(n):
                for j in range(n):
                    quad = []
                    for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = np.zeros(3)
                        p[axis], p[u], p[v] = side, g[a], g[b]
                        quad.append(p)
                    t1, t2 = [quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]
                    for t in (t1, t2):
                        nrm = np.cross(t[1] - t[0], t[2] - t[0])
                        outward = (1.0 if side > 0 else -1.0)
                        if nrm[axis] * outward < 0:
                            t = [t[0], t[2], t[1]]
                        tris.append(t)
    lines = ["solid box"]
    for t in tris:
        lines += ["facet normal 0 0 0", "outer loop", *(f"vertex {x} {y} {z}" for x, y, z in t),
                  "endloop", "endfacet"]  # fmt: skip
    lines.append("endsolid box")
    path.write_text("\n".join(lines), encoding="ascii")
    return path


@pytest.fixture
def retopo_window(qapp, tmp_path):
    w = MainWindow(persist_layout=False, confirm_unsaved=False)
    w.project.mode = 1
    w.project.mesh = str(_box_stl(tmp_path / "box.stl"))
    w.project.output_dir = str(tmp_path / "out")
    w.update_state()
    yield w
    if w.retopo.thread is not None:
        w.retopo.thread.cancel()
        w.retopo.thread.wait(20000)
    w.close()
    w.deleteLater()


def _region_at(w, x, y, z, d):
    hit = api.retopo.pick(w.retopo.net, (x, y, z), d)
    return int(hit["region"])


def test_open_edit_undo_split_build_close(retopo_window):
    w = retopo_window
    assert w.retopo_action.isEnabled()
    assert w.start_retopo()
    _spin_while(lambda: w.retopo.busy)
    s = w.retopo
    assert s.active
    assert s.panel.isVisibleTo(w)
    assert len(s.view["regions"]) == 6
    assert not s.view["problems"]
    assert len(s.view["curves"]) == 12
    assert len(s.view["topology_vertices"]) == 8

    top = _region_at(w, 5, 5, 20, (0, 0, -1))
    s._on_click((5.0, 5.0, 20.0, 0.0, 0.0, -1.0), "replace")  # a click on the top
    assert s.regions == [top]
    s._on_click((20.0, 5.0, 5.0, -1.0, 0.0, 0.0), "toggle")  # Ctrl+click on the side x = 10
    assert len(s.regions) == 2
    s._on_request("merge")
    assert len(s.view["regions"]) == 5
    assert not s.view["problems"]
    s._on_request("undo")
    assert len(s.view["regions"]) == 6
    s._on_request("redo")
    assert len(s.view["regions"]) == 5
    s._on_request("undo")

    # a curve across the top from the edge x = 0 to the edge x = 10 splits it in two
    s._on_request("tool:draw")
    s._on_click((0.2, 5.0, 20.0, 0.0, 0.0, -1.0), "replace")
    s._on_click((9.8, 5.0, 20.0, 0.0, 0.0, -1.0), "replace")
    assert len(s.draft) >= 2
    s._on_request("finish")
    assert len(s.view["regions"]) == 7
    assert not s.view["problems"]
    s._on_request("undo")
    assert len(s.view["regions"]) == 6
    s._on_request("tool:draw")  # off again

    s._on_request("build")
    _spin_while(lambda: s.busy)
    assert s.built
    assert s.built.get("brep")
    assert Path(s.built["brep"]).is_file()
    dev = np.abs(np.asarray(s.built["deviation"], float))
    assert dev.max() <= 0.10
    assert "result" in w.viewer.loaded()
    assert "deviation" in w.viewer.loaded()
    s._on_request("show:deviation")
    s._on_request("show:regions")

    s._on_request("close")
    assert not s.active
    assert not s.panel.isVisibleTo(w)
    assert w.properties.isVisibleTo(w)
