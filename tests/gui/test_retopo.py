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
from reshape_gui.retopo import RetopoSession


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


def test_the_report_names_an_edge_that_leaves_its_face():
    built = {"brep": "x.brep", "level": "complete", "tolerance_mm": 0.05,
             "checks": {"faces": 6, "valid": True, "closed": True, "solids": 1}}  # fmt: skip
    for gap, told in ((None, False), (0.04, False), (0.27, True)):
        text = RetopoSession._report_html({**built, "edge_gap_mm": gap})
        assert "Complete solid" in text
        assert ("from one of its faces" in text) is told
        assert ("0.27 mm" in text) is told


def test_the_report_names_the_regions_to_look_at():
    from reshape.surfnet.diagnose import assembly_stages, consistency

    build = {"failed": "wire of region 12", "assembly_feedback": [
        {"region": 12, "kind": "cylinder", "reason": "wire of region 12", "action": "demoted",
         "failure": "incompatible", "incompatible_with": [7]},
        {"region": 4, "kind": "plane", "reason": "<area>", "action": "B-spline",
         "failure": "unresolved", "incompatible_with": []}], "demoted_regions": [12]}  # fmt: skip
    said = consistency(assembly_stages(build))
    text = RetopoSession._report_html({"failed": build["failed"], "network_consistency": said})
    assert text.startswith("<b>Not built</b>: wire of region 12")
    assert "R12, fitting: cylinder: wire of region 12; no common curve with R7" in text
    assert "R4" not in text  # another surface took care of it
    built = {"brep": "x.brep", "level": "partial", "network_consistency": said}
    assert "no common curve with R7" in RetopoSession._report_html(built)


def test_the_report_tells_whether_the_solid_crosses_itself():
    checks = {"faces": 11, "valid": True, "closed": True, "solids": 1}
    built = {"brep": "x.brep", "level": "complete", "tolerance_mm": 0.05}
    words = {None: "self-intersection not checked", "pass": "does not cross itself",
             "inconclusive": "self-intersection not decided",
             "fail": "<b>crosses itself</b>"}  # fmt: skip
    for status, told in words.items():
        said = {**checks, **({"self_intersection": status} if status else {})}
        text = RetopoSession._report_html({**built, "checks": said})
        assert [w for w in words.values() if w in text] == [told]
        assert "cut through each other" not in text
    said = {**checks, "self_intersection": "fail", "crossing_regions": [[1, 4], [2, 2]],
            "pinched_vertices": 2}  # fmt: skip
    text = RetopoSession._report_html({**built, "checks": said})
    assert "faces cut through each other</b>: R1 and R4, R2" in text
    assert "separate corners of the solid touch at 2 point(s)" in text


def test_the_report_names_the_regions_that_became_part_of_another_face():
    changed = [{"region": 7, "now": [6]}, {"region": 9, "now": [2, 3]}]
    built = {"brep": "x.brep", "level": "complete", "changed_regions": changed}
    text = RetopoSession._report_html(built)
    assert "regions that became part of another face: R7 of R6, R9 of R2 and R3" in text


def test_the_report_says_how_much_it_does_not_list():
    from reshape.surfnet.diagnose import assembly_stages, consistency

    why = "the solid is 0.3 mm from the mesh"
    build = {"failed": why, "assembly_feedback": [
        {"solid": why, "kind": "fitting", "attempt": 0, "suspects": [1, 2]}]}  # fmt: skip
    for n, more in ((3, None), (6, None), (9, "and 3 more"), (60, "and 54 more")):
        said = consistency(assembly_stages(build, without=dict.fromkeys(range(n), "no surface")))
        text = RetopoSession._report_html({"failed": why, "network_consistency": said})
        assert text.count(why) == 1  # what ended it stands in the first line
        assert text.count("R") == min(n, 6)
        assert text.endswith(more) if more else "more" not in text
        text = RetopoSession._report_html({"failed": "x", "network_consistency": said})
        listed = "solid, fitting" in text  # after the regions, with those it blames
        assert listed is (n < 6)
        assert "to blame: R1, R2" in text or not listed
