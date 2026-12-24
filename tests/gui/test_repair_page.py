"""The CAD repair workspace in the GUI (report 31), offscreen: open it on a run's result, select,
preview, apply, undo and redo, check, export, close. The operations run in worker processes as in
the application."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

import reshape.api as api
from reshape.kernel import ShapeHandle, write_brep, write_step
from reshape_gui.app import MainWindow
from reshape_gui.editview import EditView
from reshape_gui.jobs import JobRequest
from reshape_gui.runs import RunRecord


def _spin_while(cond, timeout_ms: int = 300_000) -> None:
    loop, timer = QEventLoop(), QTimer()
    timer.setInterval(50)
    waited = {"ms": 0}

    def tick():
        waited["ms"] += 50
        if not cond() or waited["ms"] > timeout_ms:
            loop.quit()

    timer.timeout.connect(tick)
    timer.start()
    while True:  # the next job may start with the events that are left
        loop.exec()
        QApplication.processEvents()
        if not cond() or waited["ms"] > timeout_ms:
            break
    timer.stop()
    assert not cond(), "timed out"


@pytest.fixture
def edited_window(qapp, tmp_path):
    a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 10.0, 10.0).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(10, 0, 0), 10.0, 10.0, 10.0).Shape()
    h = ShapeHandle.from_shape(BRepAlgoAPI_Fuse(a, b).Shape(), "gui:boxes")
    job = tmp_path / "job" / "outputs"
    job.mkdir(parents=True)
    write_step(h, job / "result.step")
    write_brep(h, job / "result.brep")
    w = MainWindow(persist_layout=False, confirm_unsaved=False)
    record = RunRecord(1, JobRequest(1, "", "", "coarse"), "", "", status="success")
    record.result = SimpleNamespace(outputs={"step": str(job / "result.step"),
                                             "brep": str(job / "result.brep")},
                                    issues=(), status=SimpleNamespace(value="success"))  # fmt: skip
    w.runs.append(record)
    w._active = 1
    yield w, record
    if w.repair.thread is not None:
        w.repair.thread.cancel()
        w.repair.thread.wait(20000)
    w.close()
    w.deleteLater()


def test_edit_view_selection_logic_without_a_viewer():
    class _V:
        ready = False

    ev = EditView(_V())
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox as Box

    ev.start(Box(1.0, 1.0, 1.0).Shape())
    assert ev.n_faces == 6 and ev.n_edges == 12
    faces = [ev.fmap.FindKey(k) for k in (1, 2)]
    ev.take(faces[:1], "replace")
    ev.take(faces[1:], "toggle")
    assert ev.selection() == ("face", [0, 1])
    ev.take(faces[:1], "toggle")
    assert ev.selection() == ("face", [1])
    ev.hide_selected()
    assert ev.hidden == {1} and not ev.faces
    ev.show_all()
    assert not ev.hidden
    ev.set_kind("edge")
    ev.take(faces, "replace")  # faces in edge mode: ignored
    assert ev.selection() == ("edge", [])


def _nx_command(w, monkeypatch, out):
    """What the feature export asks the NX adapter to do."""
    asked = {}

    def command(*args, **kwargs):
        asked.update(kwargs, args=args)
        return [sys.executable, "-c", "print('{}')"]

    monkeypatch.setattr("reshape_gui.exports.nx_command", command)
    w.nx_path = Path("run_journal.exe")
    assert w.export_nx(out, features=True)
    assert w._nx_thread.wait(30_000)
    _spin_while(lambda: w._nx_thread is not None)
    return asked


def test_repair_workspace_preview_apply_undo_check_export(edited_window, tmp_path, monkeypatch):
    w, record = edited_window
    s = w.repair
    w.refresh_all()
    assert w.repair_action.isEnabled()
    assert w.start_repair(record)
    _spin_while(lambda: s.busy)
    _spin_while(lambda: record.edits[0]["check"] is None and not s.busy, 60_000)
    _spin_while(lambda: s.busy)  # version 0 is checked as the workspace opens
    assert s.active and record.edits and Path(record.edits[0]["brep"]).is_file()
    assert record.edits[0]["check"]["status"] in ("pass", "warning")
    assert s.panel.isVisibleTo(w) and not w.properties.isVisibleTo(w)
    g = record.edits[0]["graph"]
    assert len(g["area"]) == 10
    assert g["face_blend_radius"] == [None] * 10  # two fused boxes: no fillets
    s._on_request("select_fillets")
    assert list(w.viewer.edit.selection()[1]) == []
    top = [k for k, c in enumerate(g["centre"]) if abs(c[2] - 10.0) < 1e-6]
    w.viewer.edit.set_selection("face", top)
    s.operate("merge_faces")
    _spin_while(lambda: s.busy)
    assert s.preview is not None and s.preview["ok"] and s.preview["faces_after"] == 9
    assert "Faces 10" in s.panel.outcome.text() and "<b>9</b>" in s.panel.outcome.text()
    assert not record.edited  # a preview is not a version
    s.apply()
    _spin_while(lambda: s.busy)  # the automatic check
    assert record.edited and record.edit_pos == 1 and record.step is not None
    assert record.edits[1]["check"]["status"] in ("pass", "warning")
    assert api.step_properties(record.step)["faces"] == 9
    assert record.field is None  # the deviation contour belongs to the previous geometry
    s.move(-1)
    assert record.edit_pos == 0 and not record.edited
    s.move(1)
    assert record.edit_pos == 1
    w.viewer.edit.clear_selection()
    s.operate("remove_extra_edges")
    _spin_while(lambda: s.busy)
    assert s.preview["ok"] and s.preview["faces_after"] == 6
    s.cancel()
    assert s.preview is None and record.edit_pos == 1
    out = tmp_path / "edited.step"
    assert w.export_result("step", str(out))
    assert api.step_properties(out)["faces"] == 9
    asked = _nx_command(w, monkeypatch, str(tmp_path / "x.prt"))
    assert asked["args"][0] == str(record.step)  # its features are recognised in this version
    assert asked["feature_graph"] is None  # that of the run describes the run's own result
    s.close()
    assert not s.active and not w.viewer.edit.active and w.properties.isVisibleTo(w)
    assert w.tree.titles()["run:1:solid"] == "Result solid (edited, version 1)"
    assert ("repair", "Repair && Edit CAD...", True) in w.tree.menu_actions(["run:1:solid"])
