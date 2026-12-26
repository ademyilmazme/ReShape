"""Editing the feature history of the original NX part from the GUI: what is asked, what the adapter
is told to do, and how its answer is put into words."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QDialogButtonBox

from reshape_gui.app import MainWindow
from reshape_gui.jobs import JobRequest
from reshape_gui.nxhistory import HistoryDialog, HistoryRequest, history_command, history_outcome
from reshape_gui.runs import RunRecord

KEPT = [{"kind": k, "of": of, "kept": n, "unknown": 0} for k, of, n in (
    ("feature", 7, 7), ("dependency", 95, 95), ("number", 30, 30), ("selection rule", 0, 0))]
MADE = {
    "available": True, "prt": "C:/p/cold.prt", "verified": True, "code": "", "level": 3,
    "label": "verified feasible", "message": "level 3: 7 of 7 features are the same objects",
    "report": "C:/p/cold_history",
    "summary": {
        "kept": KEPT, "largest_mm": 0.0627, "remarks": ["S4 could not be decided"],
        "numbers": [{"name": "Ro", "before": 60.0, "after": 60.18, "formula": None},
                    {"name": "Rb", "before": 46.0, "after": 46.182, "formula": "Ro-e"}],
        "replaced_faces": [{"feature": "COLD_FACE_4", "made_by": "BLANK",
                            "share_of_surface": 0.12}],
        "drivers": {"drivers": [{"name": "T", "result": "masked"},
                                {"name": "Ro", "result": "kept"}]},
    },
}  # fmt: skip


def test_the_command_names_the_job_and_what_may_be_edited():
    request = HistoryRequest("a.prt", "b.prt", (1, 2), ("Rb", "HOLES"))
    cmd = history_command(request, "job", "hot.step", "n.csv")
    cmd = cmd[cmd.index("nx-history") :]
    assert cmd == ["nx-history", "--part", "a.prt", "--result", "job", "--reference", "hot.step",
                   "--nodes", "n.csv", "--out", "b.prt", "--levels", "12", "--protect", "Rb",
                   "--protect", "HOLES"]  # fmt: skip


def test_a_made_part_is_told_with_what_was_kept_changed_and_lost():
    out = history_outcome(0, "stage: x\n" + json.dumps(MADE))
    assert (out.ok, out.state, out.prt) == (True, "success", str(Path("C:/p/cold.prt")))
    assert "largest distance 0.063 mm" in out.summary
    for words in ("The original file was not changed", "features 7/7, dependencies 95/95",
                  "Ro: 60 -> 60.18", "Rb: 46 -> 46.182 (by its formula Ro-e)",
                  "COLD_FACE_4: a face of BLANK, 12.0% of the surface",
                  "T has no effect any more", "Note: S4 could not be decided",
                  "Report: C:/p/cold_history"):  # fmt: skip
        assert words in out.detail
    assert "selection rules" not in out.detail  # there were none


def test_a_part_beside_a_locked_one_says_where_it_is():
    data = {**MADE, "prt": "C:/p/cold (1).prt", "code": "target_locked",
            "earlier_part": "C:/p/cold.prt", "hint": "Close it in NX."}  # fmt: skip
    out = history_outcome(3, json.dumps(data))
    assert (out.ok, out.state) == (True, "inconclusive")
    assert "saved as cold (1).prt: cold.prt is in use" in out.summary
    assert "Close it in NX." in out.detail


def test_a_refusal_gives_its_reason_face_by_face_and_leaves_the_result():
    face = {"face": 4, "kind": "plane", "miss_mm": 0.3, "verdict": "excluded in domain",
            "witness": {"said": "no plane comes nearer than 0.143 mm"}}  # fmt: skip
    data = {"available": True, "prt": None, "code": "not_reached", "message": "it stays 0.3 mm off",
            "label": "excluded in domain", "hint": "Export the solid.",
            "report": "C:/p/cold_history", "summary": {"open_faces": [face]}}  # fmt: skip
    out = history_outcome(1, json.dumps(data))
    assert (out.ok, out.state) == (False, "failed")
    assert out.summary == "NX history not edited: it stays 0.3 mm off"
    for words in ("face 4 (plane) stays 0.300 mm off", "no plane comes nearer than 0.143 mm",
                  "The Mode 3 result is unchanged.", "Export the solid."):  # fmt: skip
        assert words in out.detail


def test_cancelled_and_broken_answers():
    cancelled = {"available": True, "prt": None, "code": "cancelled", "message": "x"}
    assert history_outcome(1, json.dumps(cancelled)).state == "cancelled"
    assert history_outcome(None, "cancelled: ").state == "cancelled"
    assert history_outcome(None, "timed out after 9000 s: ").state == "failed"
    assert "no result" in history_outcome(1, "Traceback").summary


@pytest.fixture
def part(tmp_path):
    (path := tmp_path / "hot.prt").write_bytes(b"x")
    return path


def test_the_dialog_starts_only_with_a_part_another_target_and_a_level(qapp, tmp_path, part):
    picked = {"part": str(part), "out": str(tmp_path / "other.prt")}
    dialog = HistoryDialog(str(tmp_path / "cold.prt"), pick=lambda what, start: picked[what])
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    assert "original NX part" in dialog.trouble.text()
    dialog.browse("part")
    assert ok.isEnabled()
    dialog.out.setText(str(part))
    assert not ok.isEnabled()
    assert "never overwritten" in dialog.trouble.text()
    dialog.browse("out")
    for box in dialog.levels.values():
        box.setChecked(False)
    assert "at least one kind" in dialog.trouble.text()
    dialog.levels[1].setChecked(True)
    dialog.protected.setText(" Rb, HOLES ,")
    assert dialog.request() == HistoryRequest(picked["part"], picked["out"], (1,), ("Rb", "HOLES"))


@pytest.fixture
def window(qapp, tmp_path):
    """The main window with a finished Mode 3 run that needs no computation."""
    w = MainWindow(persist_layout=False, confirm_unsaved=False)
    folder = tmp_path / "job"
    (folder / "outputs").mkdir(parents=True)
    for name in ("report.json", "report.md", "outputs/result.step"):
        (folder / name).write_text("{}")
    request = JobRequest(3, str(tmp_path / "hot.step"), str(tmp_path / "n.csv"), "standard")
    record = RunRecord(1, request, "", request.data_file, "success")
    record.result = SimpleNamespace(outputs={"step": str(folder / "outputs" / "result.step"),
                                             "report": str(folder / "report.json")},
                                    issues=(), status=SimpleNamespace(value="success"))  # fmt: skip
    w.runs.append(record)
    w._active = 1
    w.nx_path = Path("run_journal.exe")
    w.update_state()
    yield w
    if w._nx_thread is not None:
        w._nx_thread.cancel()
        w._nx_thread.wait(20_000)
    w.close()
    w.deleteLater()


def test_the_action_needs_nx_and_an_unedited_mode_3_result(window):
    record = window.runs[0]
    assert window.nx_history_action.isEnabled()
    window.nx_path = None
    window.update_state()
    assert not window.nx_history_action.isEnabled()
    assert "NX was not found" in window.nx_history_action.toolTip()
    window.nx_path = Path("run_journal.exe")
    record.edits, record.edit_pos = [{}, {"step": record.result.outputs["step"]}], 1
    window.update_state()
    assert not window.nx_history_action.isEnabled()
    assert "repair workspace" in window.nx_history_action.toolTip()
    record.edits, record.edit_pos = [], 0
    record.request = JobRequest(1, "", "a.stl", "standard")
    window.update_state()
    assert not window.nx_history_action.isEnabled()
    assert "Mode 3" in window.nx_history_action.toolTip()


def test_the_adapter_gets_the_run_and_its_answer_is_kept_with_the_run(
    window, tmp_path, part, monkeypatch
):
    asked = []

    def stub(request, *files):
        asked.append((request, *files))
        return [sys.executable, "-c", f"print({json.dumps(json.dumps(MADE))})"]

    monkeypatch.setattr("reshape_gui.nxhistory.history_command", stub)
    request = HistoryRequest(str(part), str(tmp_path / "cold.prt"))
    assert window.edit_nx_history(request)
    assert window.cancel_action.isEnabled()
    assert not window.nx_history_action.isEnabled()
    assert window._nx_thread.wait(30_000)
    for _ in range(3):
        QApplication.processEvents()
    run = window.runs[0]
    assert asked == [(request, str(tmp_path / "job"), str(tmp_path / "hot.step"),
                      str(tmp_path / "n.csv"))]  # fmt: skip
    assert run.nx_history["state"] == "success"
    assert run.nx_history["report"] == "C:/p/cold_history"
    assert "Ro: 60 -> 60.18" in window.bottom.log.toPlainText()
    assert window.nx_history_action.isEnabled()
    assert part.read_bytes() == b"x"


def test_a_request_that_cannot_work_starts_nothing(window, part):
    assert not window.edit_nx_history(HistoryRequest(str(part), str(part)))
    assert window._nx_thread is None
