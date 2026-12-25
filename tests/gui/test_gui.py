# ruff: noqa: PT018
"""GUI tests (offscreen): window, tree and property panel, project files, runs end to end with a
live event loop, cancel, the deviation worker, exports and the viewer scene state."""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from reshape_gui import icons, scene
from reshape_gui.app import MainWindow
from reshape_gui.exports import NxExportThread, nx_outcome
from reshape_gui.jobs import FieldThread
from reshape_gui.legend import ContourScale
from reshape_gui.project import Project, ProjectError
from reshape_gui.summary import best_tier, deciding_criterion, summary_lines, verdict_rows
from reshape_gui.workers import run_command


def _spin_until(signal, timeout_ms: int) -> dict:
    """Spin the event loop until ``signal`` fires; count 20 ms timer ticks meanwhile."""
    loop = QEventLoop()
    stats = {"ticks": 0, "timed_out": False}
    ticker = QTimer()
    ticker.setInterval(20)
    ticker.timeout.connect(lambda: stats.__setitem__("ticks", stats["ticks"] + 1))
    guard = QTimer()
    guard.setSingleShot(True)

    def _timeout():
        stats["timed_out"] = True
        loop.quit()

    guard.timeout.connect(_timeout)
    signal.connect(loop.quit)
    ticker.start()
    guard.start(timeout_ms)
    loop.exec()
    ticker.stop()
    guard.stop()
    return stats


def _wait_for_job(window: MainWindow, timeout_ms: int = 150_000) -> dict:
    return _spin_until(window.job_finished, timeout_ms)


@pytest.fixture
def window(qapp):
    w = MainWindow(persist_layout=False, confirm_unsaved=False)
    yield w
    if w.running:
        w.cancel_run()
        w._thread.wait(20000)
    for thread in (w._field_thread, w._nx_thread):
        if thread is not None:
            thread.cancel()
            thread.wait(20000)
    w.close()
    w.deleteLater()


def _set_mode(window, mode: int) -> None:
    window.project.mode = mode
    window.refresh_all()


def _mode3(window, case_files, tmp_path, name="out"):
    window.open_input("reference", str(case_files["step"]))
    window.open_input("nodal", str(case_files["csv"]))
    window.project.direction = "cold_to_hot"
    window.project.tier = "coarse"
    window.project.output_dir = str(tmp_path / name)


# ----- window, tree, properties ------------------------------------------------------------------
def test_window_builds(window):
    titles = window.tree.titles()
    assert {
        "project",
        "inputs",
        "in:reference",
        "in:mesh",
        "in:nodal",
        "mode",
        "settings",
        "results",
    } <= set(titles)
    assert not window.run_action.isEnabled()
    assert not window.cancel_action.isEnabled()
    assert window.viewer.placeholder is not None  # offscreen: no OpenGL viewer
    assert not window.viewer.has_viewer
    assert window.windowTitle() == "ReShape - Untitled"
    assert not window.bottom.collapsed
    assert window.main_toolbar.iconSize().width() == 16
    menus = [a.text() for a in window.menuBar().actions()]
    assert menus == ["&File", "&Run", "&View", "&Help"]
    assert not window.export_nx_action.isEnabled()


def test_every_icon_renders(qapp):
    for name in icons.NAMES:
        icon = icons.icon(name)
        assert not icon.pixmap(16, 16).isNull(), name
        assert not icon.pixmap(16, 16, icons.QIcon.Mode.Disabled).isNull(), name
    assert not icons.application_icon().isNull()
    assert not icons.hidden("t_solid").pixmap(16, 16).isNull()
    # the viewer actions all have an icon of the set
    assert all(
        not a.icon().isNull() for a in MainWindow(persist_layout=False).viewer.actions.values()
    )


def test_tree_and_property_panel_follow_the_selection(window, case_files):
    pp = window.properties
    window.tree.select("settings")
    assert pp.current == "settings" and "tier" in pp.editors and "semantics" in pp.editors
    window.tree.select("mode")
    assert pp.current == "mode" and pp.editors["mode3"].isChecked()
    window.open_input(
        "reference", str(case_files["step"])
    )  # selects the node and shows its file info
    assert window.tree.current_id == "in:reference" and pp.current == "in:reference"
    assert pp.title.text() == "Reference CAD"
    page_text = " ".join(label.text() for label in pp.page.findChildren(type(pp.title)))
    assert "part.step" in page_text and "Faces" in page_text and "Volume" in page_text
    window.open_input("nodal", str(case_files["csv"]))
    page_text = " ".join(label.text() for label in pp.page.findChildren(type(pp.title)))
    assert "Nodes" in page_text and "Max displacement" in page_text
    window.tree.select("project")
    assert pp.current == "project"
    assert window.tree.titles()["in:reference"].startswith("Reference CAD: part.step")


def test_settings_editors_change_the_project(window):
    window.tree.select("settings")
    window.properties.editors["tier"].setCurrentText("high")
    assert window.project.tier == "high"
    assert window.dirty and window.windowTitle().endswith("*")
    assert window.tree.titles()["settings"] == "Settings (high)"
    window.properties.editors["direction"].setCurrentText("hot_to_cold")
    assert window.project.direction == "hot_to_cold"
    window.project.mode = 2
    window.tree.select("mode")
    window.tree.select("settings")
    assert "register" in window.properties.editors and "semantics" not in window.properties.editors
    window.project.mode = 1
    window.tree.select("mode")
    window.tree.select("settings")
    assert "design_intent" in window.properties.editors


def test_mode_choice_changes_the_required_inputs(window, case_files, mesh_files):
    window.tree.select("mode")
    window.properties.editors["mode2"].setChecked(True)
    loop = QEventLoop()
    QTimer.singleShot(100, loop.quit)
    loop.exec()
    assert window.project.mode == 2
    assert window.tree.titles()["mode"].startswith("Mode 2")
    window.open_input("reference", str(case_files["step"]))
    assert not window.run_action.isEnabled()  # the mesh is missing
    window.open_input("mesh", str(mesh_files["deformed"]))
    assert window.run_action.isEnabled()
    request = window.build_request()
    assert request.mode == 2 and request.register is False
    window.project.register = True
    assert window.build_request().register is True


def test_inputs_follow_the_mode_and_are_kept(window, case_files, mesh_files):
    from reshape_gui.tree import DISABLED_COLOUR

    # Mode 3 (the default) does not use a mesh: refused, its controls disabled
    assert not window.open_input("mesh", str(mesh_files["part"]))
    assert window.project.mesh == "" and window.project.mode == 3
    assert (
        not window.open_mesh_action.isEnabled()
        and "does not use" in window.open_mesh_action.toolTip()
    )
    assert window.open_reference_action.isEnabled() and window.open_nodal_action.isEnabled()
    _set_mode(window, 1)
    assert window.mode_combo.currentIndex() == 0
    assert not window.open_reference_action.isEnabled() and window.open_mesh_action.isEnabled()
    assert window.open_input("mesh", str(mesh_files["part"]))
    assert window.run_action.isEnabled()
    request = window.build_request()
    assert request.mode == 1 and request.reference == ""
    window.project.design_intent = True
    assert window.build_request().design_intent
    # back to Mode 3: the mesh is kept, greyed, its Open button disabled
    window.mode_combo.setCurrentIndex(2)
    QApplication.processEvents()
    assert window.project.mode == 3 and window.project.mesh == str(mesh_files["part"])
    item = window.tree._items["in:mesh"]
    assert item.foreground().color().name().upper() == DISABLED_COLOUR.upper()
    window.tree.select("in:mesh")
    assert not window.properties.editors["button:open:mesh"].isEnabled()
    assert not window.run_action.isEnabled()
    window.open_input("reference", str(case_files["step"]))
    window.open_input("nodal", str(case_files["csv"]))
    assert window.run_action.isEnabled()


def test_run_needs_readable_inputs(window, case_files, tmp_path):
    window.open_input("reference", str(case_files["step"]))
    bad = tmp_path / "bad.csv"
    bad.write_text("not, a, nodal, file\n1, 2\n")
    window.project.nodal = str(bad)
    window.update_state()
    assert not window.run_action.isEnabled()
    assert "cannot be read" in window.run_action.toolTip()


def test_run_needs_existing_input_files(window, case_files, tmp_path):
    assert not window.run_action.isEnabled()
    window.open_input("reference", str(case_files["step"]))
    assert not window.run_action.isEnabled()
    window.project.nodal = str(tmp_path / "missing.csv")
    window.update_state()
    assert not window.run_action.isEnabled()
    assert "Nodal field" in window.run_action.toolTip()
    window.project.nodal = str(case_files["csv"])
    window.update_state()
    assert window.run_action.isEnabled()


# ----- project files ------------------------------------------------------------------------------
def test_project_save_load_round_trip(window, case_files, mesh_files, tmp_path):
    _mode3(window, case_files, tmp_path)
    window.project.mesh = str(mesh_files["deformed"])
    window.project.semantics = "converged_inverse"
    window.project.register = True
    target = tmp_path / "proj" / "case"
    target.parent.mkdir()
    assert window.save_project_as(str(target))
    saved = target.with_suffix(".rsproj")
    assert saved.is_file() and not window.dirty
    assert window.windowTitle() == "ReShape - case.rsproj"
    text = saved.read_text(encoding="utf-8")
    assert '"format": "reshape-project"' in text
    loaded = Project.load(saved)
    for name in (
        "mode",
        "reference",
        "mesh",
        "nodal",
        "tier",
        "semantics",
        "direction",
        "register",
        "output_dir",
    ):
        assert getattr(loaded, name) == getattr(window.project, name), name
    window.project.tier = "ultra"
    assert window.dirty
    assert window.open_project(str(saved))
    assert window.project.tier == "coarse" and window.project.mode == 3 and not window.dirty
    assert window.tree.titles()["project"] == "case.rsproj"


def test_project_files_use_relative_paths_and_reject_garbage(tmp_path):
    (tmp_path / "data").mkdir()
    ref = tmp_path / "data" / "a.step"
    ref.write_text("x")
    p = Project(reference=str(ref), mode=2, mesh=str(ref))
    p.save(tmp_path / "p.rsproj")
    assert '"data/a.step"' in (tmp_path / "p.rsproj").read_text(encoding="utf-8")
    moved = tmp_path / "moved"
    moved.mkdir()
    (tmp_path / "p.rsproj").rename(moved / "p.rsproj")
    assert Project.load(moved / "p.rsproj").reference == str((moved / "data" / "a.step").resolve())
    bad = tmp_path / "bad.rsproj"
    bad.write_text("{not json")
    with pytest.raises(ProjectError):
        Project.load(bad)
    bad.write_text('{"format": "other"}')
    with pytest.raises(ProjectError):
        Project.load(bad)
    bad.write_text(
        '{"format": "reshape-project", "version": 1, "mode": 3, "settings": {"tier": "nope"}}'
    )
    with pytest.raises(ProjectError):
        Project.load(bad)


def test_new_project_clears_the_session(window, case_files):
    window.open_input("reference", str(case_files["step"]))
    window.new_project()
    assert window.project.reference == "" and not window.runs and not window.dirty


# ----- runs ---------------------------------------------------------------------------------------
def test_mode3_run_end_to_end_keeps_the_event_loop_alive(window, case_files, tmp_path):
    _mode3(window, case_files, tmp_path)
    window.run_action.trigger()
    assert window.running and window.cancel_action.isEnabled()
    assert not window.run_action.isEnabled()
    assert window.tree.current_id == "run:1"
    stats = _wait_for_job(window)
    assert not stats["timed_out"]
    assert stats["ticks"] >= 10, stats  # the GUI thread kept processing events
    record = window.runs[0]
    assert record.result.status.value == "success", window.bottom.log.toPlainText()
    assert window.tree.titles()["run:1"] == "Run 1: mode 3, success"
    assert {"run:1:solid", "run:1:report", "run:1:issues"} <= set(window.tree.node_ids())
    text = " ".join(
        label.text() for label in window.properties.page.findChildren(type(window.properties.title))
    )
    assert "success" in text and "S1" in text and "Best tier passed" in text
    assert window.bottom.bar.value() == 1000
    assert "start: run 1" in window.bottom.log.toPlainText()
    assert window.run_action.isEnabled() and not window.cancel_action.isEnabled()
    assert window.export_step_action.isEnabled() and window.report_action.isEnabled()
    state = window.viewer.state()
    assert state["reference"][0] and state["result"][0] and state["deformed"][0]
    assert not window.viewer.overlay and window.viewer.layer_visible("result")
    assert not window.viewer.contour  # standard shaded geometry is the default
    assert window.viewer.is_hidden("reference")  # the result lies on it: hidden for a new result
    assert window.viewer.legend_scale() is None  # no contour mode: no legend
    # the nodal deviation field is computed in a worker process; the event loop keeps ticking
    if window._field_thread is not None:
        stats = _spin_until(window.field_finished, 120_000)
        assert not stats["timed_out"] and stats["ticks"] >= 5, stats
    assert record.field_state == "ready", record.field_state
    assert record.field.kind == "displacement" and record.field.maximum > 0
    assert window.viewer.state()["deviation"][0] and not window.viewer.layer_visible("deviation")
    window.viewer.set_layer_visible("deviation", True)
    scale = window.viewer.legend_scale()
    assert scale.title.startswith("|Displacement|")
    assert scale.low == pytest.approx(float(record.field.values.min()))
    assert scale.high == pytest.approx(float(record.field.values.max()))
    window.viewer.set_layer_visible("deviation", False)
    window.tree.select("run:1:solid")
    assert window.properties.current == "run:1:solid"
    assert "visible" in window.properties.editors
    target = tmp_path / "copy.step"
    assert window.export_step(str(target))
    assert target.stat().st_size == record.step.stat().st_size
    assert window.export_result("brep", str(tmp_path / "copy.brep"))
    assert (tmp_path / "copy.brep").stat().st_size > 0
    # hide / show / show only from the tree, kept by object id
    window._on_tree_action("hide", ["in:reference"])
    assert window.viewer.is_hidden("reference") and window.tree.is_hidden("in:reference")
    window._on_tree_action("show_only", ["run:1:solid"])
    assert window.viewer.is_hidden("deformed") and window.viewer.is_shown("result")
    window.properties.editors["visible"].setChecked(False)
    assert window.viewer.is_hidden("result")
    window._on_tree_action("show_all", [])
    assert all(window.viewer.is_shown(o) for o in ("reference", "deformed", "result"))
    window._on_tree_action("hide", ["in:nodal"])
    window._show_result_in_viewer(record, defaults=False)  # reloading the result keeps the states
    assert window.viewer.is_hidden("deformed")
    assert multiprocessing.active_children() == []  # no worker left behind


def test_cancel_ends_the_job_cancelled(window, case_files, tmp_path):
    _mode3(window, case_files, tmp_path, "out_cancel")
    window.project.tier = "standard"
    window.run_action.trigger()
    window.cancel_action.trigger()
    assert not window.cancel_action.isEnabled()
    stats = _wait_for_job(window, 90_000)
    assert not stats["timed_out"]
    record = window.runs[0]
    assert record.status == "cancelled"
    assert "CANCELLED.REQUESTED" in window.bottom.issue_codes()
    assert window.state_text().startswith("Run 1: cancelled")
    assert not window.running and window.run_action.isEnabled()
    assert multiprocessing.active_children() == []


def test_mode1_run_end_to_end_with_deviation_contour(window, mesh_files, tmp_path):
    _set_mode(window, 1)
    window.open_input("mesh", str(mesh_files["part"]))
    window.project.tier = "coarse"
    window.project.output_dir = str(tmp_path / "out1")
    window.run_action.trigger()
    stats = _wait_for_job(window, 200_000)
    assert not stats["timed_out"] and stats["ticks"] >= 10
    record = window.runs[0]
    assert record.request.mode == 1
    assert record.status in ("success", "inconclusive"), window.bottom.log.toPlainText()
    assert record.step is not None
    stats = _spin_until(window.field_finished, 120_000)
    assert not stats["timed_out"], record.field_state
    assert record.field_state == "ready" and record.field.kind == "distance"
    assert record.field.p95_abs < 0.5  # the reconstruction lies near the STL it came from
    assert window.viewer.state()["deviation"] == (True, False)  # shaded by default
    assert window.viewer.is_hidden("deformed")  # the STL the result lies on
    assert window.viewer.legend_scale() is None  # no contour shown: no legend
    window.viewer.set_layer_visible("deviation", True)
    scale = window.viewer.legend_scale()
    assert scale.title.startswith("Signed distance")
    if scale.constant:  # the reconstruction is within 0.1 um of the STL everywhere
        assert "(constant)" in " ".join(scale.labels())
    else:
        assert scale.labels()[0].endswith("Min") and scale.labels()[-1].endswith("Max")
    assert multiprocessing.active_children() == []


def test_mode2_run_shows_the_deformed_mesh_over_the_result(
    window, case_files, mesh_files, tmp_path
):
    _set_mode(window, 2)
    window.open_input("reference", str(case_files["step"]))
    window.open_input("mesh", str(mesh_files["deformed"]))
    window.project.tier = "coarse"
    window.project.output_dir = str(tmp_path / "out2")
    window.run_action.trigger()
    stats = _wait_for_job(window, 200_000)
    assert not stats["timed_out"]
    record = window.runs[0]
    assert record.request.mode == 2 and record.step is not None, window.bottom.log.toPlainText()
    state = window.viewer.state()
    assert state["deformed"] == (True, False) and state["result"] == (True, True)
    assert window.viewer.is_hidden("reference")  # the inputs the result lies on, hidden
    window._on_tree_action("show", ["in:mesh"])
    assert window.viewer.state()["deformed"] == (True, True)
    assert not window.viewer.overlay
    _spin_until(window.field_finished, 120_000)
    assert record.field_state == "ready"


# ----- workers and exports ------------------------------------------------------------------------
def test_field_thread_times_out_and_reaps_its_process(qapp, case_files):
    thread = FieldThread(str(case_files["step"]), nodal_file=str(case_files["csv"]), timeout_s=0.05)
    messages = []
    thread.failed.connect(messages.append)
    thread.start()
    assert thread.wait(60_000)
    QApplication.processEvents()  # the signal is queued to this thread
    assert messages and "timed out" in messages[0]
    assert multiprocessing.active_children() == []


def test_field_thread_cancel(qapp, case_files):
    thread = FieldThread(str(case_files["step"]), nodal_file=str(case_files["csv"]))
    messages = []
    thread.failed.connect(messages.append)
    thread.start()
    thread.cancel()
    assert thread.wait(60_000)
    QApplication.processEvents()  # the signal is queued to this thread
    assert messages == ["cancelled"]
    assert multiprocessing.active_children() == []


def test_field_thread_reports_an_error(qapp, tmp_path):
    thread = FieldThread(str(tmp_path / "missing.step"), nodal_file=str(tmp_path / "missing.csv"))
    messages = []
    thread.failed.connect(messages.append)
    thread.start()
    assert thread.wait(60_000)
    QApplication.processEvents()  # the signal is queued to this thread
    assert messages and "Error" in messages[0]


def test_run_command_hard_timeout_and_cancel():
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    code, text = run_command(sleeper, 0.5)
    assert code is None and "timed out" in text
    code, text = run_command(sleeper, 30, is_cancelled=lambda: True)
    assert code is None and "cancelled" in text
    code, text = run_command([sys.executable, "-c", "print('ok')"], 30)
    assert code == 0 and text.strip() == "ok"


def test_export_nx_is_disabled_without_nx_and_runs_the_adapter_with_it(
    window, case_files, tmp_path, monkeypatch
):
    _mode3(window, case_files, tmp_path, "out_nx")
    window.run_action.trigger()
    _wait_for_job(window)
    assert window.runs[0].step is not None
    window.nx_path = None
    window.update_state()
    assert not window.export_nx_action.isEnabled()
    assert "NX was not found" in window.export_nx_action.toolTip()
    record = {"available": True, "prt": "part.prt", "verified": True, "checks": {"remarks": []},
              "record": {}, "message": "1 solid, 7 faces"}  # fmt: skip
    stub = [sys.executable, "-c", f"print({json.dumps(json.dumps(record))})"]
    monkeypatch.setattr("reshape_gui.exports.nx_command", lambda *a, **k: stub)
    window.nx_path = Path("run_journal.exe")
    window.update_state()
    assert window.export_nx_action.isEnabled() and window.export_nx_features_action.isEnabled()
    assert window.export_nx(str(tmp_path / "part.prt"))
    assert window.cancel_action.isEnabled()  # Cancel stops a running NX export
    assert window._nx_thread.wait(30_000)
    QApplication.processEvents()
    QApplication.processEvents()
    log = window.bottom.log.toPlainText()
    assert "imported solid (not parametric), verified" in log, log
    assert "Verified: 1 solid, 7 faces" in log


def test_nx_outcome_of_an_imported_solid_says_what_is_known_of_it():
    part = {"available": True, "prt": "a.prt", "verified": True, "record": {},
            "checks": {"remarks": ["the part is only 0.4 mm large"]},
            "message": "1 solid, 6 faces"}  # fmt: skip
    out = nx_outcome(0, json.dumps(part), features=False)
    assert (out.ok, out.kind, out.state) == (True, "imported solid", "success")
    assert "not parametric" in out.summary
    assert "only 0.4 mm large" in out.detail and "Move Face" in out.detail
    open_ = {**part, "verified": None, "message": "1 solid; the volume is known to 3 %"}
    out = nx_outcome(3, json.dumps(open_), features=False)
    assert (out.ok, out.state) == (True, "inconclusive")
    assert "not fully checked" in out.summary and "Verified" not in out.detail


def test_nx_outcome_of_a_part_beside_a_locked_one_says_where_it_is():
    part = {"available": True, "prt": "C:/a_new1.prt", "verified": True, "record": {},
            "checks": {"remarks": []}, "code": "target_locked", "earlier_part": "C:/a.prt",
            "hint": "Close it in the program that has it open.",
            "message": "C:/a.prt is in use: the new part is C:/a_new1.prt"}  # fmt: skip
    for features in (False, True):
        out = nx_outcome(3, json.dumps(part), features=features)
        assert (out.ok, out.state, out.prt) == (True, "inconclusive", "C:/a_new1.prt")
        assert out.summary.endswith("verified, saved as a_new1.prt: a.prt is in use")
        assert "Close it in the program" in out.detail


def test_nx_outcome_of_a_failure_says_why_what_to_do_and_what_is_left():
    failed = {"available": True, "prt": None, "verified": False, "checks": {}, "record": {},
              "code": "target_locked", "message": "cannot replace C:/a.prt: in use",
              "hint": "Close it in the program that has it open.", "earlier_part": "C:/a.prt",
              "log_folder": "C:/logs/nx/1"}  # fmt: skip
    for features in (False, True):
        out = nx_outcome(1, "stage: starting NX\n" + json.dumps(failed), features=features)
        assert (out.ok, out.state, out.prt) == (False, "failed", None)
        assert out.summary == "NX export failed: cannot replace C:/a.prt: in use"
        for told in ("Close it in the program", "C:/a.prt was left as it was", "C:/logs/nx/1"):
            assert told in out.detail
    out = nx_outcome(1, json.dumps({**failed, "code": "cancelled"}), features=False)
    assert (out.summary, out.state) == ("NX export cancelled", "cancelled")
    missing = {"available": False, "prt": None, "code": "nx_not_found", "hint": "Install NX",
               "message": "Siemens NX was not found on this computer"}  # fmt: skip
    out = nx_outcome(3, json.dumps(missing), features=False)
    assert "was not found" in out.summary and "Install NX" in out.detail


ADAPTER = """
import json, os, sys, time
print("stage: starting NX", file=sys.stderr, flush=True)
wish = sys.argv[sys.argv.index("--cancel-file") + 1]
while not os.path.exists(wish):
    time.sleep(0.05)
print(json.dumps({"available": True, "prt": None, "code": "cancelled", "message": "cancelled"}))
"""


def test_cancel_lets_the_adapter_end_nx_and_clean_up(qapp, tmp_path, monkeypatch):
    stub = [sys.executable, "-c", ADAPTER]
    monkeypatch.setattr("reshape_gui.exports.nx_command", lambda *a, **k: stub)
    thread, got = NxExportThread("a.step", str(tmp_path / "a.prt")), []
    thread.finished_export.connect(got.append)
    thread.start()
    deadline = time.monotonic() + 30
    while not thread.stage and time.monotonic() < deadline:
        time.sleep(0.02)
    assert thread.stage == "starting NX"
    thread.cancel()
    assert thread.wait(30_000)
    QApplication.processEvents()
    assert [o.state for o in got] == ["cancelled"]


def test_nx_outcome_names_what_was_built():
    base = {"name": "Base", "kind": "extrude", "way": "Extrude", "numbers": {"Base_Height": 12.5},
            "sketch": {"dimensions": {"Base_Width": 40.0}}}  # fmt: skip
    hole = {"name": "Hole_1", "kind": "hole", "way": "Hole", "numbers": {"Hole_1_Diameter": 6.0}}
    native = {"available": True, "prt": "a.prt", "verified": True, "native": True,
              "record": {"features": [base, hole, {**hole, "name": "Hole_2"}],
                         "edits": {"refused": {"Hole_1_Diameter +0.06": "it breaks out"},
                                   "idle": ["Base_Height"]}},
              "message": "3 features", "checks": {"remarks": []}}  # fmt: skip
    out = nx_outcome(0, json.dumps(native), features=True)
    assert out.ok and out.kind == "native feature tree" and out.state == "success"
    assert "native, editable feature tree (Extrude base + 2 features), verified" in out.summary
    assert "  Base: Extrude, Height 12.5, Width 40" in out.detail
    assert "NX does not accept Hole_1_Diameter +0.06 (it breaks out)" in out.detail
    assert "Changing Base_Height has no effect on the part now: a side" in out.detail
    body = {"name": "Body", "kind": "imported_body", "way": "imported body (solid)", "numbers": {}}
    hybrid = {**native, "record": {"features": [body, hole]}}
    out = nx_outcome(0, json.dumps(hybrid), features=True)
    assert out.ok and out.kind == "imported body with features"
    assert "the base is not parametric" in out.summary and "editable" not in out.summary


def test_nx_outcome_without_the_features_that_were_asked_for_is_no_success():
    plain = {"available": True, "prt": "a.prt", "verified": True, "native": False, "record": {},
             "message": "the part holds the solid", "checks": {
                 "without_features": "NX could not build Blend_1", "remarks": []}}  # fmt: skip
    out = nx_outcome(3, json.dumps(plain), features=True)
    assert (out.ok, out.kind, out.state) == (True, "imported solid only", "inconclusive")
    assert "without features (NX could not build Blend_1), verified" in out.summary
    assert "C:/logs/nx/1" in nx_outcome(3, json.dumps({**plain, "log_folder": "C:/logs/nx/1"}),
                                        features=True).detail  # fmt: skip
    assert "editable" not in out.summary
    assert not nx_outcome(3, json.dumps({"available": False}), features=False).ok
    assert "cancelled" in nx_outcome(None, "cancelled: ", features=True).summary


# ----- layout -------------------------------------------------------------------------------------
def test_bottom_panel_collapses_to_a_strip_and_back(window):
    window.show()
    QApplication.processEvents()
    window.bottom.set_collapsed(True)
    assert window.bottom.collapsed and not window.bottom.stack.isVisible()
    assert not window.panel_action.isChecked()
    assert window.bottom.maximumHeight() < 40
    window.panel_action.trigger()
    assert not window.bottom.collapsed and window.bottom.stack.isVisible()
    window.bottom.show_view("issues")
    assert window.bottom.stack.currentIndex() == 1


def test_layout_is_saved_and_restored(qapp, tmp_path):
    from PySide6.QtCore import QSettings

    store = QSettings(str(tmp_path / "layout.ini"), QSettings.Format.IniFormat)
    a = MainWindow(persist_layout=True, settings=store, confirm_unsaved=False)
    a.show()
    a.workspace.setSizes([500, 800])
    a.bottom.set_collapsed(True)
    a.save_layout()
    a.close()
    b = MainWindow(persist_layout=True, settings=store, confirm_unsaved=False)
    assert b.bottom.collapsed
    assert store.value("layout/geometry") is not None
    assert len(store.value("layout/splitters")) == len(b.splitters)
    b.reset_layout()
    assert not b.bottom.collapsed
    b.close()


# ----- viewer scene state and display helpers -----------------------------------------------------
def test_viewer_scene_state_and_toggles(qapp, part_shape):
    from reshape_gui.viewer import ViewerPanel

    v = ViewerPanel()
    assert v.state()["reference"] == (False, False)
    assert not v.actions["reference"].isEnabled() and not v.actions["overlay"].isEnabled()
    v.set_shape("reference", part_shape)
    assert v.state()["reference"] == (True, True) and v.actions["reference"].isEnabled()
    v.set_layer_visible("reference", False)
    assert v.state()["reference"] == (True, False) and not v.actions["reference"].isChecked()
    v.set_shape("result", part_shape)
    assert v.actions["overlay"].isEnabled()
    v.set_overlay(True)
    assert v.overlay and v.layer_visible("reference")
    v.set_display_mode("wireframe")
    assert v.display_mode == "wireframe" and v.actions["wireframe"].isChecked()
    v.set_glass(True)
    assert v.actions["transparency"].isChecked()
    import numpy as np

    pts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tri = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    v.set_deviation(pts, tri, np.zeros(4, int), np.array([-0.2, 0.0, 0.1, 0.3]), "Distance")
    assert not v.layer_visible("deviation") and v.legend_scale() is None  # off by default
    v.set_layer_visible("deviation", True)
    scale = v.legend_scale()
    assert v.layer_visible("deviation")
    assert (scale.low, scale.high) == pytest.approx((-0.2, 0.3))
    v.set_layer_visible("result", False)
    assert v.legend_scale() is None  # the contour is the result's surface: hidden with it
    v.clear("result")
    assert not v.overlay and v.state()["result"] == (False, False)
    assert v.save_screenshot("x.png") is False  # no OpenGL view offscreen


def test_viewer_bodies_hide_show_and_keep_their_state(qapp):
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.TopoDS import TopoDS_Compound

    from reshape_gui.viewer import ViewerPanel

    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, BRepPrimAPI_MakeBox(10, 10, 10).Shape())
    builder.Add(comp, BRepPrimAPI_MakeBox(gp_Pnt(20, 0, 0), 5, 5, 5).Shape())
    v = ViewerPanel()
    v.set_shape("reference", comp)
    v.set_shape("result", BRepPrimAPI_MakeBox(3, 3, 3).Shape())
    assert v.object_ids() == ["reference", "reference#1", "reference#2", "result"]
    v.set_visible(["reference#2"], False)
    assert v.is_hidden("reference#2") and v.is_shown("reference#1") and v.layer_visible("reference")
    v.set_shape("reference", comp)  # reloaded: the hidden body stays hidden
    assert v.is_hidden("reference#2")
    v.show_only(["reference#1"])
    assert v.is_shown("reference#1") and v.is_hidden("reference#2") and v.is_hidden("result")
    v.hide_all()
    assert not any(v.is_shown(o) for o in v.object_ids())
    v.set_visible(["reference#2"], True)  # a body of a hidden object: that body only
    assert v.is_shown("reference#2") and v.is_hidden("reference#1") and v.is_hidden("result")
    v.show_all()
    assert all(v.is_shown(o) for o in v.object_ids())
    assert v.body_count("reference") == 2 and v.body_shape("reference#2") is not None


def test_contour_scale_labels_and_bands():
    s = ContourScale.of([-0.0387, 0.0, 0.0412], "Signed distance")
    assert (s.low, s.high) == pytest.approx((-0.0387, 0.0412))
    labels = s.labels()
    assert len(labels) == s.intervals + 1
    assert labels[0] == "-0.0387  Min" and labels[-1] == "0.0412  Max"
    assert s.heading == "Signed distance [mm]"
    assert list(s.band_of([-0.0387, 0.0412, 0.0])) == [0, s.intervals - 1, 4]
    flat = ContourScale.of([2.5, 2.5 + 1e-8], "|U|")
    assert flat.constant and "2.5 (constant)" in " ".join(flat.labels())
    assert set(flat.band_of([2.5, 2.5 + 1e-8]).tolist()) == {flat.intervals // 2}
    assert flat.band_rgb(0) == flat.band_rgb(flat.intervals - 1)  # one colour
    wide = ContourScale.of([0.0, 250.0], "x")
    assert wide.labels()[1] == "25"


def test_scene_helpers(part_shape):
    import numpy as np

    assert scene.nice_limit(0.0123) == pytest.approx(0.0125)
    assert scene.nice_limit(3.0) == 4.0
    assert scene.nice_limit(0.0) == 1.0
    fmap = scene.face_map(part_shape)
    assert fmap.Size() == 7  # a box with a through-hole: six planes and one cylinder
    kinds = {
        dict(scene.face_info(part_shape, fmap.FindKey(i), i))["Surface type"] for i in range(1, 8)
    }
    assert kinds == {"plane", "cylinder"}
    area = {k: v for k, v in scene.face_info(part_shape, fmap.FindKey(1), 1)}["Area"]
    assert area.endswith("mm\u00b2")
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    t = np.array([[0, 1, 2], [1, 3, 2]])
    compound, faces = scene.banded_shape(
        v, t, np.zeros(2, int), np.array([0.0, 0.0, 1.0, 1.0]), ContourScale.of([0.0, 1.0], "x")
    )
    assert not compound.IsNull() and len(faces) == 10  # cut exactly: every band of 0..1
    assert sorted(b for _f, b in faces) == list(range(10))
    assert not scene.mesh_shape(v, t).IsNull()


# ----- run summary (unchanged logic) --------------------------------------------------------------
def _result(status, verdicts=None, issues=(), sections=None, nodal=None):
    return SimpleNamespace(
        status=SimpleNamespace(value=status),
        issues=tuple(SimpleNamespace(code=c) for c in issues),
        report=SimpleNamespace(verdicts=verdicts or {}, sections=sections or {}),
        nodal=nodal,
    )


_PASS = {c: "pass" for c in ("S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip")}


def test_summary_success_reports_best_tier():
    v = {**_PASS, "accuracy_target": "pass", "accuracy_standard": "pass", "accuracy_coarse": "pass"}
    r = _result("success", v)
    assert deciding_criterion(r) is None
    assert best_tier(r) == "standard"
    lines = summary_lines(r)
    assert lines[0] == "status: success"
    assert "best tier passed: standard (0.05 mm)" in lines
    assert not any(line.startswith(("deciding", "suggested")) for line in lines)
    assert [row[2] for row in verdict_rows(r)] == ["pass"] * 6


def test_summary_accuracy_failure_suggests_a_coarser_tier():
    v = {**_PASS, "accuracy_target": "fail", "accuracy_coarse": "pass"}
    r = _result("failed", v)
    assert deciding_criterion(r) == "accuracy"
    lines = summary_lines(r)
    assert "deciding criterion: accuracy" in lines
    assert any("meets coarse" in line for line in lines)


def test_summary_names_the_first_inconsistent_stage():
    first = {"stage": "converted", "kinds": ["topology"], "entities": ["F3"], "count": 1,
             "detail": "NotClosed"}  # fmt: skip
    sections = {"network_consistency": {"first_unresolved": first}}
    lines = summary_lines(_result("failed", {**_PASS, "S1": "fail"}, sections=sections))
    assert lines[-2] == "first inconsistent stage: converted (topology): F3: NotClosed"
    assert lines[-1].startswith("suggested action")


def test_summary_deciding_order_and_codes():
    assert deciding_criterion(_result("failed", issues=["RESOURCE.TIME_BUDGET"])) == "time budget"
    assert deciding_criterion(_result("failed", issues=["INTERNAL.X"])) == "internal error"
    nodal = SimpleNamespace(passed=False)
    assert deciding_criterion(_result("failed", nodal=nodal)) == "nodal input"
    assert deciding_criterion(_result("failed", {"accuracy_target": "not_resolvable"})) == "floor"
    r = _result("failed", {**_PASS, "S4": "fail"})
    assert deciding_criterion(r) == "S4"
    assert best_tier(r) is None
    assert "best tier passed: none" in summary_lines(r)
    assert deciding_criterion(_result("cancelled")) == "other"
    for cls, reason in (
        ("local_deviation", "local deviation above the target"),
        ("shared_boundary_gap", "gap at a shared edge"),
        ("shared_boundary_unproven", "not proven for every shared edge"),
    ):
        v = {**_PASS, "accuracy_target": "pass", "accuracy_coarse": "pass", "result_class": cls}
        lines = summary_lines(_result("success_with_warnings", v))
        assert lines[1].startswith(f"deciding criterion: {reason}")
        assert "report.json" in lines[-1]
    assert verdict_rows(_result("cancelled"))[0][2] == "not run"


def test_contour_mode_colours_the_nodal_points_and_shows_their_legend(qapp):
    import numpy as np

    from reshape_gui.viewer import ViewerPanel

    v = ViewerPanel()
    v.set_points(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([0.1, 0.2, 0.4]))
    assert v.legend_scale() is None and v.actions["deviation"].isEnabled()
    v.set_layer_visible("deviation", True)  # contour mode without a result: the points' scale
    assert v.legend_scale().title.startswith("|Displacement|")
    assert v.legend_scale().high == pytest.approx(0.4)
    v.set_layer_visible("deformed", False)
    assert v.legend_scale() is None


def test_band_split_cuts_triangles_exactly_at_the_band_boundaries():
    import numpy as np

    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    t = np.array([[0, 1, 2], [1, 3, 2]])
    values = np.array([0.0, 1.0, 0.3, 0.9])
    scale = ContourScale.of(values, "x")
    pv, pt, pg, band = scene.band_split(v, t, np.zeros(2, int), values, scale)
    area = 0.5 * np.linalg.norm(
        np.cross(pv[pt[:, 1]] - pv[pt[:, 0]], pv[pt[:, 2]] - pv[pt[:, 0]]), axis=1
    )
    assert area.sum() == pytest.approx(1.0)  # nothing lost, nothing doubled
    # the value is linear: interpolate it at the new vertices from the old triangles' planes
    f = np.zeros(len(pv))
    f[:4] = values
    lo = np.array(scale.boundaries())
    for k, (a, b, c) in enumerate(pt.tolist()):
        for n in (a, b, c):
            if n >= 4:  # a cut point lies on a band boundary
                assert np.isclose(np.abs(lo - _value_at(pv[n], v, t, values)).min(), 0.0, atol=1e-9)
        mean = np.mean([_value_at(pv[n], v, t, values) for n in (a, b, c)])
        assert lo[band[k]] - 1e-9 <= mean <= lo[band[k] + 1] + 1e-9
    assert len(set(band.tolist())) == scale.intervals
    assert set(pg.tolist()) == {0}


def _value_at(p, v, t, values):
    import numpy as np

    for a, b, c in t.tolist():
        m = np.array([v[b] - v[a], v[c] - v[a]])[:, :2].T
        try:
            s, r = np.linalg.solve(m, (p - v[a])[:2])
        except np.linalg.LinAlgError:
            continue
        if s >= -1e-9 and r >= -1e-9 and s + r <= 1 + 1e-9:
            return values[a] + s * (values[b] - values[a]) + r * (values[c] - values[a])
    raise AssertionError(p)


def test_mesh_units_are_declared_warned_and_used(window, tmp_path):
    ring = Path(__file__).resolve().parents[1] / "geo_test" / "file.stl"
    if not ring.is_file():
        pytest.skip("tests/geo_test/file.stl missing")
    _set_mode(window, 1)
    assert window.open_input("mesh", str(ring))  # an Ansys STL: metres, read as mm by default
    assert "Mesh units to m" in window.state_text()
    window.tree.select("in:mesh")
    text = " ".join(
        lb.text() for lb in window.properties.page.findChildren(type(window.properties.title))
    )
    assert "CHECK THE UNITS" in text
    window.tree.select("settings")
    window.properties.editors["mesh_unit"].setCurrentText("m")
    QApplication.processEvents()
    assert window.project.mesh_unit == "m"
    assert window.build_request().unit_factor == 1000.0
    window.tree.select("in:mesh")
    text = " ".join(
        lb.text() for lb in window.properties.page.findChildren(type(window.properties.title))
    )
    assert "CHECK THE UNITS" not in text and "260 x 260 x 5 mm" in text
    window.save_project_as(str(tmp_path / "ring"))
    assert Project.load(tmp_path / "ring.rsproj").mesh_unit == "m"


def _box_stl(path: Path, size: tuple[float, float, float], header: bytes = b"box") -> Path:
    import trimesh

    data = trimesh.creation.box(extents=size).export(file_type="stl")
    path.write_bytes(header.ljust(80, b"\0") + data[80:])
    return path


def test_mesh_unit_belongs_to_its_file(window, tmp_path):
    # the user's case (24 Dec 2026): m set for a file in metres, then a file in mm opened: it
    # was read as metres (2.2 km across) without a word, and NX could not hold the result
    metres = _box_stl(tmp_path / "metres.stl", (0.26, 0.26, 0.005))
    stated = _box_stl(tmp_path / "wing.stl", (1001.0, 128.0, 2000.0), b'"Wing<stl unit=MM>"')
    silent = _box_stl(tmp_path / "silent.stl", (40.0, 30.0, 20.0))
    _set_mode(window, 1)
    window._on_setting("mesh_unit", "m")
    assert window.open_input("mesh", str(metres))  # chosen before the first file: kept
    assert window.project.mesh_unit == "m"
    assert window.open_input("mesh", str(stated))
    assert window.project.mesh_unit == "mm"
    assert window.build_request().unit_factor == 1.0
    assert "stated in the STL file" in window.bottom.log.toPlainText()
    assert window.state_text() == "Mesh units of wing.stl: mm (stated in the STL file)"
    window._on_setting("mesh_unit", "m")  # contradicts the file: said, not refused
    assert "states the unit mm" in window.state_text()
    assert window.open_input("mesh", str(stated))  # the same file keeps its declared unit
    assert window.project.mesh_unit == "m"
    assert window.open_input("mesh", str(silent))
    assert window.project.mesh_unit == "mm"
    window._on_setting("mesh_unit", "m")
    window.open_input("mesh", str(_box_stl(tmp_path / "large.stl", (900.0, 90.0, 20.0))))
    assert window.project.mesh_unit == "mm"
    window._on_setting("mesh_unit", "m")
    assert "m across in m" in window.state_text()


def test_segmentation_is_inspected_per_region_and_dropped_when_stale(window):
    # the split ring (tests/geo_test/file.stl, metres): 4 planes and 2 cylinders. The worker
    # process is exercised through the real thread; its result is shown as one object per region
    ring = Path(__file__).resolve().parents[1] / "geo_test" / "file.stl"
    if not ring.is_file():
        pytest.skip("tests/geo_test/file.stl missing")
    _set_mode(window, 1)
    window.project.mesh_unit = "m"
    assert window.open_input("mesh", str(ring))
    assert window.segment_action.isEnabled()
    window.start_segmentation()
    thread = window._seg_thread
    assert thread is not None
    assert thread.wait(300_000)
    QApplication.processEvents()
    assert window._seg_key is not None, "the segmentation did not arrive"
    nodes = window.tree.node_ids()
    assert "in:mesh:seg" in nodes
    regions = [n for n in nodes if n.startswith("in:mesh:seg#")]
    assert len(regions) == 6
    titles = window.tree.titles()
    kinds = sorted(titles[n].split(": ")[1] for n in regions)
    assert kinds == ["Cylinder", "Cylinder", "Plane", "Plane", "Plane", "Plane"]
    assert window.viewer.is_hidden("deformed")  # the regions are the mesh, in colours
    cylinder = next(n for n in regions if titles[n].endswith(": Cylinder"))  # in any order
    window.tree.select(cylinder)
    text = " ".join(
        lb.text() for lb in window.properties.page.findChildren(type(window.properties.title))
    )
    assert "Fit error (max)" in text and "Cylinder" in text
    window._on_tree_action("hide", [cylinder])
    assert window.viewer.is_hidden(window._links[cylinder])
    window._on_setting("tier", "standard")  # another tolerance: the regions shown are stale
    QApplication.processEvents()
    QApplication.processEvents()
    assert "segmentation" not in window.viewer.loaded()
    assert "in:mesh:seg" not in window.tree.node_ids()
