# ruff: noqa: PT018
"""GUI tests (offscreen): window, tree and property panel, project files, runs end to end with a
live event loop, cancel, the deviation worker, exports and the viewer scene state."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from reshape_gui import icons, scene
from reshape_gui.app import MainWindow
from reshape_gui.jobs import FieldThread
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


def test_opening_inputs_picks_the_implied_mode(window, case_files, mesh_files):
    window.open_input("mesh", str(mesh_files["part"]))
    assert window.project.mode == 1 and window.run_action.isEnabled()
    request = window.build_request()
    assert request.mode == 1 and request.reference == ""
    window.project.design_intent = True
    assert window.build_request().design_intent
    window.open_input("reference", str(case_files["step"]))
    assert window.project.mode == 2
    window.open_input("nodal", str(case_files["csv"]))
    assert window.project.mode == 3 and window.run_action.isEnabled()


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
    assert window.viewer.overlay and window.viewer.layer_visible("result")
    # the nodal deviation field is computed in a worker process; the event loop keeps ticking
    if window._field_thread is not None:
        stats = _spin_until(window.field_finished, 120_000)
        assert not stats["timed_out"] and stats["ticks"] >= 5, stats
    assert record.field_state == "ready", record.field_state
    assert record.field.kind == "displacement" and record.field.maximum > 0
    assert window.viewer.state()["deviation"][0] and not window.viewer.layer_visible("deviation")
    window.viewer.set_layer_visible("deviation", True)
    assert window.viewer.legend.isVisible() or not window.isVisible()
    window.tree.select("run:1:solid")
    assert window.properties.current == "run:1:solid"
    target = tmp_path / "copy.step"
    assert window.export_step(str(target))
    assert target.stat().st_size == record.step.stat().st_size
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
    assert window.viewer.state()["deviation"] == (True, True)  # Mode 1 shows the contour by default
    assert window.viewer.legend.ticks()[0][1] < 0 < window.viewer.legend.ticks()[-1][1]
    assert multiprocessing.active_children() == []


def test_mode2_run_shows_the_deformed_mesh_over_the_result(
    window, case_files, mesh_files, tmp_path
):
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
    assert state["deformed"] == (True, True) and state["result"] == (True, True)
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
    monkeypatch.setattr(
        "reshape_gui.jobs.nx_command", lambda step, out: [sys.executable, "-c", "print('nx stub')"]
    )
    window.nx_path = Path("run_journal.exe")
    window.update_state()
    assert window.export_nx_action.isEnabled()
    assert window.export_nx(str(tmp_path / "part.prt"))
    assert window._nx_thread.wait(30_000)
    QApplication.processEvents()
    assert "NX export succeeded" in window.bottom.log.toPlainText()
    assert "nx stub" in window.bottom.log.toPlainText()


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
    v.set_deviation(pts, tri, np.zeros(4, int), np.array([-0.2, 0.0, 0.1, 0.3]), True, "Distance")
    assert v.layer_visible("deviation") and v.legend.ticks()[0][1] == pytest.approx(
        -0.4 / 1.0 * 1.0, abs=0.1
    )
    v.clear("result")
    assert not v.overlay and v.state()["result"] == (False, False)
    assert v.save_screenshot("x.png") is False  # no OpenGL view offscreen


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
        v, t, np.zeros(2, int), np.array([0.0, 0.0, 1.0, 1.0]), 0.0, 1.0
    )
    assert not compound.IsNull() and len(faces) == 2
    assert faces[0][1] != faces[1][1]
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
    assert verdict_rows(_result("cancelled"))[0][2] == "not run"
