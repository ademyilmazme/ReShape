# ruff: noqa: PT018
"""GUI tests (offscreen): build, input validation, end-to-end run, cancel, summary."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEventLoop, QTimer

from reshape_gui.app import MainWindow
from reshape_gui.summary import best_tier, deciding_criterion, summary_lines


def _wait_for_job(window: MainWindow, timeout_ms: int = 150_000) -> dict:
    """Spin the event loop until the job ends; count 20 ms timer ticks meanwhile."""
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
    window.job_finished.connect(loop.quit)
    ticker.start()
    guard.start(timeout_ms)
    loop.exec()
    ticker.stop()
    guard.stop()
    return stats


@pytest.fixture
def window(qapp):
    w = MainWindow()
    yield w
    if w.running:
        w.cancel_run()
        w._thread.wait(20000)
    w.close()
    w.deleteLater()


def test_window_builds(window):
    assert window.tabs.count() == 3
    assert window.tier.count() == 5
    assert window.semantics.count() >= 4
    assert not window.run_button.isEnabled()
    assert not window.cancel_button.isEnabled()
    assert window.viewer.placeholder is not None  # offscreen: no OpenGL viewer
    assert not window.viewer.has_viewer


def test_run_needs_the_required_files(window, case_files, tmp_path):
    assert not window.run_button.isEnabled()
    window.ref3.set_path(case_files["step"])
    assert not window.run_button.isEnabled()
    window.nodal.set_path(tmp_path / "missing.csv")
    assert not window.run_button.isEnabled()
    window.nodal.set_path(case_files["csv"])
    assert window.run_button.isEnabled()
    window.tabs.setCurrentIndex(1)  # Mode 2 has its own inputs
    assert not window.run_button.isEnabled()
    window.ref2.set_path(case_files["step"])
    window.mesh.set_path(case_files["csv"])  # any existing file satisfies validation
    assert window.run_button.isEnabled()
    request = window.build_request()
    assert request.mode == 2 and request.register is False
    window.register.setChecked(True)
    assert window.build_request().register is True


def test_mode3_run_end_to_end_keeps_the_event_loop_alive(window, case_files, tmp_path):
    window.ref3.set_path(case_files["step"])
    window.nodal.set_path(case_files["csv"])
    window.semantics.setCurrentText("forward")
    window.direction.setCurrentText("cold_to_hot")
    window.tier.setCurrentText("coarse")
    window.out_dir.set_path(tmp_path / "out")
    window.run_button.click()
    assert window.running and window.cancel_button.isEnabled()
    assert not window.run_button.isEnabled()
    stats = _wait_for_job(window)
    assert not stats["timed_out"]
    assert stats["ticks"] >= 10, stats  # the GUI thread kept processing events
    assert window._result is not None
    assert window._result.status.value == "success", window.summary_text.toPlainText()
    assert window.status_label.text() == "Status: success"
    assert "status: success" in window.summary_text.toPlainText()
    assert "best tier passed" in window.summary_text.toPlainText()
    assert window.progress_bar.value() == 1000
    assert window.log.toPlainText().strip()
    assert window.run_button.isEnabled() and not window.cancel_button.isEnabled()
    assert window.report_button.isEnabled() and window.folder_button.isEnabled()
    assert set(window.viewer.loaded()) == {"reference", "result"}


def test_cancel_ends_the_job_cancelled(window, case_files, tmp_path):
    window.ref3.set_path(case_files["step"])
    window.nodal.set_path(case_files["csv"])
    window.out_dir.set_path(tmp_path / "out_cancel")
    window.run_button.click()
    window.cancel_button.click()
    stats = _wait_for_job(window, 90_000)
    assert not stats["timed_out"]
    assert window._result.status.value == "cancelled"
    assert window.status_label.text() == "Status: cancelled"
    codes = [window.issues.item(r, 1).text() for r in range(window.issues.rowCount())]
    assert "CANCELLED.REQUESTED" in codes
    assert not window.running and window.run_button.isEnabled()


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


def test_mode1_tab_validates_and_builds_a_mesh_only_request(qapp, tmp_path):
    from reshape_gui.app import MainWindow

    w = MainWindow()
    w.tabs.setCurrentIndex(2)
    assert w.mode == 1
    assert not w.inputs_valid()
    stl = tmp_path / "part.stl"
    stl.write_bytes(b"solid x\nendsolid x\n")
    w.mesh1.set_path(stl)
    w.intent.setChecked(True)
    assert w.inputs_valid()
    req = w.build_request()
    assert req.mode == 1
    assert req.reference == ""
    assert req.design_intent
    w.close()
