"""Main window: inputs, run control, results and the 3D view. Calls only ``reshape.api``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from reshape.api import FieldSemantics

from .jobs import JobRequest, JobThread
from .summary import TIER_NAMES, summary_lines
from .viewer import ViewerPanel

DIRECTIONS = ("unspecified", "hot_to_cold", "cold_to_hot")


class PathPicker(QWidget):
    """A line edit with a Browse button; ``is_dir`` picks a folder instead of a file."""

    changed = Signal()

    def __init__(self, caption: str, filter_: str = "", is_dir: bool = False) -> None:
        super().__init__()
        self._caption, self._filter, self._is_dir = caption, filter_, is_dir
        self.edit = QLineEdit()
        self.button = QPushButton("Browse...")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.edit, 1)
        row.addWidget(self.button)
        self.edit.textChanged.connect(lambda _t: self.changed.emit())
        self.button.clicked.connect(self._browse)

    def _browse(self) -> None:
        if self._is_dir:
            chosen = QFileDialog.getExistingDirectory(self, self._caption, self.edit.text())
        else:
            chosen, _ = QFileDialog.getOpenFileName(
                self, self._caption, self.edit.text(), self._filter
            )
        if chosen:
            self.edit.setText(chosen)

    def path(self) -> str:
        return self.edit.text().strip()

    def set_path(self, value: str | Path) -> None:
        self.edit.setText(str(value))


class MainWindow(QMainWindow):
    """ReShape main window. ``job_finished`` fires after every run (also failed/cancelled)."""

    job_finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ReShape")
        self.resize(1200, 760)
        self._thread: JobThread | None = None
        self._result: Any = None
        self._build()
        self._update_state()

    # ----- construction -------------------------------------------------------------------
    def _build(self) -> None:
        # Mode 3 tab
        self.ref3 = PathPicker("Reference STEP", "STEP (*.step *.stp);;All files (*)")
        self.nodal = PathPicker("Nodal file", "Nodal (*.csv *.txt);;All files (*)")
        self.semantics = QComboBox()
        self.semantics.addItems([m.value for m in FieldSemantics])
        self.direction = QComboBox()
        self.direction.addItems(DIRECTIONS)
        tab3 = QWidget()
        form3 = QFormLayout(tab3)
        form3.addRow("Reference STEP", self.ref3)
        form3.addRow("Nodal file (CSV/TXT)", self.nodal)
        form3.addRow("Semantics", self.semantics)
        form3.addRow("Direction", self.direction)
        # Mode 2 tab
        self.ref2 = PathPicker("Reference STEP", "STEP (*.step *.stp);;All files (*)")
        self.mesh = PathPicker("Deformed STL", "STL (*.stl);;All files (*)")
        self.register = QCheckBox("Register the mesh to the reference first (rigid ICP)")
        tab2 = QWidget()
        form2 = QFormLayout(tab2)
        form2.addRow("Reference STEP", self.ref2)
        form2.addRow("Deformed mesh (STL)", self.mesh)
        form2.addRow("", self.register)
        # Mode 1 tab
        self.mesh1 = PathPicker("Closed mesh", "STL (*.stl);;All files (*)")
        self.intent = QCheckBox("Design intent: relations, features, feature_graph.json")
        tab1 = QWidget()
        form1 = QFormLayout(tab1)
        form1.addRow("Closed mesh (STL)", self.mesh1)
        form1.addRow("", self.intent)
        self.tabs = QTabWidget()
        self.tabs.addTab(tab3, "Mode 3: CAD + nodal field")
        self.tabs.addTab(tab2, "Mode 2: CAD + deformed mesh")
        self.tabs.addTab(tab1, "Mode 1: mesh to CAD")
        # common
        self.tier = QComboBox()
        self.tier.addItems(TIER_NAMES)
        self.tier.setCurrentText("standard")
        self.out_dir = PathPicker("Output folder", is_dir=True)
        common = QFormLayout()
        common.addRow("Tier", self.tier)
        common.addRow("Output folder", self.out_dir)
        self.run_button = QPushButton("Run")
        self.cancel_button = QPushButton("Cancel")
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.stage_label = QLabel("")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        # results
        self.status_label = QLabel("No run yet")
        self.status_label.setStyleSheet("font-weight: bold")
        self.summary_text = QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMaximumHeight(110)
        self.issues = QTableWidget(0, 3)
        self.issues.setHorizontalHeaderLabels(["Severity", "Code", "Message"])
        self.issues.horizontalHeader().setStretchLastSection(True)
        self.issues.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.report_button = QPushButton("Open report.md")
        self.folder_button = QPushButton("Open output folder")
        result_buttons = QHBoxLayout()
        result_buttons.addWidget(self.report_button)
        result_buttons.addWidget(self.folder_button)
        result_buttons.addStretch(1)

        left = QWidget()
        lay = QVBoxLayout(left)
        lay.addWidget(self.tabs)
        lay.addLayout(common)
        lay.addLayout(buttons)
        lay.addWidget(self.progress_bar)
        lay.addWidget(self.stage_label)
        lay.addWidget(QLabel("Log"))
        lay.addWidget(self.log, 1)

        self.viewer = ViewerPanel()
        right_bottom = QWidget()
        rb = QVBoxLayout(right_bottom)
        rb.addWidget(self.status_label)
        rb.addWidget(self.summary_text)
        rb.addWidget(self.issues, 1)
        rb.addLayout(result_buttons)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.viewer)
        right.addWidget(right_bottom)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        for picker in (self.ref3, self.nodal, self.ref2, self.mesh, self.mesh1, self.out_dir):
            picker.changed.connect(self._update_state)
        self.tabs.currentChanged.connect(lambda _i: self._update_state())
        self.run_button.clicked.connect(self.start_run)
        self.cancel_button.clicked.connect(self.cancel_run)
        self.report_button.clicked.connect(self.open_report)
        self.folder_button.clicked.connect(self.open_output_folder)

    # ----- state --------------------------------------------------------------------------
    @property
    def mode(self) -> int:
        return (3, 2, 1)[self.tabs.currentIndex()]

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def inputs_valid(self) -> bool:
        pickers = {3: (self.ref3, self.nodal), 2: (self.ref2, self.mesh), 1: (self.mesh1,)}[
            self.mode
        ]
        return all(p.path() and Path(p.path()).is_file() for p in pickers)

    def _update_state(self) -> None:
        running = self.running
        self.run_button.setEnabled(not running and self.inputs_valid())
        self.cancel_button.setEnabled(running)
        self.tabs.setEnabled(not running)
        self.tier.setEnabled(not running)
        self.out_dir.setEnabled(not running)
        out = self._output_folder()
        self.folder_button.setEnabled(out is not None and out.is_dir())
        md = self._output_path("report_md")
        self.report_button.setEnabled(md is not None and md.is_file())

    def build_request(self) -> JobRequest:
        if self.mode == 1:
            return JobRequest(
                mode=1,
                reference="",
                data_file=self.mesh1.path(),
                tier=self.tier.currentText(),
                output_dir=self.out_dir.path() or None,
                design_intent=self.intent.isChecked(),
            )
        if self.mode == 3:
            return JobRequest(
                mode=3,
                reference=self.ref3.path(),
                data_file=self.nodal.path(),
                tier=self.tier.currentText(),
                output_dir=self.out_dir.path() or None,
                semantics=self.semantics.currentText(),
                direction=self.direction.currentText(),
            )
        return JobRequest(
            mode=2,
            reference=self.ref2.path(),
            data_file=self.mesh.path(),
            tier=self.tier.currentText(),
            output_dir=self.out_dir.path() or None,
            register=self.register.isChecked(),
        )

    # ----- running ------------------------------------------------------------------------
    def start_run(self) -> None:
        if self.running or not self.inputs_valid():
            return
        request = self.build_request()
        self._result = None
        self.log.clear()
        self.issues.setRowCount(0)
        self.summary_text.clear()
        self.progress_bar.setValue(0)
        self.status_label.setText("Running...")
        self.viewer.clear("result")
        try:
            if request.reference:
                self.viewer.show_step("reference", request.reference)
        except ValueError as exc:
            self._append_log(f"viewer: {exc}")
        thread = JobThread(request, self)
        thread.progress.connect(self._on_progress)
        thread.done.connect(self._on_done)
        thread.failed.connect(self._on_failed)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._append_log(f"start: mode {request.mode}, tier {request.tier}")
        thread.start()
        self._update_state()

    def cancel_run(self) -> None:
        if self.running:
            self._append_log("cancel requested")
            self._thread.cancel()  # type: ignore[union-attr]
            self.cancel_button.setEnabled(False)

    def _append_log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _on_progress(self, stage: str, fraction: float, message: str) -> None:
        self.progress_bar.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        self.stage_label.setText(f"{stage}: {message}" if message else stage)
        self._append_log(f"[{fraction * 100:5.1f}%] {stage} {message}".rstrip())

    def _on_failed(self, message: str) -> None:
        self.status_label.setText("failed to start")
        self._append_log(message)
        self.summary_text.setPlainText(message)

    def _on_done(self, result: Any) -> None:
        self._result = result
        self.show_result(result)

    def _on_thread_finished(self) -> None:
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.deleteLater()
        self._update_state()
        self.job_finished.emit()

    def show_result(self, result: Any) -> None:
        status = str(getattr(result.status, "value", result.status))
        self.status_label.setText(f"Status: {status}")
        self.summary_text.setPlainText("\n".join(summary_lines(result)))
        self.issues.setRowCount(0)
        for issue in result.issues:
            row = self.issues.rowCount()
            self.issues.insertRow(row)
            sev = str(getattr(issue.severity, "value", issue.severity))
            for col, text in enumerate((sev, issue.code, issue.message)):
                self.issues.setItem(row, col, QTableWidgetItem(text))
        if status == "success":
            self.progress_bar.setValue(1000)
        step = result.outputs.get("step")
        if step is not None and Path(step).is_file():
            try:
                self.viewer.show_step("result", step)
            except ValueError as exc:
                self._append_log(f"viewer: {exc}")
        self._update_state()

    # ----- opening outputs ------------------------------------------------------------------
    def _output_path(self, key: str) -> Path | None:
        if self._result is None:
            return None
        value = self._result.outputs.get(key)
        return None if value is None else Path(value)

    def _output_folder(self) -> Path | None:
        report = self._output_path("report")
        if report is not None:
            return report.parent
        return Path(self.out_dir.path()) if self.out_dir.path() else None

    def open_report(self) -> None:
        path = self._output_path("report_md")
        if path is not None and path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_output_folder(self) -> None:
        folder = self._output_folder()
        if folder is not None and folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if self.running:
            self._thread.cancel()  # type: ignore[union-attr]
            self._thread.wait(15000)  # type: ignore[union-attr]
        super().closeEvent(event)


def main(argv: Sequence[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(list(argv if argv is not None else sys.argv))
    window = MainWindow()
    window.show()
    return app.exec()
