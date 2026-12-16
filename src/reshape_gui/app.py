# ruff: noqa: E501
"""Main window: project tree over a context-sensitive property panel on the left, the 3D viewer
with its own toolbar on the right, a collapsible messages and diagnostics panel below it.
Computation goes through ``reshape.api`` only (jobs in a worker process, see ``jobs``)."""

from __future__ import annotations

import multiprocessing
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QCloseEvent, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import reshape.api as api

from . import icons, scene
from .bottom import STRIP_HEIGHT, BottomPanel
from .jobs import FieldThread, JobRequest, JobThread, NxExportThread
from .project import (
    INPUT_TITLES,
    MODE_NAMES,
    PROJECT_FILTER,
    PROJECT_SUFFIX,
    Project,
    ProjectError,
)
from .properties import PropertyPanel
from .runs import RUNNING, RunRecord
from .summary import status_value
from .theme import (
    COLORS,
    STATUS_COLOURS,
    TOOLBAR_ICON_SIZE,
    apply_application_theme,
    configure_high_dpi,
)
from .tree import ProjectTree
from .viewer import ViewerPanel
from .workers import find_nx

APP_NAME = "ReShape"
LAYOUT_VERSION = 1
LEFT_WIDTH = 360
INPUT_FILTERS = {
    "reference": "STEP (*.step *.stp);;All files (*)",
    "mesh": "STL (*.stl);;All files (*)",
    "nodal": "Nodal field (*.csv *.txt);;All files (*)",
}
NX_MISSING_TIP = "Siemens NX was not found on this computer (looked for run_journal.exe under UGII_BASE_DIR and Program Files)"


class MainWindow(QMainWindow):
    """ReShape main window. ``job_finished`` fires after every run (also failed or cancelled),
    ``field_finished`` after every deviation-field computation."""

    job_finished = Signal()
    field_finished = Signal()

    def __init__(self, *, persist_layout: bool = True, settings: QSettings | None = None,
                 confirm_unsaved: bool = True) -> None:  # fmt: skip
        super().__init__()
        apply_application_theme()
        self.setObjectName("mainWindow")
        self.setWindowIcon(icons.application_icon())
        self.resize(1360, 860)
        self._persist = persist_layout
        self._settings = settings
        self._confirm = confirm_unsaved
        self.project = Project()
        self._clean = self.project.settings_snapshot()
        self.runs: list[RunRecord] = []
        self._active: int | None = None
        self._thread: JobThread | None = None
        self._field_thread: FieldThread | None = None
        self._nx_thread: NxExportThread | None = None
        self._cache: dict[tuple[str, str, float], Any] = {}
        self._viewer_keys: dict[str, tuple[str, str, float] | None] = {}
        self._face_title = ""
        self._face_rows: list[tuple[str, str]] = []
        self.nx_path = find_nx()

        self.tree = ProjectTree()
        self.properties = PropertyPanel()
        self.viewer = ViewerPanel()
        self.bottom = BottomPanel()
        self._build_layout()
        self._create_actions()
        self._create_menus()
        self._create_toolbar()
        self._state_label = QLabel("Ready")
        self._mode_label = QLabel("")
        self.statusBar().addWidget(self._state_label, 1)
        self.statusBar().addPermanentWidget(self._mode_label)

        self.tree.nodeSelected.connect(self._show_node)
        self.properties.settingChanged.connect(self._on_setting)
        self.properties.browseRequested.connect(self._on_browse)
        self.properties.actionRequested.connect(self._on_property_action)
        self.viewer.facePicked.connect(self._on_face_picked)
        self.bottom.toggled.connect(self._on_bottom_toggled)
        self.apply_default_layout()
        if persist_layout:
            self.restore_layout()
        self.refresh_all()

    # ----- layout ---------------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.navigator = QSplitter(Qt.Orientation.Vertical)
        self.navigator.setObjectName("navigatorSplitter")
        self.navigator.addWidget(self.tree)
        self.navigator.addWidget(self.properties)
        self.navigator.setChildrenCollapsible(False)
        self.navigator_panel = QFrame()
        self.navigator_panel.setObjectName("navigatorPanel")
        box = QVBoxLayout(self.navigator_panel)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.navigator)
        self.right = QSplitter(Qt.Orientation.Vertical)
        self.right.setObjectName("rightSplitter")
        self.right.addWidget(self.viewer)
        self.right.addWidget(self.bottom)
        self.right.setStretchFactor(0, 1)
        self.right.setChildrenCollapsible(False)
        self.workspace = QSplitter(Qt.Orientation.Horizontal)
        self.workspace.setObjectName("workspaceSplitter")
        self.workspace.addWidget(self.navigator_panel)
        self.workspace.addWidget(self.right)
        self.workspace.setStretchFactor(1, 1)
        self.workspace.setChildrenCollapsible(False)
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.addWidget(self.workspace)
        self.setCentralWidget(container)

    @property
    def splitters(self) -> tuple[QSplitter, ...]:
        return self.workspace, self.navigator, self.right

    def apply_default_layout(self) -> None:
        width, height = max(self.width(), 900), max(self.height() - 120, 500)
        self.workspace.setSizes([LEFT_WIDTH, width - LEFT_WIDTH])
        self.navigator.setSizes([int(height * 0.34), int(height * 0.66)])
        self.right.setSizes([int(height * 0.74), int(height * 0.26)])
        self.bottom.set_collapsed(False)

    def _store(self) -> QSettings:
        return self._settings if self._settings is not None else QSettings("ReShape", "ReShape")

    def save_layout(self) -> None:
        s = self._store()
        s.setValue("layout/version", LAYOUT_VERSION)
        s.setValue("layout/geometry", self.saveGeometry())
        s.setValue("layout/splitters", [sp.saveState() for sp in self.splitters])
        s.setValue("layout/bottom_collapsed", self.bottom.collapsed)
        s.sync()

    def restore_layout(self) -> bool:
        s = self._store()
        version = s.value("layout/version")
        if version is None or int(version) != LAYOUT_VERSION:
            return False
        geometry, states = s.value("layout/geometry"), s.value("layout/splitters")
        if geometry is None or not states or len(states) != len(self.splitters):
            return False
        self.restoreGeometry(geometry)
        for splitter, state in zip(self.splitters, states, strict=True):
            splitter.restoreState(QByteArray(state))
        self.bottom.set_collapsed(str(s.value("layout/bottom_collapsed")).lower() == "true")
        return True

    def reset_layout(self) -> None:
        self.apply_default_layout()
        self.statusBar().showMessage("Layout reset", 4000)

    def _on_bottom_toggled(self, collapsed: bool) -> None:
        self.panel_action.blockSignals(True)
        self.panel_action.setChecked(not collapsed)
        self.panel_action.blockSignals(False)
        sizes = self.right.sizes()
        total = sum(sizes) or 1
        if collapsed:
            self.right.setSizes([total - STRIP_HEIGHT, STRIP_HEIGHT])
        else:
            self.right.setSizes([int(total * 0.72), int(total * 0.28)])

    # ----- actions --------------------------------------------------------------------------
    def _act(
        self, text: str, slot: Any, icon: str | None = None, shortcut: Any = None, tip: str = ""
    ) -> QAction:
        action = QAction(text, self)
        if icon:
            action.setIcon(icons.icon(icon))
        if shortcut is not None:
            action.setShortcut(shortcut)
        full = f"{text.replace('&', '').rstrip('.')}: {tip}" if tip else text.replace("&", "")
        action.setToolTip(
            full + (f" ({action.shortcut().toString()})" if shortcut is not None else "")
        )
        action.setStatusTip(tip or text.replace("&", ""))
        action.triggered.connect(lambda _c=False, f=slot: f())
        self.addAction(action)
        return action

    def _create_actions(self) -> None:
        std = QKeySequence.StandardKey
        self.new_action = self._act(
            "&New", self.new_project, "new", std.New, "start an empty project"
        )
        self.open_action = self._act("&Open project...", self.open_project, "open", std.Open,
                                     "open a ReShape project file (*.rsproj)")  # fmt: skip
        self.save_action = self._act(
            "&Save", self.save_project, "save", std.Save, "save the project"
        )
        self.save_as_action = self._act("Save &as...", self.save_project_as, None, "Ctrl+Shift+S",
                                        "save the project to another file")  # fmt: skip
        self.open_reference_action = self._act("Open reference &CAD...", lambda: self.open_input("reference"),
                                               "add_cad", "Ctrl+Shift+C", "choose the reference STEP file")  # fmt: skip
        self.open_mesh_action = self._act("Open &mesh...", lambda: self.open_input("mesh"), "add_mesh",
                                          "Ctrl+Shift+M", "choose a mesh (STL)")  # fmt: skip
        self.open_nodal_action = self._act("Open &nodal field...", lambda: self.open_input("nodal"), "add_nodal",
                                           "Ctrl+Shift+N", "choose a nodal displacement file (CSV/TXT)")  # fmt: skip
        self.run_action = self._act("&Run", self.start_run, "run", "F5", "run the selected mode")
        self.cancel_action = self._act(
            "&Cancel", self.cancel_run, "cancel", "Shift+F5", "cancel the running job"
        )
        self.export_step_action = self._act("Export &STEP...", self.export_step, "export_step", "Ctrl+E",
                                            "copy the result solid to a STEP file")  # fmt: skip
        self.export_nx_action = self._act("Export to &NX...", self.export_nx, "export_nx", None,
                                          "write a native NX part through the adapter")  # fmt: skip
        self.report_action = self._act(
            "Open &report", self.open_report, "report", None, "open report.md"
        )
        self.folder_action = self._act("Open output &folder", self.open_output_folder, "folder_open", None,
                                       "open the run's output folder")  # fmt: skip
        self.exit_action = self._act("E&xit", self.close, None, std.Quit)
        self.panel_action = QAction("&Messages and diagnostics", self)
        self.panel_action.setCheckable(True)
        self.panel_action.setChecked(True)
        self.panel_action.setStatusTip("show or collapse the messages and diagnostics panel")
        self.panel_action.setToolTip("Messages and diagnostics panel")
        self.panel_action.setIcon(icons.icon("report"))
        self.panel_action.toggled.connect(lambda on: self.bottom.set_collapsed(not on))
        self.reset_layout_action = self._act(
            "&Reset layout", self.reset_layout, None, None, "default arrangement"
        )
        self.about_action = self._act("&About ReShape", self.about)

    def _create_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        for a in (self.new_action, self.open_action, self.save_action, self.save_as_action):
            file_menu.addAction(a)
        file_menu.addSeparator()
        for a in (self.open_reference_action, self.open_mesh_action, self.open_nodal_action):
            file_menu.addAction(a)
        file_menu.addSeparator()
        file_menu.addAction(self.export_step_action)
        file_menu.addAction(self.export_nx_action)
        file_menu.addAction(self.viewer.actions["screenshot"])
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)
        run_menu = bar.addMenu("&Run")
        for a in (self.run_action, self.cancel_action):
            run_menu.addAction(a)
        run_menu.addSeparator()
        run_menu.addAction(self.report_action)
        run_menu.addAction(self.folder_action)
        view_menu = bar.addMenu("&View")
        va = self.viewer.actions
        view_menu.addAction(va["fit"])
        views = view_menu.addMenu("Standard &views")
        for key in ("iso", "front", "back", "top", "bottom", "left", "right"):
            views.addAction(va[key])
        view_menu.addSeparator()
        for key in ("shaded", "wireframe", "shaded_edges", "transparency"):
            view_menu.addAction(va[key])
        view_menu.addSeparator()
        for key in ("reference", "deformed", "result", "overlay", "mesh_edges", "deviation"):
            view_menu.addAction(va[key])
        view_menu.addSeparator()
        view_menu.addAction(self.panel_action)
        view_menu.addAction(self.reset_layout_action)
        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self.about_action)

    def _create_toolbar(self) -> None:
        bar = QToolBar("Main")
        bar.setObjectName("mainToolBar")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        for a in (self.new_action, self.open_action, self.save_action):
            bar.addAction(a)
        bar.addSeparator()
        for a in (self.open_reference_action, self.open_mesh_action, self.open_nodal_action):
            bar.addAction(a)
        bar.addSeparator()
        for a in (self.run_action, self.cancel_action):
            bar.addAction(a)
            button = bar.widgetForAction(a)
            if isinstance(button, QToolButton):
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.addSeparator()
        bar.addAction(self.export_step_action)
        bar.addAction(self.export_nx_action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        va = self.viewer.actions
        for a in (va["overlay"], va["deviation"], self.panel_action):
            bar.addAction(a)
        self.addToolBar(bar)
        self.main_toolbar = bar

    # ----- title, state ---------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    @property
    def dirty(self) -> bool:
        return self.project.settings_snapshot() != self._clean

    def update_title(self) -> None:
        name = self.project.path.name if self.project.path else "Untitled"
        self.setWindowTitle(f"{APP_NAME} - {name}{' *' if self.dirty else ''}")

    def active_record(self) -> RunRecord | None:
        return next((r for r in self.runs if r.index == self._active), None)

    def update_state(self) -> None:
        running = self.running
        self.run_action.setEnabled(not running and self.project.ready())
        missing = self.project.missing_inputs()
        self.run_action.setStatusTip("run the selected mode" if not missing else
                                     "needs: " + ", ".join(INPUT_TITLES[k] for k in missing))  # fmt: skip
        self.run_action.setToolTip("Run (F5)" if not missing else
                                   "Run is disabled: " + ", ".join(INPUT_TITLES[k] for k in missing) + " missing")  # fmt: skip
        self.cancel_action.setEnabled(running and not self._cancel_requested())
        for a in (self.new_action, self.open_action, self.open_reference_action, self.open_mesh_action,
                  self.open_nodal_action):  # fmt: skip
            a.setEnabled(not running)
        rec = self.active_record()
        has_step = rec is not None and rec.step is not None
        self.export_step_action.setEnabled(has_step)
        nx_busy = self._nx_thread is not None and self._nx_thread.isRunning()
        self.export_nx_action.setEnabled(has_step and self.nx_path is not None and not nx_busy)
        self.export_nx_action.setToolTip(
            "Export to NX: write a native NX part with the adapter (python -m reshape_adapters nx)"
            if self.nx_path is not None else f"Export to NX is disabled: {NX_MISSING_TIP}"
        )  # fmt: skip
        self.report_action.setEnabled(rec is not None and rec.report_md is not None)
        self.folder_action.setEnabled(
            rec is not None and rec.folder is not None and rec.folder.is_dir()
        )
        self.properties.setEnabled(True)
        self._mode_label.setText(f"{MODE_NAMES[self.project.mode]}  |  tier {self.project.tier}")
        self.update_title()

    def _cancel_requested(self) -> bool:
        return self._thread is not None and self._thread.cancel_token.is_set()

    def set_state_text(self, text: str, key: str = "idle") -> None:
        text = (text.strip().splitlines() or [""])[0]
        self._state_label.setToolTip(text)
        self._state_label.setText(text if len(text) <= 160 else text[:157] + "...")
        self._state_label.setStyleSheet(
            f"color: {STATUS_COLOURS.get(key, COLORS.text)}; padding: 0 6px;"
        )

    def state_text(self) -> str:
        return self._state_label.text()

    def refresh_all(self) -> None:
        self.refresh_tree()
        self._sync_viewer_inputs()
        self._show_node(self.tree.current_id)
        self.update_state()

    def refresh_tree(self) -> None:
        self.tree.rebuild(self.project, self.runs, self._face_title)

    # ----- project files --------------------------------------------------------------------
    def _maybe_discard(self) -> bool:
        """Ask before changes are lost; True to go on."""
        if not (self._confirm and self.dirty):
            return True
        box = QMessageBox(QMessageBox.Icon.Question, APP_NAME, "The project has unsaved changes.",
                          QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                          | QMessageBox.StandardButton.Cancel, self)  # fmt: skip
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return answer == QMessageBox.StandardButton.Discard

    def new_project(self) -> None:
        if self.running or not self._maybe_discard():
            return
        self._set_project(Project())

    def _set_project(self, project: Project) -> None:
        self.project = project
        self._clean = project.settings_snapshot()
        self.runs.clear()
        self._active = None
        self._face_title = ""
        self.viewer.clear_all()
        self._viewer_keys.clear()
        self.bottom.clear_log()
        self.bottom.set_issues(())
        self.bottom.set_idle("Idle")
        self.set_state_text("Ready")
        self.tree.select("project")
        self.refresh_all()

    def open_project(self, path: str | None = None) -> bool:
        if self.running or not self._maybe_discard():
            return False
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", "", PROJECT_FILTER)
        if not path:
            return False
        try:
            project = Project.load(path)
        except ProjectError as exc:
            self.bottom.append_log(str(exc))
            self.set_state_text(str(exc), "failed")
            return False
        self._set_project(project)
        self.set_state_text(f"Opened {Path(path).name}")
        return True

    def save_project(self, path: str | None = None) -> bool:
        target = path or (str(self.project.path) if self.project.path else None)
        if target is None:
            return self.save_project_as()
        self.project.save(target)
        self._clean = self.project.settings_snapshot()
        self.set_state_text(f"Saved {Path(target).name}")
        self.refresh_tree()
        self.update_state()
        return True

    def save_project_as(self, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save project", f"project{PROJECT_SUFFIX}", PROJECT_FILTER
            )
        return bool(path) and self.save_project(path)

    # ----- inputs ---------------------------------------------------------------------------
    def open_input(self, key: str, path: str | None = None) -> bool:
        """Set an input file (dialog when ``path`` is ``None``); picks the mode it implies."""
        if self.running:
            return False
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, f"Open {INPUT_TITLES[key]}", "", INPUT_FILTERS[key]
            )
        if not path:
            return False
        setattr(self.project, key, str(Path(path)))
        implied = self._implied_mode(key)
        if implied is not None:
            self.project.mode = implied
        self.tree.select(f"in:{key}")
        self.refresh_all()
        return True

    def _implied_mode(self, key: str) -> int | None:
        p = self.project
        if key == "nodal":
            return 3
        if key == "mesh":
            return 2 if p.reference else 1
        if key == "reference" and p.mode == 1:
            return 3 if p.nodal and not p.mesh else 2
        return None

    def input_info(self, key: str) -> tuple[dict[str, Any] | None, str]:
        """``(summary, error)`` of an input from ``reshape.api`` (cached per file version)."""
        path = self.project.input_path(key)
        if not path or not Path(path).is_file():
            return None, ""
        cache_key = (f"info:{key}", path, Path(path).stat().st_mtime)
        if cache_key not in self._cache:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                if key == "reference":
                    value: Any = dict(api.step_properties(path))
                elif key == "mesh":
                    value = dict(api.inspect_mesh(path).summary)
                else:
                    value = dict(api.inspect_nodal_file(path).summary)
                self._cache[cache_key] = (value, "")
            except Exception as exc:  # noqa: BLE001 - shown in the property panel
                self._cache[cache_key] = (None, f"{type(exc).__name__}: {exc}")
            finally:
                QApplication.restoreOverrideCursor()
        return self._cache[cache_key]

    def _file_key(self, kind: str, path: str) -> tuple[str, str, float] | None:
        p = Path(path) if path else None
        return (kind, path, p.stat().st_mtime) if p is not None and p.is_file() else None

    def _sync_viewer_inputs(self) -> None:
        """Show the inputs the current mode uses; only what changed is reloaded."""
        p = self.project
        wants: dict[str, tuple[str, str, float] | None] = {
            "reference": self._file_key("step", p.reference) if p.mode in (2, 3) else None,
            "deformed": (
                self._file_key("mesh", p.mesh)
                if p.mode in (1, 2)
                else self._file_key("nodal", p.nodal)
            ),  # fmt: skip
        }
        for role, key in wants.items():
            if self._viewer_keys.get(role) == key:
                continue
            self._viewer_keys[role] = key
            if key is None:
                self.viewer.clear(role)
                continue
            try:
                self._load_layer(role, key)
            except Exception as exc:  # noqa: BLE001 - the input is still usable; say why it is not drawn
                self.bottom.append_log(f"viewer: {key[1]}: {exc}")
                self.viewer.clear(role)

    def _load_layer(self, role: str, key: tuple[str, str, float]) -> None:
        kind, path, _ = key
        if kind == "step":
            if key not in self._cache:
                self._cache[key] = scene.read_step(path)
            self.viewer.set_shape("reference", self._cache[key])
        elif kind == "mesh":
            if key not in self._cache:
                self._cache[key] = api.inspect_mesh(path)
            mesh = self._cache[key]
            self.viewer.set_mesh(mesh.vertices, mesh.triangles)
        else:
            if key not in self._cache:
                self._cache[key] = api.inspect_nodal_file(path)
            field = self._cache[key]
            self.viewer.set_points(field.points + field.displacement, field.magnitude)

    # ----- tree and property panel ----------------------------------------------------------
    def _record(self, node_id: str) -> RunRecord | None:
        parts = node_id.split(":")
        if parts[0] != "run" or len(parts) < 2:
            return None
        return next((r for r in self.runs if r.index == int(parts[1])), None)

    def _show_node(self, node_id: str) -> None:
        pp, p = self.properties, self.project
        record = self._record(node_id)
        if node_id == "project":
            pp.show_project(p, self.runs)
        elif node_id == "inputs":
            pp.show_inputs_overview(p)
        elif node_id.startswith("in:"):
            key = node_id[3:]
            info, error = self.input_info(key)
            pp.show_input(key, p.input_path(key), info, key in p.required(), error)
        elif node_id == "mode":
            pp.show_mode(p)
        elif node_id == "settings":
            pp.show_settings(p)
        elif node_id == "results":
            pp.show_results(self.runs)
        elif node_id == "face":
            pp.show_face(self._face_rows)
        elif record is not None:
            self._show_record(record, node_id)

    def _show_record(self, record: RunRecord, node_id: str) -> None:
        pp = self.properties
        self._activate_run(record)
        tail = node_id.split(":")[2] if node_id.count(":") == 2 else ""
        {
            "": pp.show_run,
            "solid": pp.show_solid,
            "report": pp.show_report,
            "issues": pp.show_issues,
        }[tail](record)
        if tail == "issues":
            self.bottom.show_view("issues")

    def _on_setting(self, name: str, value: Any) -> None:
        if self.running or getattr(self.project, name, None) == value:
            return
        setattr(self.project, name, value)
        if name == "mode":
            self._viewer_keys.clear()
            QTimer.singleShot(0, self.refresh_all)  # not inside the radio button's own signal
        else:
            self.refresh_tree()
            self.update_state()
        self.update_state()

    def _on_browse(self, what: str) -> None:
        if what == "output_dir":
            chosen = QFileDialog.getExistingDirectory(
                self, "Output folder", self.project.output_dir
            )
            if chosen:
                self.project.output_dir = chosen
                self._show_node("settings")
                self.update_state()

    def _on_property_action(self, name: str) -> None:
        if name.startswith("open:"):
            self.open_input(name[5:])
        elif name == "open_report":
            self.open_report()
        elif name == "open_folder":
            self.open_output_folder()
        elif name == "export_step":
            self.export_step()

    def _on_face_picked(self, rows: list[tuple[str, str]]) -> None:
        if rows:
            self._face_rows = rows
            face = next((v for k, v in rows if k == "Face"), "")
            self._face_title = f"Picked face {face}"
            self.refresh_tree()
            self.tree.select("face")
        elif self._face_title:
            self._face_title = ""
            self._face_rows = []
            self.refresh_tree()
            self._show_node(self.tree.current_id)

    # ----- running --------------------------------------------------------------------------
    def build_request(self) -> JobRequest:
        p = self.project
        common: dict[str, Any] = {"tier": p.tier, "output_dir": p.output_dir or None}
        if p.mode == 1:
            return JobRequest(
                mode=1, reference="", data_file=p.mesh, design_intent=p.design_intent, **common
            )
        if p.mode == 3:
            return JobRequest(mode=3, reference=p.reference, data_file=p.nodal, semantics=p.semantics,
                              direction=p.direction, **common)  # fmt: skip
        return JobRequest(
            mode=2, reference=p.reference, data_file=p.mesh, register=p.register, **common
        )

    def start_run(self) -> None:
        if self.running or not self.project.ready():
            return
        self._cancel_field()
        request = self.build_request()
        record = RunRecord.of(len(self.runs) + 1, request, self.project)
        self.runs.append(record)
        self._active = record.index
        self.viewer.clear("result")
        self.viewer.clear("deviation")
        self.bottom.clear_log()
        self.bottom.set_issues(())
        self.bottom.set_progress("starting", 0.0)
        self.bottom.set_stage_colour("running")
        self.set_state_text(f"Running {MODE_NAMES[request.mode]} ({request.tier})", "running")
        thread = JobThread(request, self)
        thread.progress.connect(self._on_progress)
        thread.done.connect(self._on_done)
        thread.failed.connect(self._on_failed)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self.bottom.append_log(
            f"start: run {record.index}, mode {request.mode}, tier {request.tier}"
        )
        thread.start()
        self.refresh_tree()
        self.tree.select(f"run:{record.index}")
        self.update_state()

    def cancel_run(self) -> None:
        if self.running:
            self.bottom.append_log("cancel requested")
            self.set_state_text("Cancelling...", "cancelled")
            self._thread.cancel()  # type: ignore[union-attr]
            self.update_state()

    def _on_progress(self, stage: str, fraction: float, message: str) -> None:
        self.bottom.set_progress(stage, fraction, message)
        self.bottom.append_log(f"[{fraction * 100:5.1f}%] {stage} {message}".rstrip())

    def _on_failed(self, message: str) -> None:
        record = self.active_record()
        if record is not None:
            record.status, record.error = "failed", message
        self.bottom.append_log(message)
        self.set_state_text(f"Run failed to start: {message}", "failed")

    def _on_done(self, result: Any) -> None:
        record = self.active_record()
        if record is None:
            return
        record.result = result
        record.status = status_value(result)
        self.bottom.set_issues(record.issues)
        self.bottom.set_idle(
            f"Run {record.index}: {record.status}", 1.0 if record.status == "success" else 0.0
        )
        self.bottom.set_stage_colour(record.status)
        self.set_state_text(f"Run {record.index}: {record.status}", record.status)
        if record.issues and record.status != "success":
            self.bottom.show_view("issues")
        self.refresh_tree()
        self._show_node(self.tree.current_id)
        self._show_result_in_viewer(record, defaults=True)
        self._start_field(record)

    def _on_thread_finished(self) -> None:
        thread, self._thread = self._thread, None
        record = self.active_record()
        if record is not None and record.status == RUNNING:  # the thread ended without a result
            record.status = "failed"
            self.refresh_tree()
        if thread is not None:
            thread.deleteLater()
        self.update_state()
        self.job_finished.emit()

    # ----- results in the viewer ------------------------------------------------------------
    def _activate_run(self, record: RunRecord) -> None:
        if self._active != record.index or self.viewer.state()["result"][0] != (
            record.step is not None
        ):
            self._active = record.index
            self.bottom.set_issues(record.issues)
            self._show_result_in_viewer(record, defaults=False)
        self.update_state()

    def _show_result_in_viewer(self, record: RunRecord, *, defaults: bool) -> None:
        self._active = record.index
        step = record.step
        v = self.viewer
        if step is None:
            v.clear("result")
            v.clear("deviation")
            return
        key = ("step", str(step), step.stat().st_mtime)
        if self._viewer_keys.get("result") != key or not v.state()["result"][0]:
            if key not in self._cache:
                self._cache[key] = scene.read_step(step)
            v.set_shape("result", self._cache[key])
            self._viewer_keys["result"] = key
        if record.field is not None:
            self._show_field(record, show=defaults and record.request.mode == 1)
        else:
            v.clear("deviation")
        if defaults:
            self._default_visibility(record)

    def _default_visibility(self, record: RunRecord) -> None:
        v, mode = self.viewer, record.request.mode
        v.set_layer_visible("result", True)
        v.set_overlay(mode == 3)
        v.set_layer_visible("reference", mode == 3)
        v.set_layer_visible("deformed", mode == 2)
        v.set_layer_visible("deviation", mode == 1 and record.field is not None)

    def _show_field(self, record: RunRecord, *, show: bool) -> None:
        f = record.field
        title = "Distance" if f.kind == "distance" else "|Displacement|"
        self.viewer.set_deviation(
            f.vertices, f.triangles, f.face_index, f.values, f.signed, title, show=show
        )

    # ----- deviation field (worker process) -------------------------------------------------
    def _start_field(self, record: RunRecord) -> None:
        step = record.step
        mode = record.request.mode
        target = record.mesh if mode in (1, 2) else record.nodal
        if step is None or not target or not Path(target).is_file():
            return
        thread = FieldThread(
            str(step),
            target_mesh=target if mode in (1, 2) else None,
            nodal_file=target if mode == 3 else None,
            parent=self,
        )
        record.field_state = "pending"
        thread.done.connect(lambda f, r=record: self._on_field_done(r, f))
        thread.failed.connect(lambda m, r=record: self._on_field_failed(r, m))
        thread.finished.connect(self._on_field_thread_finished)
        self._field_thread = thread
        self.viewer.set_banner("Computing the deviation contour...")
        thread.start()

    def _cancel_field(self) -> None:
        if self._field_thread is not None and self._field_thread.isRunning():
            self._field_thread.cancel()
            self._field_thread.wait(8000)

    def _on_field_done(self, record: RunRecord, field: Any) -> None:
        record.field, record.field_state = field, "ready"
        self.bottom.append_log(
            f"deviation field (run {record.index}): {field.kind}, range {field.minimum:.4g} to {field.maximum:.4g} mm"
        )
        if self._active == record.index:
            self._show_field(record, show=record.request.mode == 1)
            self.viewer.set_layer_visible("deviation", record.request.mode == 1)
            self._show_node(self.tree.current_id) if self.tree.current_id.startswith(
                "run:"
            ) else None

    def _on_field_failed(self, record: RunRecord, message: str) -> None:
        record.field_state = f"error: {message}"
        self.bottom.append_log(f"deviation field (run {record.index}): {message}")

    def _on_field_thread_finished(self) -> None:
        thread, self._field_thread = self._field_thread, None
        if thread is not None:
            thread.deleteLater()
        self.viewer.set_banner("")
        self.update_state()
        self.field_finished.emit()

    # ----- exports and outputs --------------------------------------------------------------
    def export_step(self, path: str | None = None) -> bool:
        record = self.active_record()
        if record is None or record.step is None:
            return False
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export STEP", record.step.name, "STEP (*.step *.stp)"
            )
        if not path:
            return False
        shutil.copyfile(record.step, path)
        self.bottom.append_log(f"exported STEP: {path}")
        self.set_state_text(f"Exported {Path(path).name}")
        return True

    def export_nx(self, out: str | None = None) -> bool:
        record = self.active_record()
        if record is None or record.step is None or self.nx_path is None:
            return False
        if out is None:
            default = record.step.with_suffix(".prt").name
            out, _ = QFileDialog.getSaveFileName(self, "Export to NX", default, "NX part (*.prt)")
        if not out:
            return False
        thread = NxExportThread(str(record.step), out, parent=self)
        thread.finished_export.connect(self._on_nx_done)
        thread.finished.connect(self._on_nx_finished)
        self._nx_thread = thread
        self.bottom.append_log(f"NX export started: {out}")
        self.set_state_text("Exporting to NX...", "running")
        thread.start()
        self.update_state()
        return True

    def _on_nx_done(self, ok: bool, message: str) -> None:
        self.bottom.append_log(f"NX export {'succeeded' if ok else 'failed'}:\n{message}")
        self.set_state_text(
            "NX export finished" if ok else "NX export failed", "success" if ok else "failed"
        )

    def _on_nx_finished(self) -> None:
        thread, self._nx_thread = self._nx_thread, None
        if thread is not None:
            thread.deleteLater()
        self.update_state()

    def open_report(self) -> None:
        record = self.active_record()
        if record is not None and record.report_md is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(record.report_md)))

    def open_output_folder(self) -> None:
        record = self.active_record()
        if record is not None and record.folder is not None and record.folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(record.folder)))

    def about(self) -> None:
        try:
            from importlib.metadata import version

            number = version("reshape")
        except Exception:  # noqa: BLE001 - not installed: run from source
            number = "from source"
        QMessageBox.about(self, f"About {APP_NAME}", f"<b>{APP_NAME}</b> {number}<br>Mesh to CAD and CAD morphing "
                          "on OpenCascade.<br>Every result is validated before it is reported.")  # fmt: skip

    # ----- closing --------------------------------------------------------------------------
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._maybe_discard():
            event.ignore()
            return
        if self._thread is not None and self._thread.isRunning():
            self._thread.cancel()
            self._thread.wait(15000)
        for thread in (self._field_thread, self._nx_thread):
            if thread is not None and thread.isRunning():
                thread.cancel()
                thread.wait(10000)
        if self._persist:
            self.save_layout()
        super().closeEvent(event)


def main(argv: Sequence[str] | None = None) -> int:
    multiprocessing.freeze_support()  # a frozen executable spawns its worker processes
    configure_high_dpi()
    app = QApplication.instance() or QApplication(list(argv if argv is not None else sys.argv))
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("ReShape")
    window = MainWindow()
    window.show()
    args = list(argv if argv is not None else sys.argv)[1:]
    project = next((a for a in args if a.lower().endswith(".rsproj") and Path(a).is_file()), None)
    if project is not None:  # ReShape.exe part.rsproj (or a double-click on the file)
        window.open_project(project)
    return app.exec()


__all__ = ["MainWindow", "main"]
