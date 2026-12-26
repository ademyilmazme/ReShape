# ruff: noqa: E501
"""Main window: project tree over a context-sensitive property panel on the left, the 3D viewer
with its own toolbar on the right, a collapsible messages and diagnostics panel below it.
Computation goes through ``reshape.api`` only (jobs in a worker process, see ``jobs``; exports
and the NX adapter in ``exports``).

The mode decides the inputs: the inputs it does not use are greyed in the tree, their controls
and open actions are disabled, and their files are kept. Geometry nodes of the tree (the inputs
drawn in the viewer, the result solids and their bodies) are linked to the viewer's objects:
hiding, showing and selecting go both ways."""

from __future__ import annotations

import multiprocessing
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QCloseEvent, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMenu,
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
from .exports import NxExportThread, NxOutcome, NxThread
from .jobs import FieldThread, JobRequest, JobThread, SegmentationThread
from .nxhistory import HistoryDialog, HistoryRequest, NxHistoryThread, report_of
from .project import (
    INPUT_TITLES,
    MESH_UNITS,
    MODE_INPUTS,
    MODE_NAMES,
    PROJECT_FILTER,
    PROJECT_SUFFIX,
    Project,
    ProjectError,
)
from .properties import PropertyPanel, file_rows, mesh_unit_problem
from .repair import RepairSession
from .retopo import RetopoSession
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
LAYOUT_VERSION = 2
LEFT_WIDTH = 330
BOTTOM_HEIGHT = 140  # px of the messages and diagnostics panel when expanded
OPEN_KEYS = {"reference": "Ctrl+Shift+C", "mesh": "Ctrl+Shift+M", "nodal": "Ctrl+Shift+N"}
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
        self._seg_thread: SegmentationThread | None = None
        self._seg_key: tuple | None = None  # what the shown segmentation was computed from
        self._seg_pending: tuple | None = None  # what the running one is computed from
        self._seg_info: dict[str, Any] = {}
        self._nx_thread: NxThread | None = None
        self._cache: dict[tuple[str, str, float], Any] = {}
        self._viewer_keys: dict[str, tuple[str, str, float] | None] = {}
        self._face_rows: list[tuple[str, str]] = []
        self._picked_node = ""
        self._picking = False
        self._links: dict[str, str] = {}  # geometry node -> viewer object ("": not displayed)
        self._nx_started = 0.0
        self._nx_label = ""
        self._nx_record: RunRecord | None = None  # the run whose history edit is running
        self._nx_tmp: str | None = None
        self._nx_timer = QTimer(self)
        self._nx_timer.setInterval(1000)
        self._nx_timer.timeout.connect(self._nx_tick)
        self.nx_path = find_nx()

        self.tree = ProjectTree()
        self.properties = PropertyPanel()
        self.viewer = ViewerPanel()
        self.bottom = BottomPanel()
        self.repair = RepairSession(self)  # the CAD repair workspace (report 31)
        self.retopo = RetopoSession(self)  # the Retopology workspace (report 34)
        self._build_layout()
        self._create_actions()
        self._create_menus()
        self._create_toolbar()
        self._state_label = QLabel("Ready")
        self._mode_label = QLabel("")
        self.statusBar().addWidget(self._state_label, 1)
        self.statusBar().addPermanentWidget(self._mode_label)

        self.tree.nodeSelected.connect(self._show_node)
        self.tree.selectionChanged.connect(self._on_tree_selection)
        self.tree.contextAction.connect(self._on_tree_action)
        self.properties.settingChanged.connect(self._on_setting)
        self.properties.browseRequested.connect(self._on_browse)
        self.properties.actionRequested.connect(self._on_property_action)
        self.viewer.objectPicked.connect(self._on_object_picked)
        self.viewer.visibilityChanged.connect(self._on_visibility_changed)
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
        self.navigator.addWidget(self.repair.panel)  # in the property panel's place while open
        self.navigator.addWidget(self.retopo.panel)  # likewise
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
        outer.setContentsMargins(2, 2, 2, 2)
        outer.addWidget(self.workspace)
        self.setCentralWidget(container)

    @property
    def splitters(self) -> tuple[QSplitter, ...]:
        return self.workspace, self.navigator, self.right

    def apply_default_layout(self) -> None:
        width, height = max(self.width(), 900), max(self.height() - 120, 500)
        self.workspace.setSizes([LEFT_WIDTH, width - LEFT_WIDTH])
        self.navigator.setSizes([int(height * 0.38), int(height * 0.62)])
        self.bottom.set_collapsed(False)
        self.right.setSizes([height - BOTTOM_HEIGHT, BOTTOM_HEIGHT])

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
            self.right.setSizes([total - BOTTOM_HEIGHT, BOTTOM_HEIGHT])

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
        self.cancel_action = self._act("&Cancel", self.cancel_run, "cancel", "Shift+F5",
                                       "cancel the running job or NX export")  # fmt: skip
        self.segment_action = self._act(
            "Inspect &segmentation", self.start_segmentation, "segmentation", "F6",
            "segment the mesh as Mode 1 does (regions in colours, surface type, area, triangles "
            "and fitting error of each) before running the reconstruction")  # fmt: skip
        self.repair_action = self._act(
            "Repair && &Edit CAD...", self.start_repair, "repair", "Ctrl+R",
            "edit the result before exporting it: merge faces, remove extra edges and small faces, "
            "delete faces, stitch gaps, split faces, check the geometry")  # fmt: skip
        self.retopo_action = self._act(
            "Re&topology...", self.start_retopo, "retopo", "Ctrl+T",
            "rebuild the mesh as CAD by hand: start from Mode 1's segmentation, edit the regions "
            "and their boundary curves, choose each patch's surface and continuity, reconstruct "
            "and sew the patches into a solid, and see its deviation from the mesh")  # fmt: skip
        self.export_step_action = self._act("Export &STEP...", lambda: self.export_result("step"), "export_step",
                                            "Ctrl+E", "write the result (or the selected bodies) to a STEP file")  # fmt: skip
        self.export_brep_action = self._act("Export &BREP...", lambda: self.export_result("brep"), "export_brep",
                                            None, "write the result (or the selected bodies) to an OpenCascade BREP file")  # fmt: skip
        self.export_nx_action = self._act("Export to NX (&imported solid)...", lambda: self.export_nx(), "export_nx",
                                          None, "a Siemens NX part holding the result as an imported solid "
                                          "(B-Rep, not parametric), verified against the STEP")  # fmt: skip
        self.export_nx_features_action = self._act(
            "Export to NX (&feature tree)...", lambda: self.export_nx(features=True), "export_nx", None,
            "the ReShape feature history built as native NX features and verified; reported as an "
            "editable feature tree only when its base is a sketch feature")  # fmt: skip
        self.nx_history_action = self._act(
            "Edit the original NX part's feature &history...", lambda: self.edit_nx_history(), "export_nx", None,
            "Mode 3: change the numbers, sketches and, where needed, single faces of the original hot NX part until it "
            "is this cold shape, and save it as another part with its feature history kept")  # fmt: skip
        self.show_all_action = self._act("Show &all objects", self.viewer.show_all, "show", None,
                                         "show every object in the 3D view")  # fmt: skip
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
        self.export_menu = QMenu("&Export", self)
        self.export_menu.setToolTipsVisible(True)
        for a in (self.export_step_action, self.export_brep_action):
            self.export_menu.addAction(a)
        self.export_menu.addSeparator()
        for a in (self.export_nx_action, self.export_nx_features_action, self.nx_history_action):
            self.export_menu.addAction(a)
        file_menu.addMenu(self.export_menu)
        file_menu.addAction(self.viewer.actions["screenshot"])
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)
        run_menu = bar.addMenu("&Run")
        for a in (self.run_action, self.cancel_action):
            run_menu.addAction(a)
        run_menu.addAction(self.segment_action)
        run_menu.addAction(self.retopo_action)
        run_menu.addAction(self.repair_action)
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
        seg_menu = view_menu.addMenu("&Segmentation")
        for key in ("segmentation", "seg_sharp", "seg_boundary", "seg_cad"):
            seg_menu.addAction(va[key])
        view_menu.addAction(self.show_all_action)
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
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("modeCombo")
        self.mode_combo.addItems([MODE_NAMES[m] for m in sorted(MODE_NAMES)])
        self.mode_combo.setToolTip("Reconstruction mode: it decides which inputs are used\n"
                                   + "\n".join(f"{MODE_NAMES[m]}: " + " + ".join(INPUT_TITLES[k] for k in MODE_INPUTS[m])
                                                for m in sorted(MODE_NAMES)))  # fmt: skip
        self.mode_combo.currentIndexChanged.connect(lambda i: self._on_setting("mode", i + 1))
        bar.addWidget(self.mode_combo)
        bar.addSeparator()
        for a in (self.open_reference_action, self.open_mesh_action, self.open_nodal_action):
            bar.addAction(a)
        bar.addSeparator()
        for a in (self.run_action, self.cancel_action):
            bar.addAction(a)
            button = bar.widgetForAction(a)
            if isinstance(button, QToolButton):
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.addAction(self.segment_action)
        bar.addSeparator()
        self.export_button = QToolButton()
        self.export_button.setText("Export")
        self.export_button.setIcon(icons.icon("export"))
        self.export_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.export_button.setMenu(self.export_menu)
        self.export_button.setToolTip(
            "Export the result or the selected bodies: STEP, BREP or a Siemens NX part"
        )
        bar.addWidget(self.export_button)
        for a in (self.retopo_action, self.repair_action):
            bar.addAction(a)
            button = bar.widgetForAction(a)
            if isinstance(button, QToolButton):
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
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

    @property
    def nx_busy(self) -> bool:
        return self._nx_thread is not None and self._nx_thread.isRunning()

    def input_problems(self) -> dict[str, str]:
        """Per required input of the current mode, why it cannot be used (none: ready)."""
        out: dict[str, str] = {}
        for key in self.project.required():
            path = self.project.input_path(key)
            if not path:
                out[key] = "not set"
            elif not Path(path).is_file():
                out[key] = "file not found"
            else:
                _info, error = self.input_info(key)
                if error:
                    out[key] = f"cannot be read ({error})"
        return out

    def update_state(self) -> None:
        running = self.running
        mode = self.project.mode
        problems = {} if running else self.input_problems()
        self.run_action.setEnabled(not running and not problems)
        text = "; ".join(f"{INPUT_TITLES[k]} {why}" for k, why in problems.items())
        self.run_action.setStatusTip("run the selected mode" if not problems else f"needs: {text}")
        self.run_action.setToolTip(
            f"Run {MODE_NAMES[mode]} (F5)" if not problems else f"Run is disabled: {text}"
        )
        seg_busy = self._seg_thread is not None and self._seg_thread.isRunning()
        self.cancel_action.setEnabled((running and not self._cancel_requested()) or self.nx_busy
                                      or seg_busy)  # fmt: skip
        mesh_ok = mode in (1, 2) and "mesh" not in problems and bool(self.project.mesh)
        self.segment_action.setEnabled(not running and not seg_busy and mesh_ok)
        self._drop_stale_segmentation()
        for a in (self.new_action, self.open_action):
            a.setEnabled(not running)
        used = set(self.project.required())
        for key, action in (("reference", self.open_reference_action), ("mesh", self.open_mesh_action),
                            ("nodal", self.open_nodal_action)):  # fmt: skip
            action.setEnabled(not running and key in used)
            title = INPUT_TITLES[key].lower()
            action.setToolTip(f"Open {title} ({OPEN_KEYS[key]})" if key in used
                              else f"Open {title}: disabled, {MODE_NAMES[mode]} does not use it")  # fmt: skip
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentIndex(mode - 1)
        self.mode_combo.blockSignals(False)
        self.mode_combo.setEnabled(not running)
        rec = self.active_record()
        has_step = rec is not None and rec.step is not None
        self.export_step_action.setEnabled(has_step)
        self.export_brep_action.setEnabled(has_step)
        nx_ok = has_step and self.nx_path is not None and not self.nx_busy
        self.export_nx_action.setEnabled(nx_ok)
        self.export_nx_features_action.setEnabled(nx_ok)
        problem = NX_MISSING_TIP if self.nx_path is None else self._history_problem(rec)
        self.nx_history_action.setEnabled(not problem and not self.nx_busy)
        self.nx_history_action.setToolTip("Edit the original NX part's feature history: "
                                          + (f"disabled. {problem}" if problem else self.nx_history_action.statusTip()))  # fmt: skip
        self.tree.nx_available = self.nx_path is not None
        for a, what in (
            (self.export_nx_action, "imported solid"),
            (self.export_nx_features_action, "feature tree"),
        ):
            a.setToolTip(f"Export to NX ({what}): " + (a.statusTip() if self.nx_path is not None
                                                     else f"disabled. {NX_MISSING_TIP}"))  # fmt: skip
        self.export_button.setEnabled(has_step)
        self.repair_action.setEnabled(has_step and not running and not self.repair.busy)
        self.retopo_action.setEnabled(not running and self.retopo.available())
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
        self._sync_viewer_inputs()  # first: the tree lists the bodies the viewer has loaded
        self.refresh_tree()
        self._show_node(self.tree.current_id)
        self.update_state()

    def refresh_tree(self) -> None:
        geometry, bodies = self._geometry()
        self.tree.rebuild(self.project, self.runs, geometry, bodies)

    # ----- geometry objects: tree nodes <-> viewer objects -------------------------------------
    def _geometry(self) -> tuple[dict[str, bool], dict[str, list[tuple[str, str]]]]:
        """The geometry nodes with their hidden state, and the body children of nodes with more
        than one body; fills ``_links`` (node -> viewer object, ``""``: a result not shown)."""
        v, p = self.viewer, self.project
        loaded = set(v.loaded())
        links: dict[str, str] = {}
        if "reference" in loaded and p.mode in (2, 3):
            links["in:reference"] = "reference"
        if "deformed" in loaded:
            links["in:mesh" if p.mode in (1, 2) else "in:nodal"] = "deformed"
        if "segmentation" in loaded and p.mode in (1, 2):
            links["in:mesh:seg"] = "segmentation"
        for r in self.runs:
            if r.step is not None:
                shown = r.index == self._active and "result" in loaded
                links[f"run:{r.index}:solid"] = "result" if shown else ""
        bodies: dict[str, list[tuple[str, str]]] = {}
        for node, obj in list(links.items()):
            if obj and v.body_count(obj) > 1:
                titles = v.body_titles(obj)
                kids = [(f"{node}#{k}", titles[k - 1]) for k in range(1, v.body_count(obj) + 1)]
                bodies[node] = kids
                links.update({child: f"{obj}#{child.rsplit('#', 1)[1]}" for child, _t in kids})
        self._links = links
        return {n: (not o) or v.is_hidden(o) for n, o in links.items()}, bodies

    def node_of(self, object_id: str) -> str | None:
        return next((n for n, o in self._links.items() if o == object_id), None)

    def _objects_of(self, nodes: list[str], *, activate: bool = False) -> list[str]:
        """The viewer objects of geometry nodes; ``activate`` first displays the result of a run
        that is not the active one."""
        for node in nodes:
            if self._links.get(node) == "" and activate:
                record = self._record(node)
                if record is not None:
                    self._activate_run(record)
                    self.refresh_tree()
                    break
        return [self._links[n] for n in nodes if self._links.get(n)]

    def _on_visibility_changed(self) -> None:
        geometry, _bodies = self._geometry()
        self.tree.set_geometry(geometry)
        if self.tree.current_id in self._links:
            self._show_node(self.tree.current_id)

    def _on_tree_selection(self, nodes: list[str]) -> None:
        if self._picking:
            return
        self.viewer.highlight([self._links[n] for n in nodes if self._links.get(n)])

    def _on_tree_action(self, name: str, nodes: list[str]) -> None:
        v = self.viewer
        if name == "show_all":
            v.show_all()
        elif name == "hide_all":
            v.hide_all()
        elif name == "hide":
            v.set_visible(self._objects_of(nodes), False)
        elif name == "show":
            v.set_visible(self._objects_of(nodes, activate=True), True)
        elif name == "show_only":
            v.show_only(self._objects_of(nodes, activate=True))
        elif name == "repair":
            record = next((self._record(n) for n in nodes if self._record(n) is not None), None)
            if record is not None:
                self.start_repair(record)
        elif name.startswith("export_"):
            fmt = name[len("export_") :]
            if fmt in ("step", "brep"):
                self.export_result(fmt, nodes=nodes)
            else:
                self.export_nx(features=fmt == "nx_features", nodes=nodes)

    def _on_object_picked(self, object_id: str, rows: list) -> None:
        node = self.node_of(object_id) if object_id else None
        self._face_rows = list(rows) if node else []
        self._picked_node = node or ""
        if node is None:
            if self.tree.current_id in self._links:
                self._show_node(self.tree.current_id)
            return
        self._picking = True
        try:
            if self.tree.current_id == node:
                self._show_node(node)
            else:
                self.tree.select(node)
        finally:
            self._picking = False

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
        self._face_rows, self._picked_node = [], ""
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
        if "mesh" in project.required():
            self._check_mesh_units()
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
        """Set an input file of the current mode (dialog when ``path`` is ``None``). An input the
        mode does not use is refused: select the mode first."""
        if self.running:
            return False
        if key not in self.project.required():
            self.set_state_text(f"{MODE_NAMES[self.project.mode]} does not use the "
                                f"{INPUT_TITLES[key].lower()}: select a mode that needs it first", "cancelled")  # fmt: skip
            return False
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, f"Open {INPUT_TITLES[key]}", "", INPUT_FILTERS[key]
            )
        if not path:
            return False
        previous = self.project.input_path(key)
        setattr(self.project, key, str(Path(path)))
        note = self._adopt_mesh_unit(previous) if key == "mesh" else ""
        self.refresh_all()
        self.tree.select(f"in:{key}")
        if note:
            self.bottom.append_log(note)
            self.set_state_text(note)
        if key == "mesh":
            self._check_mesh_units()
        return True

    def _adopt_mesh_unit(self, previous: str) -> str:
        """The unit of a newly opened STL: the one its header states, else mm when it replaces
        another file (whose unit says nothing about this one). The same file keeps its unit.
        Returns what to tell the user ("" when the unit stays)."""
        if previous and Path(previous) == Path(self.project.mesh):
            return ""
        info, _error = self.input_info("mesh")
        stated = (info or {}).get("stated_unit")
        old = self.project.mesh_unit
        if stated in MESH_UNITS:
            unit, why = stated, "stated in the STL file"
        elif previous:
            unit, why = "mm", f"{old} was set for {Path(previous).name}"
        else:
            return ""
        self.project.mesh_unit = unit
        return "" if unit == old else f"Mesh units of {Path(self.project.mesh).name}: {unit} ({why})"

    def _check_mesh_units(self) -> None:
        """Warn (never convert) when the mesh's declared unit is doubtful."""
        info, _error = self.input_info("mesh")
        text = mesh_unit_problem(info, self.project.mesh_unit)
        if text:
            self.bottom.append_log(text)
            self.set_state_text(text, "cancelled")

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
                self._file_key(f"mesh:{p.mesh_factor:g}", p.mesh)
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
        elif kind.startswith("mesh"):  # "mesh:<factor to mm>"
            cache_key = ("mesh", path, key[2])
            if cache_key not in self._cache:
                self._cache[cache_key] = api.inspect_mesh(path)
            mesh = self._cache[cache_key]
            self.viewer.set_mesh(mesh.vertices * float(kind.split(":")[1]), mesh.triangles)
        else:
            if key not in self._cache:
                self._cache[key] = api.inspect_nodal_file(path)
            field = self._cache[key]
            self.viewer.set_points(field.points + field.displacement, field.magnitude)

    # ----- tree and property panel ----------------------------------------------------------
    def _record(self, node_id: str) -> RunRecord | None:
        parts = node_id.split("#")[0].split(":")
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
        elif node_id.startswith("in:mesh:seg"):
            self._show_segmentation(node_id)
        elif node_id.startswith("in:") and "#" in node_id:
            self._show_body(node_id)
        elif node_id.startswith("in:"):
            key = node_id[3:]
            info, error = self.input_info(key)
            obj = self._links.get(node_id)
            pp.show_input(key, p.input_path(key), info, key in p.required(), error,
                          mode=MODE_NAMES[p.mode], visible=None if not obj else not self.viewer.is_hidden(obj),
                          picked=self._face_rows if self._picked_node == node_id else (),
                          unit=p.mesh_unit if key == "mesh" else "mm")  # fmt: skip
        elif node_id == "mode":
            pp.show_mode(p)
        elif node_id == "settings":
            pp.show_settings(p)
        elif node_id == "results":
            pp.show_results(self.runs)
        elif record is not None and node_id.split("#")[0].endswith(":solid"):
            self._activate_run(record)
            self._show_solid(record, node_id)
        elif record is not None:
            self._show_record(record, node_id)

    def _visible_of(self, node_id: str) -> bool | None:
        obj = self._links.get(node_id)
        return None if obj is None else (bool(obj) and not self.viewer.is_hidden(obj))

    def _export_buttons(self, node_id: str) -> list[tuple]:
        nx_ok = self.nx_path is not None and not self.nx_busy
        nx_tip = "" if self.nx_path is not None else f" (disabled: {NX_MISSING_TIP})"
        record = self._record(node_id)
        history = []
        if record is not None and record.request.mode == 3 and "#" not in node_id:
            problem = self._history_problem(record)
            history = [("NX history...", f"export:nx_history:{node_id}", nx_ok and not problem,
                        "the original NX part's own feature history, edited to this shape"
                        + (nx_tip or (f" (disabled: {problem})" if problem else "")))]  # fmt: skip
        return [("STEP...", f"export:step:{node_id}", True, "write this result or body to a STEP file"),
                ("BREP...", f"export:brep:{node_id}", True, "write this result or body to a BREP file"),
                ("NX solid...", f"export:nx:{node_id}", nx_ok,
                 "NX part with the imported solid (B-Rep, not parametric)" + nx_tip),
                ("NX features...", f"export:nx_features:{node_id}", nx_ok,
                 "the feature history as native NX features, verified" + nx_tip), *history]  # fmt: skip

    def _show_solid(self, record: RunRecord, node_id: str) -> None:
        if "#" in node_id:
            self._show_body(node_id)
            return
        obj = self._links.get(node_id)
        n = self.viewer.body_count("result") if obj else 0
        sections = [
            ("File", file_rows(str(record.step)) if record.step else [("File", "no STEP written")])
        ]
        if obj:
            sections.append(
                (
                    "Bodies",
                    [("Bodies", str(n))] if n > 1 else scene.body_rows(self.viewer.body_shape(obj)),
                )
            )
        sections.append(("Picked face", self._face_rows if self._picked_node == node_id else []))
        note = (
            ""
            if obj
            else "Not displayed: this run is not the active one. Show it from the context menu."
        )
        self.properties.show_object(node_id, f"Result solid (run {record.index})", sections,
                                    visible=self._visible_of(node_id), buttons=self._export_buttons(node_id), note=note)  # fmt: skip

    def _show_segmentation(self, node_id: str) -> None:
        """The segmentation (counts and the region table) or one region (its rows)."""
        obj = self._links.get(node_id, "")
        rows = self.viewer.region_rows(obj) if obj else []
        if "#" in node_id and rows:
            self.properties.show_object(
                node_id, f"Region R{rows[0]['region']}",
                [("Region", scene.region_rows(rows[0]))], visible=self._visible_of(node_id),
                note="right-click in the tree or the 3D view menu: show, hide, show only",
            )  # fmt: skip
            return
        info = self._seg_info
        kinds = ", ".join(f"{n} {k}" for k, n in sorted(info.get("region_types", {}).items()))
        summary = [
            ("Regions", f"{info.get('n_regions', len(rows))} ({kinds})"),
            ("Fit tolerance", f"{info.get('fit_tolerance_mm', 0.0):.3g} mm ({self.project.tier})"),
            ("Groups (sharp edges)", str(info.get("n_groups", "—"))),
            ("Merged across groups", str(info.get("n_merged", "—"))),
            ("Triangles reassigned", str(info.get("n_reassigned", "—"))),
            ("Time", f"{info.get('seconds', 0.0):.1f} s"),
        ]
        table = [(f"R{r['region']}", f"{scene.REGION_KINDS.get(r['kind'], r['kind'])}, "
                  f"{r['n_triangles']} tri, {r['area_mm2']:.4g} mm²"
                  + ("" if r["max_error_mm"] is None else f", err {r['max_error_mm']:.2g} mm"))
                 for r in rows[:200]]  # fmt: skip
        self.properties.show_object(
            node_id, "Mesh segmentation", [("Summary", summary), ("Regions", table)],
            visible=self._visible_of(node_id),
            note="The regions Mode 1 builds faces from, at the project's tier. Select a region "
                 "here or in the 3D view; View > Segmentation switches the feature edges, "
                 "region boundaries and CAD face boundaries.",
        )  # fmt: skip

    # ----- mesh segmentation (worker process) -----------------------------------------------
    def _segmentation_key(self) -> tuple | None:
        p = self.project
        key = self._file_key("mesh", p.mesh) if p.mode in (1, 2) and p.mesh else None
        return None if key is None else (key, p.mesh_factor, p.tier)

    def start_segmentation(self) -> None:
        if self.running or (self._seg_thread is not None and self._seg_thread.isRunning()):
            return
        key = self._segmentation_key()
        if key is None:
            return
        thread = SegmentationThread(self.project.mesh, unit_factor=self.project.mesh_factor,
                                    tier=self.project.tier, parent=self)  # fmt: skip
        thread.done.connect(self._on_segmentation_done)  # bound slots: run in the GUI thread
        thread.failed.connect(self._on_segmentation_failed)
        thread.finished.connect(self._on_segmentation_finished)
        self._seg_thread, self._seg_pending = thread, key
        self.viewer.set_banner("Segmenting the mesh (edges, regions, fits)...")
        self.bottom.append_log(
            f"segmentation: {Path(self.project.mesh).name} at {self.project.tier}"
        )
        thread.start()
        self.update_state()

    def _on_segmentation_failed(self, message: str) -> None:
        self.bottom.append_log(f"segmentation: {message}")

    def _on_segmentation_done(self, seg: Any) -> None:
        key = self._seg_pending
        if key != self._segmentation_key():
            self.bottom.append_log("segmentation: the mesh or settings changed; result dropped")
            return
        self._seg_key, self._seg_info = key, dict(seg.info)
        self.viewer.set_segmentation(seg.vertices, seg.triangles, seg.labels, list(seg.regions),
                                     seg.edges)  # fmt: skip
        self.viewer.set_visible(["deformed"], False)  # the regions are the mesh, in colours
        info = seg.info
        kinds = ", ".join(f"{n} {k}" for k, n in sorted(info["region_types"].items()))
        self.bottom.append_log(f"segmentation: {info['n_regions']} regions ({kinds}) in "
                               f"{info['seconds']:.1f} s")  # fmt: skip
        self.refresh_tree()
        self.tree.select("in:mesh:seg")

    def _on_segmentation_finished(self) -> None:
        thread, self._seg_thread = self._seg_thread, None
        if thread is not None:
            thread.deleteLater()
        self.viewer.set_banner("")
        self.update_state()

    def _drop_stale_segmentation(self) -> None:
        """A segmentation of another mesh, unit or tier is not shown."""
        if self._seg_key is not None and self._seg_key != self._segmentation_key():
            self._seg_key, self._seg_info = None, {}
            self.viewer.clear("segmentation")
            if "deformed" in self.viewer.loaded():
                self.viewer.set_visible(["deformed"], True)
            QTimer.singleShot(0, self.refresh_tree)

    def _show_body(self, node_id: str) -> None:
        obj = self._links.get(node_id, "")
        shape = self.viewer.body_shape(obj) if obj else None
        k = node_id.rsplit("#", 1)[1]
        owner = "Result" if node_id.startswith("run:") else INPUT_TITLES[node_id[3:].split("#")[0]]
        sections = [("Body", scene.body_rows(shape) if shape is not None else [])]
        sections.append(("Picked face", self._face_rows if self._picked_node == node_id else []))
        buttons = self._export_buttons(node_id) if node_id.startswith("run:") else []
        self.properties.show_object(
            node_id,
            f"{owner}, body {k}",
            sections,
            visible=self._visible_of(node_id),
            buttons=buttons,
        )

    def _show_record(self, record: RunRecord, node_id: str) -> None:
        pp = self.properties
        self._activate_run(record)
        tail = node_id.split(":")[2] if node_id.count(":") == 2 else ""
        {
            "": pp.show_run,
            "report": pp.show_report,
            "issues": pp.show_issues,
        }[tail](record)
        if tail == "issues":
            self.bottom.show_view("issues")

    def _on_setting(self, name: str, value: Any) -> None:
        if self.running or getattr(self.project, name, None) == value:
            return
        setattr(self.project, name, value)
        if name == "mesh_unit":
            self._check_mesh_units()
        if name in ("mode", "mesh_unit"):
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
        if name.startswith("visible:"):
            node, on = name[len("visible:") :].rsplit(":", 1)
            ids = self._objects_of([node], activate=on == "1")
            self.viewer.set_visible(ids, on == "1")
        elif name.startswith("export:"):
            fmt, node = name[len("export:") :].split(":", 1)
            if fmt in ("step", "brep"):
                self.export_result(fmt, nodes=[node])
            elif fmt == "nx_history":
                self.edit_nx_history(record=self._record(node))
            else:
                self.export_nx(features=fmt == "nx_features", nodes=[node])
        elif name.startswith("open:"):
            self.open_input(name[5:])
        elif name == "open_report":
            self.open_report()
        elif name == "open_history_report":
            self.open_history_report()
        elif name == "open_folder":
            self.open_output_folder()
        elif name == "export_step":
            self.export_step()

    # ----- running --------------------------------------------------------------------------
    # ----- repair workspace (report 31) -----------------------------------------------------
    def start_repair(self, record: RunRecord | None = None) -> bool:
        """Open the repair workspace on ``record`` (default: the active run's result)."""
        record = record or self.active_record()
        if record is None or self.running:
            return False
        self.retopo.close()
        self._active = record.index
        return self.repair.start(record)

    def show_repair_panel(self, on: bool) -> None:
        self._show_workspace_panel(self.repair.panel, on)

    # ----- Retopology workspace (report 34) -------------------------------------------------
    def start_retopo(self) -> bool:
        """Open the Retopology workspace on the project's mesh."""
        if self.running or self.retopo.active:
            return False
        self.repair.close()
        return self.retopo.start()

    def show_retopo_panel(self, on: bool) -> None:
        self._show_workspace_panel(self.retopo.panel, on)

    def _show_workspace_panel(self, panel: Any, on: bool) -> None:
        """A workspace panel in the property panel's place, with most of the height while open."""
        widgets = [self.navigator.widget(k) for k in range(self.navigator.count())]
        if on and not panel.isVisibleTo(self):
            if self.properties.isVisibleTo(self):
                self._navigator_sizes = self.navigator.sizes()
            total = sum(self.navigator.sizes())
            for w in widgets[1:]:
                w.setVisible(w is panel)
            self.navigator.setSizes([int(0.3 * total)] + [int(0.7 * total) if w is panel else 0
                                                          for w in widgets[1:]])  # fmt: skip
        elif not on:
            panel.setVisible(False)
            self.properties.setVisible(True)
            sizes = getattr(self, "_navigator_sizes", None)
            if sizes and len(sizes) == len(widgets):
                self.navigator.setSizes(sizes)
        self.update_state()

    def build_request(self) -> JobRequest:
        p = self.project
        common: dict[str, Any] = {"tier": p.tier, "output_dir": p.output_dir or None}
        if p.mode in (1, 2):
            common["unit_factor"] = p.mesh_factor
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
        self.repair.close()  # a new run: the workspace leaves the previous result
        self.retopo.close()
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
        """Cancel the running job, else the running NX export, else the segmentation."""
        if self.running:
            self.bottom.append_log("cancel requested")
            self.set_state_text("Cancelling...", "cancelled")
            self._thread.cancel()  # type: ignore[union-attr]
        elif self.nx_busy:
            self.bottom.append_log(f"{self._nx_label}: cancel requested (ending the NX process)")
            self.set_state_text(f"Cancelling: {self._nx_label}...", "cancelled")
            self._nx_thread.cancel()  # type: ignore[union-attr]
        elif self._seg_thread is not None and self._seg_thread.isRunning():
            self.bottom.append_log("segmentation: cancel requested")
            self._seg_thread.cancel()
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
            f"Run {record.index}: {record.status}",
            1.0 if record.status in ("success", "success_with_warnings") else 0.0,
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
        if self.repair.active and self.repair.record is record:
            return  # the repair workspace shows its version
        if self.retopo.active:
            return  # the Retopology workspace shows its network and solid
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
            self._show_field(record)
        else:
            v.clear("deviation")
        if defaults:  # a new result: shown; the inputs it lies on are hidden (no z-fighting)
            v.set_visible(["result"], True)
            under = {1: ["deformed"], 2: ["deformed", "reference"], 3: ["reference"]}
            hide = [r for r in under[record.request.mode] if r in v.loaded()]
            if hide:
                v.set_visible(hide, False)
        self.refresh_tree()

    def _show_field(self, record: RunRecord) -> None:
        """The deviation contour of a run (shown when the contour is switched on; standard shaded
        geometry is the default)."""
        f = record.field
        title = (
            "Signed distance to the target"
            if f.kind == "distance"
            else "|Displacement| on the result"
        )
        self.viewer.set_deviation(f.vertices, f.triangles, f.face_index, f.values, title)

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
            mesh_unit_factor=record.request.unit_factor,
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
            self._show_field(record)
            self.bottom.append_log(
                "deviation contour ready: switch it on with the Deviation contour button"
            )
            if self.tree.current_id.startswith("run:"):
                self._show_node(self.tree.current_id)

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
    def _export_target(self, nodes: list[str] | None) -> tuple[RunRecord | None, list[int] | None]:
        """The run and the body numbers (``None``: the whole result) of ``nodes`` (result solids
        and their bodies, one run); without nodes, the active run's whole result."""
        if not nodes:
            record = self.active_record()
            return (
                (record, None) if record is not None and record.step is not None else (None, None)
            )
        picked = [n for n in nodes if n.startswith("run:") and n.split("#")[0].endswith(":solid")]
        records = {
            self._record(n).index: self._record(n) for n in picked if self._record(n) is not None
        }
        if len(records) != 1:
            self.set_state_text("Export: select the bodies of one result", "cancelled")
            return None, None
        record = next(iter(records.values()))
        if record.step is None or any("#" not in n for n in picked):
            return record if record.step is not None else None, None
        return record, sorted({int(n.rsplit("#", 1)[1]) for n in picked})

    def export_result(
        self, fmt: str, path: str | None = None, nodes: list[str] | None = None
    ) -> bool:
        """Write the result, or the selected bodies, as ``step`` or ``brep``."""
        record, numbers = self._export_target(nodes)
        if record is None:
            return False
        suffix = {"step": ".step", "brep": ".brep"}[fmt]
        if path is None:
            tail = "" if numbers is None else "_body" + "_".join(map(str, numbers))
            default = f"{record.step.stem}{tail}{suffix}"
            filt = "STEP (*.step *.stp)" if fmt == "step" else "OpenCascade BREP (*.brep)"
            path, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", default, filt)
        if not path:
            return False
        brep = record.brep
        try:
            if numbers is None and fmt == "step":
                shutil.copyfile(record.step, path)
            elif numbers is None and brep is not None and Path(brep).is_file():
                shutil.copyfile(brep, path)
            else:
                api.export_bodies(record.step, path, numbers)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self.bottom.append_log(f"export {fmt.upper()} failed: {type(exc).__name__}: {exc}")
            self.set_state_text(f"Export failed: {exc}", "failed")
            return False
        what = "the result" if numbers is None else f"bodies {numbers}"
        self.bottom.append_log(f"exported {fmt.upper()} ({what} of run {record.index}): {path}")
        self.set_state_text(f"Exported {Path(path).name}", "success")
        return True

    def export_step(self, path: str | None = None) -> bool:
        return self.export_result("step", path)

    def export_nx(
        self, out: str | None = None, *, features: bool = False, nodes: list[str] | None = None
    ) -> bool:
        """A Siemens NX part of the result (or the selected bodies): the imported solid, or with
        ``features`` its features as native NX features, recognised again in the current version.
        Runs in the background; the Cancel action stops it."""
        record, numbers = self._export_target(nodes)
        if record is None or self.nx_path is None or self.nx_busy:
            return False
        if out is None:
            tail = "" if numbers is None else "_body" + "_".join(map(str, numbers))
            default = f"{record.step.stem}{tail}{'_features' if features else ''}.prt"
            out, _ = QFileDialog.getSaveFileName(self, "Export to NX", default, "NX part (*.prt)")
        if not out:
            return False
        step = str(record.step)
        if numbers is not None:
            self._nx_tmp = tempfile.mkdtemp(prefix="reshape_nx_")
            step = str(Path(self._nx_tmp) / "selection.step")
            try:
                api.export_bodies(record.step, step, numbers)
            except Exception as exc:  # noqa: BLE001
                self.set_state_text(f"NX export failed: {exc}", "failed")
                return False
        own = features and numbers is None and not record.edited  # the graph is of the run's result
        graph = record.result.outputs.get("feature_graph") if own else None
        thread = NxExportThread(step, out, features=features, feature_graph=str(graph) if graph else None,
                                tier=record.request.tier, parent=self)  # fmt: skip
        self._run_nx(thread, f"NX export ({'feature tree' if features else 'imported solid'})", out)
        return True

    @staticmethod
    def _history_problem(record: RunRecord | None) -> str:
        """Why the history of an NX part cannot be edited to this result; empty: it can."""
        if record is None or record.request.mode != 3:
            return "It needs the result of a Mode 3 run."
        if record.edited:
            return "It needs the run's own result, not one edited in the repair workspace."
        if record.report_json is None or record.step is None:
            return "The run has no result."
        return ""

    def edit_nx_history(self, request: HistoryRequest | None = None, *,
                        record: RunRecord | None = None) -> bool:  # fmt: skip
        """Edit the feature history of the original hot NX part until the part is the cold shape of
        a Mode 3 result (report 45). Without ``request`` the user is asked. Runs in the background;
        the Cancel action stops it. The Mode 3 result and the original part are only read."""
        record = record or self.active_record()
        if self.nx_path is None or self.nx_busy or self._history_problem(record):
            return False
        if request is None:
            default = str(Path(record.request.reference).with_name(f"{Path(record.request.reference).stem}_cold.prt"))
            dialog = HistoryDialog(default, self)
            if dialog.exec() != HistoryDialog.DialogCode.Accepted:
                return False
            request = dialog.request()
        if problem := request.problem():
            self.set_state_text(problem, "failed")
            return False
        thread = NxHistoryThread(request, str(record.report_json.parent), record.request.reference,
                                 record.request.data_file, self)  # fmt: skip
        self._nx_record = record
        self._run_nx(thread, "NX feature history", request.out)
        return True

    def _run_nx(self, thread: NxThread, label: str, out: str) -> None:
        thread.finished_export.connect(self._on_nx_done)
        thread.finished.connect(self._on_nx_finished)
        self._nx_thread, self._nx_label, self._nx_started = thread, label, time.monotonic()
        self.bottom.append_log(f"{label} started: {out}")
        self.bottom.set_busy(f"{label}: starting NX...")
        self.bottom.set_stage_colour("running")
        self.set_state_text(f"{label}... Cancel (Shift+F5) stops it", "running")
        thread.start()
        self._nx_timer.start()
        self.update_state()

    def _nx_tick(self) -> None:
        if self.nx_busy:
            elapsed = time.monotonic() - self._nx_started
            stage = "ending NX" if self._nx_thread.cancelled else self._nx_thread.stage  # type: ignore[union-attr]
            self.bottom.set_busy(f"{self._nx_label}: {stage or 'starting'}, {elapsed:.0f} s")

    def _on_nx_done(self, outcome: NxOutcome) -> None:
        cancelled = outcome.state == "cancelled"
        self.bottom.append_log(f"{outcome.summary}\n{outcome.detail}".rstrip())
        key = outcome.state
        self.bottom.set_idle(outcome.summary, 1.0 if outcome.ok else 0.0)
        self.bottom.set_stage_colour(key)
        self.set_state_text(outcome.summary, key)
        if self._nx_record is not None:
            self._nx_record.nx_history = {"summary": outcome.summary, "part": outcome.prt or "",
                                          "report": report_of(outcome.detail), "state": key}  # fmt: skip
            self._nx_record = None
            self.bottom.show_view("messages")
            self._show_node(self.tree.current_id)
        if not outcome.ok and not cancelled:
            self.bottom.show_view("messages")
            if self._confirm:
                QMessageBox.warning(self, APP_NAME, f"{outcome.summary}\n\n{outcome.detail[:1500]}")

    def _on_nx_finished(self) -> None:
        self._nx_timer.stop()
        thread, self._nx_thread = self._nx_thread, None
        if thread is not None:
            thread.deleteLater()
        if self._nx_tmp is not None:
            shutil.rmtree(self._nx_tmp, ignore_errors=True)
            self._nx_tmp = None
        self.update_state()

    def open_history_report(self) -> None:
        record = self.active_record()
        path = Path((record.nx_history if record else {}).get("report") or "") / "report.md"
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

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
        for thread in (self._field_thread, self._nx_thread, self._seg_thread, self.repair.thread):
            if thread is not None and thread.isRunning():
                thread.cancel()
                thread.wait(45000 if thread is self._nx_thread else 10000)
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
