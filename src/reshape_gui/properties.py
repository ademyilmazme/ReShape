# ruff: noqa: E501
"""The context-sensitive property panel under the project tree: it shows what the selected node
is (file information and counts, mode, settings, the verdicts of a run, a picked face)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from reshape.api import accuracy_lines, classify

from .project import (
    DIRECTIONS,
    INPUT_TITLES,
    MESH_UNITS,
    MODE_INPUTS,
    MODE_NAMES,
    SEMANTICS,
    TIER_NAMES,
    Project,
)
from .runs import RunRecord
from .summary import best_tier, deciding_criterion, status_value, summary_lines, verdict_rows
from .theme import COLORS, PROPERTY_LABEL_WIDTH, STATUS_COLOURS

VERDICT_COLOURS = {"pass": STATUS_COLOURS["success"], "fail": STATUS_COLOURS["failed"]}
Row = tuple[str, str]


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "kB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def file_rows(path: str) -> list[Row]:
    p = Path(path)
    if not p.is_file():
        return [
            ("File", p.name or "(not set)"),
            ("Status", "file not found" if path else "not set"),
        ]
    stat = p.stat()
    return [
        ("File", p.name),
        ("Folder", str(p.parent)),
        ("Size", human_size(stat.st_size)),
        ("Modified", datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")),
    ]


def _bounds_text(bounds: dict[str, Sequence[float]]) -> str:
    lo, hi = bounds["min"], bounds["max"]
    return " x ".join(f"{h - l:.4g}" for l, h in zip(lo, hi, strict=True)) + " mm"  # noqa: E741


SMALL_MESH_MM = 1.0  # a mesh smaller than this across (in mm) probably has other units
LARGE_MESH_MM = 1e5  # and so has one larger than 100 m


def mesh_extent_mm(info: dict[str, Any] | None, unit: str) -> float | None:
    """Bounding-box diagonal of a mesh summary in mm (``unit``: the declared STL unit)."""
    if not info or "bounds" not in info:
        return None
    lo, hi = info["bounds"]["min"], info["bounds"]["max"]
    d = sum((h - lo_) ** 2 for lo_, h in zip(lo, hi, strict=True)) ** 0.5
    return d * MESH_UNITS.get(unit, 1.0)


def mesh_unit_problem(info: dict[str, Any] | None, unit: str) -> str:
    """Why the declared STL ``unit`` is doubtful ("" when it is not): the file states another
    one, or the mesh is implausibly small or large in it. Never converts anything."""
    extent = mesh_extent_mm(info, unit)
    if extent is None:
        return ""
    stated = (info or {}).get("stated_unit")
    if stated in MESH_UNITS and stated != unit:
        return (f"The STL file states the unit {stated}, but Mesh units is {unit}: the mesh is "
                f"{extent:.3g} mm across. Set Settings > Mesh units to {stated}")  # fmt: skip
    if extent < SMALL_MESH_MM:
        return (f"The mesh is only {extent:.3g} mm across in {unit}: if the STL is in metres "
                "(Ansys Mechanical), set Settings > Mesh units to m")  # fmt: skip
    if extent > LARGE_MESH_MM:
        return (f"The mesh is {extent / 1000:.4g} m across in {unit}: if the STL is in mm, set "
                "Settings > Mesh units to mm")  # fmt: skip
    return ""


def info_rows(key: str, info: dict[str, Any] | None, unit: str = "mm") -> list[Row]:
    """Counts and measures of an input from the ``reshape.api`` summaries (a mesh's lengths in
    its declared ``unit``, shown in mm)."""
    if not info:
        return []
    if key == "reference":
        return [
            ("Faces", str(info.get("faces", "?"))),
            ("Edges", str(info.get("edges", "?"))),
            ("Vertices", str(info.get("vertices", "?"))),
            ("Solids", str(info.get("solids", "?"))),
            ("Volume", f"{info['volume_mm3']:.5g} mm\u00b3"),
            ("Surface area", f"{info['area_mm2']:.5g} mm\u00b2"),
        ]
    if key == "mesh":
        rows = [
            ("Triangles", f"{info['n_triangles']:,}"),
            ("Vertices", f"{info['n_vertices']:,}"),
            ("Format", "binary STL" if info.get("binary") else "ASCII STL"),
            ("Watertight", "yes" if info.get("watertight") else "no"),
            ("Bodies", str(info.get("n_bodies", 1))),
            (
                "Faceting error",
                f"{info.get('sagitta_estimate_mm', 0.0) * MESH_UNITS.get(unit, 1.0):.3g} mm",
            ),
            ("Units", f"{unit} (stated in the file)" if info.get("stated_unit") == unit
             else f"{unit} (Settings: Mesh units)"),
        ]
        if "bounds" in info:
            f = MESH_UNITS.get(unit, 1.0)
            scaled = {k: [x * f for x in v] for k, v in info["bounds"].items()}
            rows.append(("Extent", _bounds_text(scaled)))
        return rows
    rows = [
        ("Nodes", f"{info['n_nodes']:,}"),
        ("Max displacement", f"{info['maximum']:.4g} mm"),
        ("Mean displacement", f"{info['mean_abs']:.4g} mm"),
    ]
    if "bounds" in info:
        rows.append(("Extent", _bounds_text(info["bounds"])))
    return rows


class PropertyPanel(QFrame):
    """Title bar plus a scrolling page of sections. Emits ``settingChanged(name, value)`` for
    edits, ``browseRequested(what)`` and ``actionRequested(name)`` for buttons."""

    settingChanged = Signal(str, object)
    browseRequested = Signal(str)
    actionRequested = Signal(str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("propertyPanel")
        self.title = QLabel("")
        self.title.setObjectName("propertyHeader")
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.title)
        layout.addWidget(self._scroll, 1)
        self.page: QWidget | None = None
        self.editors: dict[str, Any] = {}
        self.current = ""
        self._reset("")

    # ----- page building ------------------------------------------------------------------------
    def _reset(self, title: str) -> QVBoxLayout:
        self.title.setText(title)
        self.editors = {}
        self.page = QWidget()
        self.page.setObjectName("propertyPage")
        self.page.setStyleSheet(f"QWidget#propertyPage {{ background: {COLORS.panel}; }}")
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(2)
        self._scroll.setWidget(self.page)
        return lay

    @staticmethod
    def _caption(text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setObjectName("panelCaption")
        label.setStyleSheet(
            f"color: {COLORS.text_muted}; font-size: 7.5pt; font-weight: 600; padding: 8px 0 2px 0;"
        )
        return label

    def _rows(
        self, lay: QVBoxLayout, rows: Sequence[Row], colours: dict[str, str] | None = None
    ) -> None:
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        grid.setColumnMinimumWidth(0, PROPERTY_LABEL_WIDTH - 40)
        grid.setColumnStretch(1, 1)
        for r, (name, value) in enumerate(rows):
            label = QLabel(name)
            label.setStyleSheet(f"color: {COLORS.text_secondary};")
            label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            text = QLabel(value)
            text.setWordWrap(True)
            text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            if colours and name in colours:
                text.setStyleSheet(f"color: {colours[name]}; font-weight: 600;")
            grid.addWidget(label, r, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(text, r, 1)
        lay.addLayout(grid)

    def _section(self, lay: QVBoxLayout, title: str, rows: Sequence[Row],
                 colours: dict[str, str] | None = None) -> None:  # fmt: skip
        if rows:
            lay.addWidget(self._caption(title))
            self._rows(lay, rows, colours)

    def _buttons(self, lay: QVBoxLayout, items: Sequence[tuple]) -> None:
        """Buttons ``(text, action name, enabled[, tooltip])`` in one row."""
        row = QHBoxLayout()
        for text, name, enabled, *tip in items:
            button = QPushButton(text)
            button.setEnabled(enabled)
            if tip:
                button.setToolTip(tip[0])
            button.clicked.connect(lambda _c=False, n=name: self.actionRequested.emit(n))
            self.editors[f"button:{name}"] = button
            row.addWidget(button)
        row.addStretch(1)
        lay.addSpacing(6)
        lay.addLayout(row)

    def _finish(self, lay: QVBoxLayout) -> None:
        lay.addStretch(1)

    # ----- pages --------------------------------------------------------------------------------
    def show_project(self, project: Project, runs: Sequence[RunRecord]) -> None:
        self.current = "project"
        lay = self._reset("Project")
        name = project.path.name if project.path else "Untitled (not saved)"
        self._section(lay, "Project", [("File", name), ("Mode", MODE_NAMES[project.mode]), ("Tier", project.tier),
                                       ("Runs", str(len(runs)))])  # fmt: skip
        missing = project.missing_inputs()
        text = (
            "ready to run"
            if not missing
            else "missing: " + ", ".join(INPUT_TITLES[k] for k in missing)
        )
        self._section(
            lay,
            "State",
            [("Inputs", text)],
            {"Inputs": STATUS_COLOURS["success" if not missing else "cancelled"]},
        )
        self._finish(lay)

    def show_inputs_overview(self, project: Project) -> None:
        self.current = "inputs"
        lay = self._reset("Inputs")
        rows = []
        for key in MODE_INPUTS[project.mode]:
            value = project.input_path(key)
            rows.append((INPUT_TITLES[key], Path(value).name if value else "not set"))
        self._section(lay, f"Required by {MODE_NAMES[project.mode]}", rows)
        self._finish(lay)

    def show_input(self, key: str, path: str, info: dict[str, Any] | None, used: bool, error: str = "",
                   *, mode: str = "", visible: bool | None = None,
                   picked: Sequence[Row] = (), unit: str = "mm") -> None:  # fmt: skip
        """An input file. Not ``used`` by the current mode: its controls are disabled and its file
        is kept. ``visible``: the check box of its object in the 3D view (``None``: not drawn)."""
        self.current = f"in:{key}"
        lay = self._reset(INPUT_TITLES[key])
        if not used:
            self._note(lay, f"Not used by {mode or 'the current mode'}. The file is kept and used "
                            "again when you select a mode that needs it.")  # fmt: skip
        if not path:
            self._section(
                lay, "File", [("Status", "not set" + (" (required in this mode)" if used else ""))]
            )
        else:
            self._section(lay, "File", file_rows(path))
            if error:
                self._section(
                    lay,
                    "Problem",
                    [("Cannot read", error)],
                    {"Cannot read": STATUS_COLOURS["failed"]},
                )
            self._section(lay, "Contents", info_rows(key, info, unit))
            problem = mesh_unit_problem(info, unit) if key == "mesh" else ""
            if problem:
                self._section(lay, "Check the units", [("Size", problem + ".")],
                              {"Size": STATUS_COLOURS["cancelled"]})  # fmt: skip
        if visible is not None:
            self._visible_box(lay, f"in:{key}", visible)
        self._section(lay, "Picked face", picked)
        tip = (f"choose the {INPUT_TITLES[key].lower()} file" if used
               else f"disabled: {mode or 'the current mode'} does not use this input")  # fmt: skip
        self._buttons(lay, [("Open...", f"open:{key}", used, tip)])
        self._finish(lay)

    def show_object(self, node: str, title: str, sections: Sequence[tuple[str, Sequence[Row]]], *,
                    visible: bool | None = None, buttons: Sequence[tuple] = (), note: str = "") -> None:  # fmt: skip
        """A geometry object (a result solid or one body): its sections, the Visible check box
        and its buttons."""
        self.current = node
        lay = self._reset(title)
        if note:
            self._note(lay, note)
        for caption, rows in sections:
            self._section(lay, caption, rows)
        if visible is not None:
            self._visible_box(lay, node, visible)
        if buttons:
            lay.addWidget(self._caption("Export"))
            for k in range(0, len(buttons), 2):  # two a row: the panel stays narrow
                self._buttons(lay, buttons[k : k + 2])
        self._finish(lay)

    def _note(self, lay: QVBoxLayout, text: str) -> None:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {COLORS.text_muted}; padding: 4px 0 2px 0;")
        lay.addWidget(label)

    def _visible_box(self, lay: QVBoxLayout, node: str, on: bool) -> None:
        lay.addWidget(self._caption("Display"))
        box = QCheckBox("Visible in the 3D view")
        box.setChecked(on)
        box.setToolTip("show or hide this object (also: right-click in the project tree)")
        box.toggled.connect(
            lambda v, n=node: self.actionRequested.emit(f"visible:{n}:{int(bool(v))}")
        )
        self.editors["visible"] = box
        lay.addWidget(box)

    def show_mode(self, project: Project) -> None:
        self.current = "mode"
        lay = self._reset("Mode")
        lay.addWidget(self._caption("Task"))
        for mode, title in MODE_NAMES.items():
            radio = QRadioButton(title)
            radio.setChecked(project.mode == mode)
            radio.toggled.connect(lambda on, m=mode: on and self.settingChanged.emit("mode", m))
            self.editors[f"mode{mode}"] = radio
            lay.addWidget(radio)
            needs = " + ".join(INPUT_TITLES[k] for k in MODE_INPUTS[mode])
            hint = QLabel(f"needs: {needs}")
            hint.setStyleSheet(
                f"color: {COLORS.text_muted}; padding-left: 20px; padding-bottom: 4px;"
            )
            lay.addWidget(hint)
        self._finish(lay)

    def show_settings(self, project: Project) -> None:
        self.current = "settings"
        lay = self._reset("Settings")
        lay.addWidget(self._caption("Accuracy"))
        self._combo(lay, "tier", "Tier", TIER_NAMES, project.tier)
        if project.mode == 3:
            lay.addWidget(self._caption("Nodal field"))
            self._combo(lay, "semantics", "Semantics", SEMANTICS, project.semantics)
            self._combo(lay, "direction", "Direction", DIRECTIONS, project.direction)
        if project.mode in (1, 2):
            lay.addWidget(self._caption("Mesh"))
            self._combo(lay, "mesh_unit", "Mesh units", tuple(MESH_UNITS), project.mesh_unit)
            self.editors["mesh_unit"].setToolTip(
                "The length unit of this STL file. Few files state it (it is then set when the "
                "file is opened); Ansys Mechanical and other SI tools write metres: choose m. "
                "Converted to mm before the run; another file starts again from mm."
            )
        if project.mode == 2:
            lay.addWidget(self._caption("Registration"))
            self._check(
                lay,
                "register",
                "Register the mesh to the reference first (rigid ICP)",
                project.register,
            )
        if project.mode == 1:
            lay.addWidget(self._caption("Design intent"))
            self._check(
                lay,
                "design_intent",
                "Relations, features and feature_graph.json",
                project.design_intent,
            )
        lay.addWidget(self._caption("Output"))
        row = QHBoxLayout()
        edit = QLineEdit(project.output_dir)
        edit.setPlaceholderText("a temporary folder per run")
        edit.editingFinished.connect(
            lambda: self.settingChanged.emit("output_dir", edit.text().strip())
        )
        browse = QPushButton("Browse...")
        browse.setMinimumWidth(30)
        browse.clicked.connect(lambda _c=False: self.browseRequested.emit("output_dir"))
        row.addWidget(edit, 1)
        row.addWidget(browse)
        self.editors["output_dir"] = edit
        lay.addLayout(row)
        self._finish(lay)

    def _combo(
        self, lay: QVBoxLayout, name: str, label: str, values: Sequence[str], current: str
    ) -> None:
        row = QHBoxLayout()
        text = QLabel(label)
        text.setMinimumWidth(PROPERTY_LABEL_WIDTH - 50)
        text.setStyleSheet(f"color: {COLORS.text_secondary};")
        box = QComboBox()
        box.addItems(list(values))
        box.setCurrentText(current)
        box.currentTextChanged.connect(lambda v, n=name: self.settingChanged.emit(n, v))
        self.editors[name] = box
        row.addWidget(text)
        row.addWidget(box, 1)
        lay.addLayout(row)

    def _check(self, lay: QVBoxLayout, name: str, text: str, on: bool) -> None:
        box = QCheckBox(text)
        box.setChecked(on)
        box.toggled.connect(lambda v, n=name: self.settingChanged.emit(n, bool(v)))
        self.editors[name] = box
        lay.addWidget(box)

    def show_run(self, record: RunRecord) -> None:
        self.current = f"run:{record.index}"
        lay = self._reset(f"Run {record.index}")
        status = record.status
        colour = STATUS_COLOURS.get(status, STATUS_COLOURS["failed"])
        if record.result is None:
            shown = [("Status", "running..." if status == "running" else status)]
            if record.error:
                shown.append(("Error", record.error))
            self._section(
                lay,
                "Status",
                shown,
                {"Status": STATUS_COLOURS.get(status, STATUS_COLOURS["failed"])},
            )
            self._section(
                lay,
                "Run",
                [("Mode", MODE_NAMES[record.request.mode]), ("Tier", record.request.tier)],
            )
            self._finish(lay)
            return
        result = record.result
        deciding = deciding_criterion(result)
        best = best_tier(result)
        rows: list[Row] = [("Status", status_value(result))]
        rows.append(("Deciding criterion", deciding or "none: all criteria decided"))
        rows.append(("Best tier passed", best or "none"))
        self._section(lay, "Outcome", rows, {"Status": colour})
        cls = classify(result, best)
        self._section(lay, "Result", [("Valid solid", cls["valid_solid"]),
                                      ("Geometrically accurate", cls["geometrically_accurate"]),
                                      ("Parametric model", cls["parametric_model"])])  # fmt: skip
        if known := accuracy_lines(result):  # Mode 1: mesh and original part kept apart
            self._section(lay, "Accuracy", [
                (k[0].upper() + k[1:], v) for k, v in (x.split(": ", 1) for x in known)])  # fmt: skip
        verdicts = verdict_rows(result)
        self._section(lay, "Verdicts", [(f"{i}  {n}", v) for i, n, v in verdicts],
                      {f"{i}  {n}": VERDICT_COLOURS.get(v, COLORS.text_secondary) for i, n, v in verdicts})  # fmt: skip
        actions = [line for line in summary_lines(result) if line.startswith("suggested action")]
        if actions:
            self._section(lay, "Suggested action", [("Next step", actions[0].split(": ", 1)[1])])
        self._section(lay, "Run", [("Setup", f"mode {record.request.mode}, tier {record.request.tier}"),
                                   ("Issues", str(len(record.issues)))])  # fmt: skip
        self._deviation_section(lay, record)
        if known := record.nx_history:
            self._section(lay, "Feature history of the NX part", [
                ("Outcome", known["summary"]), ("Part", known["part"] or "none")],
                {"Outcome": STATUS_COLOURS.get(known["state"], STATUS_COLOURS["failed"])})  # fmt: skip
        self._buttons(lay, [("Open report", "open_report", record.report_md is not None),
                            ("Open folder", "open_folder", record.folder is not None),
                            *([("Open history report", "open_history_report", True)]
                              if record.nx_history.get("report") else [])])  # fmt: skip
        self._finish(lay)

    def _deviation_section(self, lay: QVBoxLayout, record: RunRecord) -> None:
        f = record.field
        if f is not None:
            what = (
                "signed distance to the target mesh"
                if f.kind == "distance"
                else "displacement magnitude"
            )
            rows = [("Field", what), ("Range", f"{f.minimum:.4g} to {f.maximum:.4g} mm"),
                    ("Mean |v|", f"{f.mean_abs:.4g} mm"), ("RMS", f"{f.rms:.4g} mm"),
                    ("95th percentile |v|", f"{f.p95_abs:.4g} mm")]  # fmt: skip
        elif record.field_state == "pending":
            rows = [("Field", "computing...")]
        elif record.field_state.startswith("error"):
            rows = [("Field", record.field_state)]
        else:
            return
        self._section(lay, "Deviation contour", rows)

    def show_report(self, record: RunRecord) -> None:
        self.current = f"run:{record.index}:report"
        lay = self._reset(f"Report (run {record.index})")
        rows: list[Row] = []
        for title, path in (("report.md", record.report_md), ("report.json", record.report_json)):
            if path is not None:
                rows += [(title, path.name), ("Folder", str(path.parent))]
        self._section(lay, "Files", rows)
        self._buttons(lay, [("Open report", "open_report", record.report_md is not None),
                            ("Open folder", "open_folder", record.folder is not None)])  # fmt: skip
        self._finish(lay)

    def show_issues(self, record: RunRecord) -> None:
        self.current = f"run:{record.index}:issues"
        lay = self._reset(f"Issues (run {record.index})")
        issues = record.issues
        counts: dict[str, int] = {}
        for issue in issues:
            sev = str(getattr(issue.severity, "value", issue.severity))
            counts[sev] = counts.get(sev, 0) + 1
        rows = [(k, str(v)) for k, v in counts.items()] or [("Issues", "none")]
        self._section(lay, "Summary", rows)
        note = QLabel(
            "The codes, messages and suggested actions are listed in the Diagnostics panel below."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLORS.text_muted}; padding-top: 6px;")
        lay.addWidget(note)
        self._finish(lay)

    def show_results(self, runs: Sequence[RunRecord]) -> None:
        self.current = "results"
        lay = self._reset("Results")
        rows = [(f"Run {r.index}", f"mode {r.request.mode}, {r.status}") for r in runs] or [
            ("Runs", "none yet")
        ]
        self._section(lay, "Runs of this session", rows)
        self._finish(lay)
