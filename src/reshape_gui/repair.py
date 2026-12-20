# ruff: noqa: E501
"""The CAD repair workspace (report 31): after a run, the result is improved by hand before it is
exported. The panel takes the place of the property panel under the project tree (the layout is
unchanged); the viewport picks faces and edges (``editview``).

Every operation runs ``reshape.api.edit_cad`` in a worker process on the current version (a BREP
file in the run's ``edits`` folder: the file the viewport shows, so both number the faces alike)
and comes back as a **preview**: the changed faces coloured, the face and edge counts before and
after, the measured change and validity. **Apply** makes it the next version, **Cancel** drops it;
**Undo** and **Redo** move between versions. Applying an edit clears the deviation contour (it
belongs to the previous geometry), makes the feature history of the run outdated (no feature-tree
NX export of an edited version) and checks the new version again (``reshape.api.check_cad``:
validity, closure, self-intersection, entity tolerances and, in Modes 1 and 2, the deviation from
the target mesh). Exports (STEP, BREP, NX) take the current version.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import reshape.api as api

from . import icons, scene
from .jobs import ApiThread
from .theme import COLORS, STATUS_COLOURS

DEFAULT_TOLERANCE_MM = 0.10
DEFAULT_FILLET_MM = 5.0  # the Fillets selection's largest radius
DEFAULT_ANGLE_DEG = 30.0  # faceted airfoils: their trailing edges turn by 20-30 degrees per facet
EDIT_TIMEOUT_S = 1800.0
CHECK_TIMEOUT_S = 1800.0
TOOLS = {  # operation: (button text, icon, tooltip)
    "merge_faces": ("Merge Faces", "merge_faces", "Merge the selected faces into one: exactly when they lie on one surface, else onto the largest face's surface, an analytic surface or one B-spline (closed round a tube), within the tolerance; when one surface cannot hold them, as their two sides. Faces separated by sharp edges are not merged"),
    "remove_extra_edges": ("Remove Extra Edges", "remove_edges", "Remove the selected edges (or all) that shape nothing: edges between faces on one surface, and runs of edges between the same two faces joined into one curve. Sharp edges are kept"),
    "remove_small_faces": ("Remove Small Faces", "small_faces", "Remove faces narrower than the tolerance (slivers and specks; the selected ones, or all): the neighbours close the gap"),
    "delete_faces": ("Delete Face && Heal", "delete_face", "Delete the selected faces; their neighbours are extended to close the solid, else the hole is filled by a new face"),
    "stitch": ("Stitch / Repair Gaps", "stitch", "Sew the faces within the tolerance: close gaps and open edges into one solid"),
    "split_face": ("Split Face", "split_face", "Split the selected face at the point clicked on it (else its centre): by the plane normal to X, Y or Z, along the u- or v-iso line of its surface, or through the last two points clicked (the option next to Merge)"),
    "simplify": ("Simplify", "simplify", "Move freeform faces (the selected ones, or all) onto the plane, cylinder, cone, sphere or torus they lie on within the tolerance; their edges and wires are kept"),
    "fix_inexact_edges": ("Fix Inexact Edges", "inexact_edges", "Recompute the tolerance of the selected edges (or of all inexact ones) from their geometry, lowering it where possible; edges whose faces are really apart are named, for Stitch or a refit"),
    "remove_short_edges": ("Remove Short Edges", "short_edges", "Merge edges shorter than the tolerance into their neighbours"),
    "fair": ("Fair Face", "fair", "Smooth the selected B-spline faces (or all) as far as they stay within 0.9 of the tolerance, their edges held: least change plus an exact bending energy"),
    "untrim": ("Untrim Face", "untrim", "Rebuild the selected four-sided faces on B-splines whose natural boundary is their outline (Coons patch of their sides, interior fitted to the old surface within 0.9 of the tolerance)"),
    "fill": ("Fill", "fill", "Remove the selected faces and close the hole with a new face: a plane, or a patch tangent to the faces it continues smoothly. With nothing selected: close the open loops of an open shell (missing faces)"),
}  # fmt: skip
METHODS = {"auto": "Auto", "exact": "Exact (same surface)", "join": "Exact join (B-spline)",
           "analytic": "Analytic refit", "freeform": "B-spline refit",
           "parts": "In parts (two sides)"}  # fmt: skip
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
SPLITS = {"x": "split normal X", "y": "split normal Y", "z": "split normal Z",
          "iso_u": "split along u-iso", "iso_v": "split along v-iso", "two_points": "split by 2 points"}  # fmt: skip
STATUS_TEXT = {"pass": "pass", "warning": "warning", "fail": "fail", "inconclusive": "not decided"}
STATUS_COLOUR = {"pass": STATUS_COLOURS["success"], "warning": STATUS_COLOURS["inconclusive"],
                 "fail": STATUS_COLOURS["failed"], "inconclusive": STATUS_COLOURS["inconclusive"]}  # fmt: skip


def _mm(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3g} mm"


class RepairPanel(QFrame):
    """The workspace's controls. ``requested(name)`` for every button; the session reads the
    editors (``tolerance``, ``angle``, ``method``, ``axis``, ``self_intersection``, ``kind``)."""

    requested = Signal(str)
    kindChanged = Signal(str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("propertyPanel")
        self.title = QLabel("Repair & Edit")
        self.title.setObjectName("propertyHeader")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        page.setObjectName("propertyPage")
        page.setStyleSheet(f"QWidget#propertyPage {{ background: {COLORS.panel}; }}")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(3)
        scroll.setWidget(page)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.title)
        outer.addWidget(scroll, 1)
        self.buttons: dict[str, QPushButton] = {}
        # the preview stays in view below the scrolling controls: outcome, Apply, Cancel
        footer = QFrame()
        footer.setObjectName("repairFooter")
        footer.setStyleSheet(f"QFrame#repairFooter {{ background: {COLORS.panel}; "
                             f"border-top: 1px solid {COLORS.border}; }}")  # fmt: skip
        foot = QVBoxLayout(footer)
        foot.setContentsMargins(8, 4, 8, 6)
        foot.setSpacing(3)
        foot.addWidget(self._caption("Preview"))
        self.outcome = QLabel("Select faces or edges and choose a tool.")
        self.outcome.setWordWrap(True)
        self.outcome.setTextFormat(Qt.TextFormat.RichText)
        foot.addWidget(self.outcome)
        foot.addLayout(self._row(("Apply", "check", "apply", "Make the preview the next version"),
                                 ("Cancel", "cancel", "cancel_preview", "Drop the preview")))  # fmt: skip
        outer.addWidget(footer)

        lay.addWidget(self._caption("Version"))
        self.version = QLabel("")
        self.version.setWordWrap(True)
        lay.addWidget(self.version)
        lay.addLayout(self._row(("Undo", "undo", "undo", "Back to the previous version (Ctrl+Z)"),
                                ("Redo", "redo", "redo", "Forward to the next version (Ctrl+Y)")))  # fmt: skip

        lay.addWidget(self._caption("Selection"))
        kinds = QHBoxLayout()
        self.kind_group = QButtonGroup(self)
        for k, (key, text) in enumerate((("face", "Faces"), ("edge", "Edges"))):
            b = QRadioButton(text)
            b.setChecked(k == 0)
            self.kind_group.addButton(b, k)
            kinds.addWidget(b)
        self.selected = QLabel("nothing selected")
        self.selected.setStyleSheet(f"color: {COLORS.text_secondary};")
        kinds.addStretch(1)
        kinds.addWidget(self.selected)
        lay.addLayout(kinds)
        self.kind_group.idToggled.connect(
            lambda i, on: on and self.kindChanged.emit("face" if i == 0 else "edge"))  # fmt: skip
        lay.addLayout(self._row(("Tangent", "tangent", "select_tangent", "Add the faces reached across smooth edges (normals turning by at most the angle)"),
                                ("Small faces", "small_faces", "select_small", "Select the faces narrower than the tolerance"),
                                ("Extra edges", "remove_edges", "select_extra", "Select the edges Remove Extra Edges would consider"),
                                ("Fillets", "", "select_fillets", "Select the fillets and rounds up to the fillet radius (faces that bend round a tangent edge more than along it and more than their neighbours), and the corner patches where they meet")))  # fmt: skip
        lay.addLayout(self._row(("Clear", "", "select_clear", "Clear the selection"),
                                ("Similar", "", "select_similar", "Add the faces like the selected ones (same surface type, area and perimeter), or the edges like them (same length, sharpness and face types)"),
                                ("Hide", "hide", "hide", "Hide the selected faces"),
                                ("Show all", "show", "show_all", "Show the hidden faces")))  # fmt: skip
        hint = QLabel("Click: one · Ctrl+click: add or remove · Shift+drag: box")
        hint.setStyleSheet(f"color: {COLORS.text_muted}; font-size: 8pt;")
        lay.addWidget(hint)

        lay.addWidget(self._caption("Tolerance"))
        self.tolerance = self._spin(" mm", 0.001, 10.0, DEFAULT_TOLERANCE_MM, 3, 0.01)
        self.angle = self._spin(" deg", 0.5, 89.0, DEFAULT_ANGLE_DEG, 1, 1.0)
        self.fillet = self._spin(" mm", 0.01, 1000.0, DEFAULT_FILLET_MM, 2, 0.5)
        for text, w, tip in (("Repair tolerance", self.tolerance, "Largest change an operation may make, and the bound of refits and edge tolerances"),
                             ("Smooth angle", self.angle, "Edges whose faces' normals turn by more are sharp: never removed, and tangent selection stops there"),
                             ("Fillet radius", self.fillet, "The largest radius the Fillets selection takes")):  # fmt: skip
            row = QHBoxLayout()
            label = QLabel(text)
            label.setStyleSheet(f"color: {COLORS.text_secondary};")
            label.setToolTip(tip)
            row.addWidget(label)
            row.addStretch(1)
            row.addWidget(w)
            lay.addLayout(row)

        lay.addWidget(self._caption("Tools"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        for k, (op, (text, icon_name, tip)) in enumerate(TOOLS.items()):
            grid.addWidget(self._button(text, icon_name, op, tip), k // 2, k % 2)
        last = (len(TOOLS) + 1) // 2
        grid.addWidget(self._button("Check Geometry", "check", "check", "Check the current version: validity, closure, small faces, short edges, entity tolerances, self-intersection and the deviation from the target mesh"), last, 0)
        self.self_intersection = QCheckBox("self-intersection")
        self.self_intersection.setChecked(True)
        grid.addWidget(self.self_intersection, last, 1)
        lay.addLayout(grid)
        options = QHBoxLayout()
        self.method = QComboBox()
        for key, name in METHODS.items():
            self.method.addItem(name, key)
        self.method.setToolTip("Merge Faces: Auto tries exact, the largest face's surface, an analytic surface, a B-spline, then the selection's two sides (a blade split at its leading and trailing edges)")
        self.axis = QComboBox()
        for key, name in SPLITS.items():
            self.axis.addItem(name, key)
        self.axis.setToolTip("Split Face: the plane normal to X, Y or Z through the point clicked on the face (else its centre); the iso line of the face's surface through that point; or the plane through the last two points clicked on the face")
        label = QLabel("Merge")
        label.setStyleSheet(f"color: {COLORS.text_secondary};")
        options.addWidget(label)
        options.addWidget(self.method, 1)
        options.addWidget(self.axis, 1)
        lay.addLayout(options)

        lay.addWidget(self._caption("Check"))
        self.check = QLabel("not checked")
        self.check.setWordWrap(True)
        self.check.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.check)

        lay.addWidget(self._caption("Export current version"))
        lay.addLayout(self._row(("STEP", "export_step", "export_step", "Export the current version as STEP"),
                                ("BREP", "export_brep", "export_brep", "Export the current version as OpenCascade BREP"),
                                ("NX", "export_nx", "export_nx", "Import the current version into a new NX part (imported solid)")))  # fmt: skip
        note = QLabel("The run's report describes its own result. An applied edit clears the "
                      "deviation contour and makes the feature history outdated; Check Geometry "
                      "describes the current version.")  # fmt: skip
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {COLORS.text_muted}; font-size: 8pt; padding-top: 6px;")
        lay.addWidget(note)
        lay.addLayout(self._row(("Close workspace", "", "close", "Leave the repair workspace; the current version stays the result")))
        lay.addStretch(1)

    # -- building --------------------------------------------------------------------------------
    @staticmethod
    def _caption(text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setStyleSheet(f"color: {COLORS.text_muted}; font-size: 7.5pt; font-weight: 600; padding: 8px 0 2px 0;")
        return label

    def _button(self, text: str, icon_name: str, name: str, tip: str) -> QPushButton:
        b = QPushButton(text)
        if icon_name:
            b.setIcon(icons.icon(icon_name))
        b.setToolTip(tip.replace("&&", "&"))
        b.setStyleSheet("text-align: left; padding: 3px 6px;")
        b.clicked.connect(lambda _c=False, n=name: self.requested.emit(n))
        self.buttons[name] = b
        return b

    def _row(self, *items: tuple[str, str, str, str]) -> QHBoxLayout:
        row = QHBoxLayout()
        for text, icon_name, name, tip in items:
            row.addWidget(self._button(text, icon_name, name, tip))
        row.addStretch(1)
        return row

    @staticmethod
    def _spin(suffix: str, lo: float, hi: float, value: float, decimals: int, step: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setValue(value)
        s.setSuffix(suffix)
        return s

    # -- state -----------------------------------------------------------------------------------
    @property
    def kind(self) -> str:
        return "face" if self.kind_group.checkedId() == 0 else "edge"

    def enable(self, *, busy: bool, preview: bool, can_undo: bool, can_redo: bool) -> None:
        idle = not busy
        for name, b in self.buttons.items():
            if name in ("apply", "cancel_preview"):
                b.setEnabled(idle and preview)
            elif name == "undo":
                b.setEnabled(idle and not preview and can_undo)
            elif name == "redo":
                b.setEnabled(idle and not preview and can_redo)
            elif name in TOOLS or name in ("check", "export_step", "export_brep", "export_nx"):
                b.setEnabled(idle and not preview)
            else:
                b.setEnabled(idle or name in ("hide", "show_all", "select_clear"))


def outcome_html(d: dict[str, Any], *, preview: bool) -> str:
    """The before/after block of an operation's outcome."""
    name = TOOLS.get(d.get("operation", ""), (d.get("operation", ""),))[0].replace("&&", "&")
    if not d.get("ok"):
        return (f"<b>{name}</b>: <span style='color:{STATUS_COLOURS['failed']}'>not done</span>"
                f"<br>{d.get('message', '')}")  # fmt: skip
    valid = d.get("valid")
    vtext = (f"<span style='color:{STATUS_COLOURS['success']}'>valid closed solid</span>" if valid
             else f"<span style='color:{STATUS_COLOURS['failed']}'>not a valid closed solid</span>")  # fmt: skip
    lines = [f"<b>{name}</b> {'(preview)' if preview else ''}: {d.get('method', '')}",
             f"Faces {d.get('faces_before')} → <b>{d.get('faces_after')}</b> · "
             f"edges {d.get('edges_before')} → <b>{d.get('edges_after')}</b>",
             f"Change of the geometry: <b>{_mm(d.get('change_mm'))}</b> · largest edge "
             f"tolerance {_mm(d.get('max_tolerance_mm'))}", vtext]  # fmt: skip
    for w in d.get("warnings") or ():
        lines.append(f"<span style='color:{STATUS_COLOURS['inconclusive']}'>{w}</span>")
    return "<br>".join(lines)


def check_html(d: dict[str, Any], before: dict[str, Any] | None = None) -> str:
    """The findings of Check Geometry (deviation before → after when the previous version was
    checked too)."""
    rows = []
    for f in d.get("findings", []):
        c = STATUS_COLOUR.get(f["status"], COLORS.text)
        rows.append(f"<span style='color:{c}'>●</span> {f['check'].replace('_', ' ')}: "
                    f"{STATUS_TEXT.get(f['status'], f['status'])} · {f['message']}")  # fmt: skip
    dev = d.get("figures", {}).get("deviation")
    if dev and before and before.get("figures", {}).get("deviation"):
        rows.append(f"Deviation from the target mesh {_mm(before['figures']['deviation']['max_mm'])}"
                    f" → <b>{_mm(dev['max_mm'])}</b>")  # fmt: skip
    return "<br>".join(rows) or "no findings"


class RepairSession(QObject):
    """The workflow of the workspace for one run at a time (see the module notes). ``window`` is
    the ``MainWindow`` (viewer, bottom panel, exports)."""

    changed = Signal()

    def __init__(self, window: Any) -> None:
        super().__init__(window)
        self.w = window
        self.panel = RepairPanel()
        self.panel.hide()
        self.record: Any = None
        self.preview: dict[str, Any] | None = None
        self.thread: ApiThread | None = None
        self._job = ""
        self._t0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)
        self.panel.requested.connect(self._on_request)
        self.panel.kindChanged.connect(self._on_kind)
        window.viewer.editSelectionChanged.connect(self._on_selection)
        self.shortcuts = []
        for keys, name in ((QKeySequence.StandardKey.Undo, "undo"), (QKeySequence.StandardKey.Redo, "redo")):
            act = QAction(self.panel)
            act.setShortcut(keys)
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            act.setEnabled(False)  # only while open: the Retopology workspace has its own
            act.triggered.connect(lambda _c=False, n=name: self.active and self._on_request(n))
            window.addAction(act)
            self.shortcuts.append(act)

    # -- state -----------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.record is not None

    @property
    def busy(self) -> bool:
        return self.thread is not None

    def available(self, record: Any) -> bool:
        return record is not None and record.step is not None and not self.busy

    def _version(self) -> dict[str, Any]:
        return self.record.edits[self.record.edit_pos]

    def _graph(self) -> dict[str, Any] | None:
        return (self.preview or {}).get("graph") or self._version().get("graph")

    def _refresh(self) -> None:
        if not self.active:
            return
        r = self.record
        v = self._version()
        n = len(r.edits)
        label = v.get("label", "")
        faces = len((v.get("graph") or {}).get("area", ()))
        self.panel.title.setText(f"Repair & Edit — Run {r.index}")
        self.panel.version.setText(f"Version {r.edit_pos} of {n - 1}: {label} ({faces} faces)"
                                   if r.edit_pos else f"Version 0 (the run's result, {faces} faces)"
                                   + (f"; {n - 1} edited version(s)" if n > 1 else ""))  # fmt: skip
        check = v.get("check")
        before = r.edits[r.edit_pos - 1].get("check") if r.edit_pos > 0 else None
        self.panel.check.setText(check_html(check, before) if check else "not checked")
        self.panel.enable(busy=self.busy, preview=self.preview is not None,
                          can_undo=r.edit_pos > 0, can_redo=r.edit_pos < n - 1)  # fmt: skip
        self._on_selection(*self.w.viewer.edit.selection())
        self.changed.emit()

    # -- entering and leaving --------------------------------------------------------------------
    def start(self, record: Any) -> bool:
        """Open the workspace on ``record``'s current geometry (its first version is written by
        the worker: the run's BREP, else its STEP, as BREP)."""
        if not self.available(record):
            return False
        if self.active and self.record is not record:
            self.close()
        self.record = record
        if record.edits:
            self._enter()
            return True
        folder = self._folder()
        source = record.brep or record.original_step
        out = folder / "v000.brep"
        self._run("cad_topology", {"source": str(source), "out": str(out)}, EDIT_TIMEOUT_S,
                  "Opening the repair workspace", lambda g: self._opened(g, out))  # fmt: skip
        return True

    def _folder(self) -> Path:
        base = self.record.folder or Path(tempfile.gettempdir()) / "reshape_edits" / f"run{self.record.index}"
        folder = Path(base) / "edits"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _opened(self, graph: dict[str, Any], out: Path) -> None:
        r = self.record
        r.edits = [{"brep": str(out), "step": str(r.original_step), "label": "the run's result",
                    "graph": graph, "outcome": None, "check": None}]  # fmt: skip
        r.edit_pos = 0
        self._enter()
        # the run's own result checked too, so every edit shows its deviation before and after
        # (self-intersection: the run's validation decided it already)
        QTimer.singleShot(0, lambda: self.check(self_intersection=False))

    def _enter(self) -> None:
        for act in self.shortcuts:
            act.setEnabled(True)
        self.w.show_repair_panel(True)
        self._show_version()
        self.w.bottom.append_log(f"repair workspace opened on run {self.record.index}")

    def _show_version(self, path: str | None = None, changed=()) -> None:
        shape = scene.read_brep(path or self._version()["brep"])
        self.w.viewer.start_edit(shape)
        self.w.viewer.edit.set_kind(self.panel.kind)
        self.w.viewer.edit.set_changed(changed)
        self._refresh()

    def close(self) -> None:
        if not self.active:
            return
        if self.busy:
            self.thread.cancel()
        self.preview = None
        record, self.record = self.record, None
        for act in self.shortcuts:
            act.setEnabled(False)
        self.w.viewer.stop_edit()
        self.w.show_repair_panel(False)
        self.w._show_result_in_viewer(record, defaults=False)
        self.w.update_state()
        self.changed.emit()

    # -- worker ------------------------------------------------------------------------------------
    def _run(self, name: str, params: dict[str, Any], timeout: float, what: str, then) -> None:
        thread = ApiThread(name, params, timeout_s=timeout, parent=self)
        thread.done.connect(lambda res: self._done(res, then))
        thread.failed.connect(self._failed)
        thread.finished.connect(self._finished)
        self.thread, self._job, self._t0 = thread, what, time.monotonic()
        self.w.bottom.set_busy(f"{what}...")
        self.w.bottom.set_stage_colour("running")
        self._timer.start()
        thread.start()
        self.panel.enable(busy=True, preview=False, can_undo=False, can_redo=False)

    def _tick(self) -> None:
        if self.busy:
            self.w.bottom.set_busy(f"{self._job}: {time.monotonic() - self._t0:.0f} s")

    def _done(self, result: Any, then) -> None:
        self.w.bottom.set_idle(f"{self._job}: done in {time.monotonic() - self._t0:.0f} s", 1.0)
        self.w.bottom.set_stage_colour("success")
        then(result)

    def _failed(self, message: str) -> None:
        self.w.bottom.set_idle(f"{self._job} failed: {message}", 0.0)
        self.w.bottom.set_stage_colour("failed")
        self.w.bottom.append_log(f"{self._job} failed: {message}")
        if self.record is not None and not self.record.edits:
            self.record = None  # the workspace never opened

    def _finished(self) -> None:
        self._timer.stop()
        thread, self.thread = self.thread, None
        if thread is not None:
            thread.deleteLater()
        self._refresh()
        self.w.update_state()

    # -- requests ------------------------------------------------------------------------------------
    def _on_kind(self, kind: str) -> None:
        if self.active:
            self.w.viewer.edit.set_kind(kind)
            self._on_selection(*self.w.viewer.edit.selection())

    def _on_selection(self, kind: str, indices: list) -> None:
        n = len(indices)
        word = "face" if kind == "face" else "edge"
        self.panel.selected.setText(f"{n} {word}{'s' if n != 1 else ''} selected" if n else "nothing selected")

    def _on_request(self, name: str) -> None:
        if not self.active:
            return
        ev = self.w.viewer.edit
        tol, ang = self.panel.tolerance.value(), self.panel.angle.value()
        graph = self._graph()
        if name == "select_tangent" and graph:
            ev.set_selection("face", api.select_tangent_faces(graph, sorted(ev.faces), ang))
        elif name == "select_small" and graph:
            self._set_kind("face")
            ev.set_selection("face", api.select_small_faces(graph, tol))
        elif name == "select_extra" and graph:
            self._set_kind("edge")
            ev.set_selection("edge", api.select_extra_edges(graph, ang))
        elif name == "select_fillets" and graph:
            self._set_kind("face")
            ev.set_selection("face", api.select_fillets(graph, self.panel.fillet.value()))
        elif name == "select_similar" and graph:
            kind, picked = ev.selection()
            if picked:
                ev.set_selection(kind, api.select_similar(graph, kind, picked))
        elif name == "select_clear":
            ev.clear_selection()
        elif name == "hide":
            ev.hide_selected()
        elif name == "show_all":
            ev.show_all()
        elif name in TOOLS:
            self.operate(name)
        elif name == "check":
            self.check()
        elif name == "apply":
            self.apply()
        elif name == "cancel_preview":
            self.cancel()
        elif name in ("undo", "redo") and not self.busy and self.preview is None:
            self.move(-1 if name == "undo" else 1)
        elif name in ("export_step", "export_brep"):
            self.w.export_result(name.split("_")[1], nodes=None)
        elif name == "export_nx":
            self.w.export_nx(features=False)
        elif name == "close":
            self.close()
        self._on_selection(*ev.selection())

    def _set_kind(self, kind: str) -> None:
        self.panel.kind_group.button(0 if kind == "face" else 1).setChecked(True)

    # -- operations ------------------------------------------------------------------------------------
    def operate(self, op: str) -> None:
        """Run ``op`` on the current version and selection; its result comes back as a preview."""
        if self.busy or self.preview is not None:
            return
        ev = self.w.viewer.edit
        faces, edges = sorted(ev.faces), sorted(ev.edges)
        params: dict[str, Any] = {"operation": op, "source": self._version()["brep"],
                                  "tolerance_mm": self.panel.tolerance.value(),
                                  "angle_deg": self.panel.angle.value()}  # fmt: skip
        if op in ("merge_faces", "delete_faces", "split_face") and not faces:
            self.panel.outcome.setText(f"Select the faces for {TOOLS[op][0].replace('&&', '&')} first.")
            return
        if op == "merge_faces":
            params.update(faces=faces, method=self.panel.method.currentData())
        elif op == "delete_faces":
            params["faces"] = faces
        elif op == "remove_small_faces":
            params["faces"] = faces or None
        elif op in ("remove_extra_edges", "fix_inexact_edges"):
            params["edges"] = edges or None
        elif op == "simplify":
            params["faces"] = faces or None
        elif op == "fill":
            params["faces"] = faces
        elif op == "fair":
            params["faces"] = faces or None
        elif op == "untrim":
            params["faces"] = faces
        elif op == "split_face":
            centre = (self._graph() or {}).get("centre", [])
            k = faces[0]
            if k >= len(centre):
                return
            rays, mode = ev.rays_on(k), self.panel.axis.currentData()
            params.update(faces=[k], point=centre[k], ray=rays[-1] if rays else None)
            if mode == "two_points":
                if len(rays) < 2:
                    self.panel.outcome.setText("Click the selected face at two points first.")
                    return
                params.update(ray=rays[-2], ray2=rays[-1], split_mode=mode)
            elif mode in ("iso_u", "iso_v"):
                params["split_mode"] = mode
            else:
                params.update(normal=AXES[mode], split_mode="plane")
        out = self._folder() / f"v{self.record.edit_pos + 1:03d}_{op}.brep"
        params["out"] = str(out)
        self._run("edit_cad", params, EDIT_TIMEOUT_S, TOOLS[op][0].replace("&&", "&"), self._previewed)

    def _previewed(self, d: dict[str, Any]) -> None:
        self.w.bottom.append_log(" · ".join(str(x) for x in (d.get("operation"), d.get("method") or d.get("message"),
                                 f"faces {d.get('faces_before')} -> {d.get('faces_after')}", f"change {_mm(d.get('change_mm'))}")))  # fmt: skip
        if not d.get("ok") or not d.get("out"):
            self.panel.outcome.setText(outcome_html(d, preview=False))
            return
        self.preview = d
        self.panel.outcome.setText(outcome_html(d, preview=True))
        self._show_version(d["out"], d.get("changed_faces") or ())

    def apply(self) -> None:
        d, r = self.preview, self.record
        if d is None or r is None:
            return
        self.preview = None
        r.edits = r.edits[: r.edit_pos + 1] + [{
            "brep": d["out"], "step": d.get("step"), "label": TOOLS[d["operation"]][0].replace("&&", "&") + (f" ({d['method']})" if d.get("method") else ""),
            "graph": d.get("graph"), "outcome": d, "check": None}]  # fmt: skip
        r.edit_pos += 1
        self._invalidate()
        self.panel.outcome.setText(outcome_html(d, preview=False) + "<br><i>applied</i>")
        self._show_version(changed=d.get("changed_faces") or ())
        self.w.bottom.append_log(f"run {r.index}: version {r.edit_pos} applied ({r.edits[-1]['label']})")
        self.check()  # the edited solid is checked again

    def cancel(self) -> None:
        if self.preview is None:
            return
        self.preview = None
        self.panel.outcome.setText("Preview dropped.")
        self._show_version()

    def move(self, step: int) -> None:
        r = self.record
        pos = r.edit_pos + step
        if not 0 <= pos < len(r.edits):
            return
        r.edit_pos = pos
        self._invalidate()
        self._show_version()

    def _invalidate(self) -> None:
        """A new current geometry: the deviation contour belongs to the previous one."""
        r = self.record
        r.field, r.field_state = None, "none"
        self.w.viewer.clear("deviation")
        self.w.refresh_tree()

    def check(self, self_intersection: bool | None = None) -> None:
        if self.busy or self.record is None:
            return
        r = self.record
        si = self.panel.self_intersection.isChecked() if self_intersection is None else self_intersection
        params = {"source": self._version()["brep"], "tolerance_mm": self.panel.tolerance.value(),
                  "self_intersection": si}  # fmt: skip
        if r.request.mode in (1, 2) and r.mesh and Path(r.mesh).is_file():
            params.update(target_mesh=r.mesh, mesh_unit_factor=r.request.unit_factor)
        version = r.edit_pos
        self._run("check_cad", params, CHECK_TIMEOUT_S, "Check Geometry",
                  lambda d: self._checked(version, d))  # fmt: skip

    def _checked(self, version: int, d: dict[str, Any]) -> None:
        r = self.record
        if r is None or version >= len(r.edits):
            return
        r.edits[version]["check"] = d
        bad = sorted({k for f in d.get("findings", []) if f["status"] in ("fail", "warning")
                      for k in f["faces"]})  # fmt: skip
        if bad and version == r.edit_pos and self.preview is None:
            self._set_kind("face")
            self.w.viewer.edit.set_selection("face", bad)
        self.w.bottom.append_log(f"Check Geometry (run {r.index}, version {version}): {d.get('status')}")


__all__ = ["RepairPanel", "RepairSession", "check_html", "outcome_html"]
