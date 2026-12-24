# ruff: noqa: E501
"""The Retopology workspace (report 34): Mode 1's automatic segmentation of the project's mesh,
edited by hand, then reconstructed and sewn into a solid by Mode 1's own fitters and builder.
The panel takes the place of the property panel, as the repair workspace's does; the viewport
draws the network (``retopoview``) and hands every click's view ray to this session.

**Editing** runs in this process (``reshape.api.retopo.apply``: fast array operations), so the
view follows each click: select regions, curves or topology vertices; merge regions; split a
region along a curve drawn on the mesh (clicks joined by paths on the mesh, from its boundary to
its boundary); paint triangles into a region (brush); add, move and remove topology vertices;
choose a region's surface (automatic, an analytic kind, B-spline, closed tube) and lock it; set a
curve's continuity (G0, G1). Every edit is a version: **Undo** and **Redo** move between them.

**Reconstruction** runs in a worker process (``reshape.api.retopo.build``): every region is
fitted (unchanged regions come from the session's cache, so a patch is reconstructed
independently of the others), the patches are sewn into a solid, and the solid is checked and
measured against the mesh. The solid and the deviation of every mesh vertex are shown;
**Export STEP** writes the solid, compares the file with it and puts the report of its build beside it.
"""

from __future__ import annotations

import html
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import reshape.api as api

from . import scene
from .jobs import ApiThread
from .theme import COLORS

DEFAULT_TOLERANCE_MM = 0.10
DEFAULT_BRUSH_MM = 2.0
START_TIMEOUT_S = 1800.0
BUILD_TIMEOUT_S = 3600.0
KINDS = {"auto": "Automatic (as Mode 1)", "plane": "Plane", "cylinder": "Cylinder", "cone": "Cone",
         "sphere": "Sphere", "torus": "Torus", "bspline": "B-spline", "tube": "Closed tube (B-spline)"}  # fmt: skip
CROSSING = {"pass": "does not cross itself", "fail": "<b>crosses itself</b>",
            "inconclusive": "self-intersection not decided"}  # fmt: skip
CONTINUITY = {"auto": "Automatic (from the mesh)", "G0": "G0 (position)", "G1": "G1 (tangent)"}
SELECT = ("region", "curve", "vertex")
TOOLS = {  # name: (button text, tooltip); tools that take clicks
    "draw": ("Draw curve", "Click points on the mesh: they are joined by paths on the mesh. Start and end on the region's boundary, then Finish (Enter) to split the region along the curve"),
    "brush": ("Brush", "Click on the mesh to move the triangles within the brush radius into the selected region (none selected: a new region)"),
    "add_vertex": ("Add vertex", "Click on a region boundary to make the nearest boundary vertex a topology vertex (its curve is split there)"),
    "move_vertex": ("Move vertex", "Select a vertex you added, then click on a boundary where it should go"),
}  # fmt: skip


def _mm(v: Any) -> str:
    return "-" if v is None else f"{float(v):.3g} mm"


class RetopoPanel(QFrame):
    """The controls of the workspace. Signal ``requested(name)`` for every button."""

    requested = Signal(str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("propertyPanel")
        self.title = QLabel("Retopology")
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

        lay.addWidget(self._caption("Version"))
        self.version = QLabel("")
        self.version.setWordWrap(True)
        lay.addWidget(self.version)
        lay.addLayout(self._row(("Undo", "undo", "Undo the last edit (Ctrl+Z)"),
                                ("Redo", "redo", "Redo (Ctrl+Y)")))  # fmt: skip
        tol = QHBoxLayout()
        tol.addWidget(QLabel("Tolerance"))
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.001, 10.0)
        self.tolerance.setDecimals(3)
        self.tolerance.setSingleStep(0.01)
        self.tolerance.setValue(DEFAULT_TOLERANCE_MM)
        self.tolerance.setSuffix(" mm")
        self.tolerance.setToolTip("The fit and sewing tolerance of the reconstruction (Mode 1's; default 0.10 mm). A new value restarts from Mode 1's segmentation")
        tol.addWidget(self.tolerance)
        tol.addStretch(1)
        lay.addLayout(tol)

        lay.addWidget(self._caption("Select"))
        self.select_group = QButtonGroup(self)
        row = QHBoxLayout()
        for k, (key, text) in enumerate((("region", "Regions"), ("curve", "Curves"), ("vertex", "Vertices"))):
            rb = QRadioButton(text)
            rb.setToolTip(f"Clicks select {text.lower()} (Ctrl+click: several regions)")
            self.select_group.addButton(rb, k)
            row.addWidget(rb)
            rb.toggled.connect(lambda on, n=key: on and self.requested.emit(f"select:{n}"))
        self.select_group.button(0).setChecked(True)
        row.addStretch(1)
        lay.addLayout(row)
        self.selection = QLabel("Nothing selected.")
        self.selection.setWordWrap(True)
        self.selection.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.selection)

        lay.addWidget(self._caption("Regions"))
        lay.addLayout(self._row(("Merge", "merge", "Merge the selected regions into one (they must touch)"),
                                ("Draw curve", "tool:draw", TOOLS["draw"][1])))  # fmt: skip
        lay.addLayout(self._row(("Finish curve", "finish", "Split the region along the drawn curve (Enter)"),
                                ("Cancel curve", "cancel_draft", "Drop the drawn curve (Esc)")))  # fmt: skip
        brush = QHBoxLayout()
        brush.addWidget(self._button("Brush", "tool:brush", TOOLS["brush"][1]))
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.01, 1000.0)
        self.radius.setDecimals(2)
        self.radius.setValue(DEFAULT_BRUSH_MM)
        self.radius.setSuffix(" mm")
        self.radius.setToolTip("Brush radius")
        brush.addWidget(self.radius)
        brush.addStretch(1)
        lay.addLayout(brush)
        surf = QHBoxLayout()
        surf.addWidget(QLabel("Surface"))
        self.kind = QComboBox()
        for key, text in KINDS.items():
            self.kind.addItem(text, key)
        self.kind.setToolTip("The surface the selected regions are reconstructed with")
        self.kind.activated.connect(lambda _i: self.requested.emit("set_spec"))
        surf.addWidget(self.kind, 1)
        lay.addLayout(surf)
        self.locked = QCheckBox("Locked")
        self.locked.setToolTip("A locked region keeps its triangles: merges, splits, the brush and the repairs of a build leave it alone")
        self.locked.clicked.connect(lambda _c: self.requested.emit("set_spec"))
        lay.addWidget(self.locked)

        lay.addWidget(self._caption("Curves"))
        cont = QHBoxLayout()
        cont.addWidget(QLabel("Continuity"))
        self.continuity = QComboBox()
        for key, text in CONTINUITY.items():
            self.continuity.addItem(text, key)
        self.continuity.setToolTip("G0: the patches meet; G1: they meet tangentially (B-spline patches are refitted to the neighbour's tangent plane along the curve)")
        self.continuity.activated.connect(lambda _i: self.requested.emit("set_continuity"))
        cont.addWidget(self.continuity, 1)
        lay.addLayout(cont)

        lay.addWidget(self._caption("Topology vertices"))
        lay.addLayout(self._row(("Add", "tool:add_vertex", TOOLS["add_vertex"][1]),
                                ("Move", "tool:move_vertex", TOOLS["move_vertex"][1]),
                                ("Remove", "remove_vertex", "Remove the selected vertex (one you added; junctions of three regions stay)")))  # fmt: skip

        lay.addWidget(self._caption("Reconstruct"))
        lay.addLayout(self._row(("Fit selected", "fit", "Fit the selected regions only and show their errors"),
                                ("Build solid", "build", "Fit every changed region (the others from the cache), sew the patches into a solid, check it and measure it against the mesh")))  # fmt: skip
        self.show_group = QButtonGroup(self)
        row = QHBoxLayout()
        for k, (key, text) in enumerate((("regions", "Regions"), ("solid", "Solid"), ("deviation", "Deviation"))):
            rb = QRadioButton(text)
            self.show_group.addButton(rb, k)
            row.addWidget(rb)
            rb.toggled.connect(lambda on, n=key: on and self.requested.emit(f"show:{n}"))
        self.show_group.button(0).setChecked(True)
        row.addStretch(1)
        lay.addLayout(row)
        self.report = QLabel("Not built yet.")
        self.report.setWordWrap(True)
        self.report.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.report)
        lay.addLayout(self._row(("Export STEP...", "export_step", "Write the built solid as STEP"),
                                ("Close workspace", "close", "Leave the Retopology workspace (the session's files stay in its folder)")))  # fmt: skip
        self.message = QLabel("")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        lay.addStretch(1)

    @staticmethod
    def _caption(text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setStyleSheet(f"color: {COLORS.text_muted}; font-size: 7.5pt; font-weight: 600; padding: 8px 0 2px 0;")
        return label

    def _button(self, text: str, name: str, tip: str) -> QPushButton:
        b = QPushButton(text)
        b.setToolTip(tip)
        b.setStyleSheet("text-align: left; padding: 3px 6px;")
        if name.startswith("tool:"):
            b.setCheckable(True)
        b.clicked.connect(lambda _c=False, n=name: self.requested.emit(n))
        self.buttons[name] = b
        return b

    def _row(self, *items: tuple[str, str, str]) -> QHBoxLayout:
        row = QHBoxLayout()
        for text, name, tip in items:
            row.addWidget(self._button(text, name, tip))
        row.addStretch(1)
        return row

    @property
    def select_kind(self) -> str:
        return SELECT[max(0, self.select_group.checkedId())]

    @property
    def show_kind(self) -> str:
        return ("regions", "solid", "deviation")[max(0, self.show_group.checkedId())]

    def set_tool(self, tool: str) -> None:
        for name, b in self.buttons.items():
            if name.startswith("tool:"):
                b.setChecked(name == f"tool:{tool}")

    def enable(self, *, busy: bool, can_undo: bool, can_redo: bool, built: bool, drafting: bool,
               regions: int, curve: bool, vertex: bool) -> None:  # fmt: skip
        on = {"undo": can_undo, "redo": can_redo, "merge": regions >= 2, "finish": drafting,
              "cancel_draft": drafting, "remove_vertex": vertex, "fit": regions >= 1,
              "build": True, "export_step": built, "close": True}  # fmt: skip
        for name, b in self.buttons.items():
            b.setEnabled(not busy and on.get(name, True))
        self.buttons["close"].setEnabled(True)
        self.kind.setEnabled(not busy and regions >= 1)
        self.locked.setEnabled(not busy and regions >= 1)
        self.continuity.setEnabled(not busy and curve)
        self.tolerance.setEnabled(not busy)
        for b in self.show_group.buttons()[1:]:
            b.setEnabled(built)


LISTED = 6  # lines of the window on what is to blame


def _blamed(r: dict[str, Any]) -> list[str]:
    """What a build says of the regions that did not get a sound face of their own: what kind of
    problem it is, and the neighbours whose surfaces have no curve in common with theirs; then of
    the solid (but for ``failed``, which stands above), and how much is not listed."""
    stages = (r.get("network_consistency") or {}).get("stages", ())
    found = [f for s in stages for f in s["listed"] if not f["resolved"]]
    here = [f for f in found if f["entity"] != "solid" or f["detail"] != r.get("failed")]
    out = []
    for f in sorted(here, key=lambda f: f["entity"] == "solid"):
        beside = "no common curve with" if f["entity"] != "solid" else "to blame:"
        beside = f"; {beside} {', '.join(f['faces'])}" if f.get("faces") else ""
        out.append(html.escape(f"{f['entity']}, {f['kind']}: {f['detail']}{beside}"))
    more = sum(s["unresolved"] for s in stages) - (len(found) - len(here)) - len(out[:LISTED])
    return out[:LISTED] + ([f"and {more} more"] if more > 0 else [])


class RetopoSession(QObject):
    """The workflow of the workspace (see the module notes). ``window`` is the ``MainWindow``."""

    changed = Signal()

    def __init__(self, window: Any) -> None:
        super().__init__(window)
        self.w = window
        self.panel = RetopoPanel()
        self.panel.hide()
        self.history: Any = None  # reshape.api.retopo.History of networks
        self.view: dict[str, Any] | None = None
        self.mesh = ""
        self.folder: Path | None = None
        self.tool = ""
        self.regions: list[int] = []
        self.curve: tuple | None = None
        self.vertex: int | None = None
        self.draft: list[tuple[list, int]] = []  # the clicks of the curve being drawn
        self.draft_region: int | None = None
        self.built: dict[str, Any] | None = None
        self.fits: dict[int, dict] = {}
        self.thread: ApiThread | None = None
        self._job, self._t0, self._saved = "", 0.0, 0
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)
        self.panel.requested.connect(self._on_request)
        window.viewer.retopoClicked.connect(self._on_click)
        self.shortcuts = []
        for keys, name in ((QKeySequence.StandardKey.Undo, "undo"), (QKeySequence.StandardKey.Redo, "redo"),
                           (QKeySequence(Qt.Key.Key_Return), "finish"), (QKeySequence(Qt.Key.Key_Escape), "cancel_draft")):  # fmt: skip
            act = QAction(self.panel)
            act.setShortcut(keys)
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            act.setEnabled(False)
            act.triggered.connect(lambda _c=False, n=name: self.active and self._on_request(n))
            window.addAction(act)
            self.shortcuts.append(act)

    # -- state -----------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.history is not None

    @property
    def busy(self) -> bool:
        return self.thread is not None

    @property
    def net(self) -> Any:
        return self.history.current

    def _refresh(self) -> None:
        if not self.active:
            return
        h = self.history
        v = self.view or {}
        n_reg = len(v.get("regions", ()))
        self.panel.title.setText(f"Retopology — {Path(self.mesh).name}")
        self.panel.version.setText(f"{n_reg} regions, {len(v.get('curves', ()))} curves, "
                                   f"{len(v.get('topology_vertices', ()))} vertices"
                                   + (f"; problems: {'; '.join(v['problems'])}" if v.get("problems") else ""))  # fmt: skip
        self.panel.set_tool(self.tool)
        self.panel.enable(busy=self.busy, can_undo=h.can_undo(), can_redo=h.can_redo(),
                          built=bool(self.built and self.built.get("brep")), drafting=len(self.draft) >= 2,
                          regions=len(self.regions), curve=self.curve is not None,
                          vertex=self.vertex is not None and self.vertex in (v.get("corners") or ()))  # fmt: skip
        self.panel.selection.setText(self._selection_html())
        self.w.viewer.retopo.set_selection(self.regions, self.curve, self.vertex)
        self.changed.emit()

    def _selection_html(self) -> str:
        v = self.view or {}
        rows = {int(r["region"]): r for r in v.get("regions", ())}
        if self.regions:
            out = []
            for r in self.regions[:6]:
                row = rows.get(r, {})
                fit = self.fits.get(r)
                text = (f"<b>R{r}</b>: {KINDS.get(row.get('kind', 'auto'), row.get('kind'))}"
                        f"{' (locked)' if row.get('locked') else ''}, {row.get('triangles', 0)} triangles, "
                        f"{row.get('area', 0.0):.4g} mm²")  # fmt: skip
                if fit:
                    text += (f"; fit {fit.get('kind')}: max {_mm(fit.get('max_resid_mm'))}"
                             + ("" if fit.get("ok") else f" <i>refused: {fit.get('reason', '')}</i>"))  # fmt: skip
                out.append(text)
            return "<br>".join(out) + ("<br>..." if len(self.regions) > 6 else "")
        if self.curve is not None:
            c = next((c for c in v.get("curves", ()) if tuple(c["key"]) == self.curve), None)
            if c is not None:
                measured = next((m for m in (self.built or {}).get("curves", ()) if tuple(m.get("key", ())) == self.curve), None)
                angle = measured.get("angle_deg") if measured else None
                extra = "" if measured is None else (f"; built: gap {_mm(measured.get('gap_mm'))}, "
                                                    f"normals {'-' if angle is None else f'{angle:.3g}°'} apart")  # fmt: skip
                return (f"<b>Curve</b> between R{c['regions'][0]} and R{c['regions'][1]}: "
                        f"{len(c['chain'])} mesh vertices{' (closed)' if c['closed'] else ''}, "
                        f"continuity {c['continuity']}{extra}")  # fmt: skip
        if self.vertex is not None:
            kind = "added corner" if self.vertex in (v.get("corners") or ()) else "junction"
            return f"<b>Vertex</b> {self.vertex} ({kind})"
        return "Nothing selected." if not self.tool else TOOLS[self.tool][1]

    # -- entering and leaving --------------------------------------------------------------------
    def available(self) -> bool:
        p = self.w.project
        return bool(p.mesh) and p.mode in (1, 2) and not self.busy

    def start(self) -> bool:
        """Open the workspace on the project's mesh: Mode 1's segmentation at the tolerance."""
        if not self.available():
            return False
        p = self.w.project
        self.mesh = str(p.mesh)
        base = Path(p.output_dir) if p.output_dir else Path(tempfile.gettempdir()) / "reshape_retopo"
        self.folder = base / "retopo" / f"{Path(self.mesh).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
        tol = float(self.panel.tolerance.value())
        self._run("retopo.start", {"mesh_file": self.mesh, "folder": str(self.folder),
                                   "tolerance_mm": tol, "unit_factor": float(p.mesh_factor)},
                  START_TIMEOUT_S, "Segmenting the mesh for Retopology", self._opened)  # fmt: skip
        return True

    def _opened(self, view: dict[str, Any]) -> None:
        net = api.retopo.load(view["file"])
        self.history = api.retopo.History(net)
        self.view = api.retopo.network_view(net)
        self.regions, self.curve, self.vertex, self.built = [], None, None, None
        self.fits = {int(r): f for r, f in (view.get("fits") or {}).items()}  # Mode 1's own
        self._clear_draft()
        self.w.show_retopo_panel(True)
        for a in self.shortcuts:
            a.setEnabled(True)
        viewer = self.w.viewer
        for role in ("deformed", "segmentation", "result", "reference"):
            if role in viewer.loaded():
                viewer.set_visible([role], False)
        viewer.retopo.start(self.view)
        viewer.fit_all()
        self.w.bottom.append_log(f"retopology: {len(self.view['regions'])} regions from Mode 1's "
                                 f"segmentation of {Path(self.mesh).name} (session {self.folder})")  # fmt: skip
        self._refresh()

    def close(self) -> None:
        if not self.active and not self.busy:
            return
        if self.busy:
            self.thread.cancel()
        self.history, self.view, self.built = None, None, None
        for a in self.shortcuts:
            a.setEnabled(False)
        viewer = self.w.viewer
        viewer.retopo.stop()
        for role in ("deviation", "result"):
            viewer.clear(role)
        for role in ("deformed", "reference"):
            if role in viewer.loaded():
                viewer.set_visible([role], True)
        self.w.show_retopo_panel(False)
        record = self.w.active_record()
        if record is not None:
            self.w._show_result_in_viewer(record, defaults=False)
        self.w.update_state()
        self.changed.emit()

    # -- edits -------------------------------------------------------------------------------------
    def _apply(self, op: str, **args: Any) -> bool:
        new, message = api.retopo.apply(self.net, op, **args)
        if new is None:
            self.panel.message.setText(f"{op.replace('_', ' ')}: {message}")
            return False
        self.history.push(new)
        self._show_current(f"{op.replace('_', ' ')}: done")
        return True

    def _show_current(self, message: str = "") -> None:
        self.view = api.retopo.network_view(self.net)
        self.w.viewer.retopo.set_network(self.view)
        self.panel.message.setText(message)
        self._refresh()

    def _clear_draft(self) -> None:
        self.draft, self.draft_region = [], None
        if self.w.viewer.retopo.active:
            self.w.viewer.retopo.set_draft(None)

    def _on_request(self, name: str) -> None:
        if not self.active or (self.busy and name != "close" and not name.startswith("show:")):
            return  # view switches stay free while a worker runs
        if name.startswith("select:"):
            self.tool = ""
            self.regions, self.curve, self.vertex = [], None, None
            self._refresh()
        elif name.startswith("tool:"):
            tool = name.split(":", 1)[1]
            self.tool = "" if self.tool == tool else tool
            if self.tool != "draw":
                self._clear_draft()
            self._refresh()
        elif name.startswith("show:"):
            self._show_mode(name.split(":", 1)[1])
        elif name == "undo" and self.history.can_undo():
            self.history.undo()
            self._show_current("undone")
        elif name == "redo" and self.history.can_redo():
            self.history.redo()
            self._show_current("redone")
        elif name == "merge" and len(self.regions) >= 2:
            if self._apply("merge_regions", regions=list(self.regions)):
                self.regions = [min(self.regions)] if min(self.regions) in self.net.labels else []
                self._refresh()
        elif name == "finish" and len(self.draft) >= 2:
            self._finish_draft()
        elif name == "cancel_draft":
            self._clear_draft()
            self._refresh()
        elif name == "remove_vertex" and self.vertex is not None:
            if self._apply("remove_corner", vertex=int(self.vertex)):
                self.vertex = None
                self._refresh()
        elif name == "set_spec" and self.regions:
            kind = self.panel.kind.currentData()
            locked = self.panel.locked.isChecked()
            net = self.net
            for r in self.regions:
                new, message = api.retopo.apply(net, "set_spec", region=r, kind=kind, locked=locked)
                if new is None:
                    self.panel.message.setText(f"surface of R{r}: {message}")
                    return
                net = new
            self.history.push(net)
            self._show_current(f"surface {KINDS[kind]}{' (locked)' if locked else ''} for {len(self.regions)} region(s)")
        elif name == "set_continuity" and self.curve is not None:
            a, b = self.curve[0], self.curve[1]
            self._apply("set_continuity", a=int(a), b=int(b), value=self.panel.continuity.currentData())
        elif name == "fit" and self.regions:
            self._build(regions=list(self.regions), fit_only=True)
        elif name == "build":
            self._build()
        elif name == "export_step":
            self._export()
        elif name == "close":
            self.close()

    # -- clicks ----------------------------------------------------------------------------------
    def _on_click(self, ray: tuple, mode: str) -> None:
        if not self.active or self.busy:
            return
        hit = api.retopo.pick(self.net, ray[:3], ray[3:6])
        if hit is None:
            if not self.tool and mode != "toggle":
                self.regions, self.curve, self.vertex = [], None, None
                self._refresh()
            return
        tool = self.tool
        if tool == "draw":
            self._draw_to(hit)
        elif tool == "brush":
            tris = api.retopo.brush(self.net, hit["triangle"], hit["point"], self.panel.radius.value())
            region = self.regions[0] if self.regions else None
            if self._apply("assign_triangles", triangles=tris.tolist(), region=region) and region is None:
                self.regions = [int(self.net.labels[int(hit["triangle"])])]
                self._refresh()
        elif tool == "add_vertex":
            v = hit.get("boundary_vertex")
            if v is None:
                self.panel.message.setText("add vertex: click on a region boundary")
            elif self._apply("add_corner", vertex=int(v)):
                self.vertex = int(v)
                self._refresh()
        elif tool == "move_vertex":
            v = hit.get("boundary_vertex")
            if self.vertex is None:
                tv = hit.get("topology_vertex")
                self.vertex = None if tv is None else int(tv)
                self._refresh()
            elif v is None:
                self.panel.message.setText("move vertex: click on a region boundary")
            elif self._apply("move_corner", vertex=int(self.vertex), to=int(v)):
                self.vertex = int(v)
                self._refresh()
        else:
            self._select(hit, mode)

    def _select(self, hit: dict[str, Any], mode: str) -> None:
        kind = self.panel.select_kind
        self.curve, self.vertex = None, None
        if kind == "region":
            r = int(hit["region"])
            if mode == "toggle":
                self.regions = [x for x in self.regions if x != r] if r in self.regions else [*self.regions, r]
            else:
                self.regions = [r]
            spec = next((x for x in self.view["regions"] if int(x["region"]) == r), None)
            if spec is not None:
                self.panel.kind.setCurrentIndex(max(0, self.panel.kind.findData(spec["kind"])))
                self.panel.locked.setChecked(bool(spec["locked"]))
        elif kind == "curve":
            self.regions = []
            self.curve = self._nearest_curve(np.asarray(hit["point"], float))
            c = next((c for c in self.view["curves"] if tuple(c["key"]) == self.curve), None)
            if c is not None:
                self.panel.continuity.setCurrentIndex(max(0, self.panel.continuity.findData(c["continuity"])))
        else:
            self.regions = []
            tv = hit.get("topology_vertex")
            self.vertex = None if tv is None else int(tv)
        self._refresh()

    def _nearest_curve(self, point: np.ndarray) -> tuple | None:
        V = np.asarray(self.view["vertices"])
        best, key = np.inf, None
        for c in self.view["curves"]:
            d = float(np.min(np.linalg.norm(V[np.asarray(c["chain"])] - point, axis=1)))
            if d < best:
                best, key = d, tuple(c["key"])
        return key

    def _draw_to(self, hit: dict[str, Any]) -> None:
        """A click of the curve being drawn: the curve through the clicks, projected on the
        mesh (``reshape.api.retopo.cut``), is previewed; the first click goes to the boundary."""
        pick = (list(hit["point"]), int(hit["triangle"]))
        if not self.draft:
            self.draft_region = int(hit["region"])
            self.draft = [pick]
            self.panel.message.setText("curve started: click the next points, end on the boundary, then Finish (Enter)")
            self._refresh()
            return
        try:
            new, chain = api.retopo.cut(self.net, [*self.draft, pick], self.draft_region,
                                        first_on_boundary=True, last_on_boundary=False)  # fmt: skip
        except ValueError as exc:
            self.panel.message.setText(f"draw curve: {exc}")
            return
        self.draft.append(pick)
        self.w.viewer.retopo.set_draft(np.asarray(new.vertices)[np.asarray(chain)])
        self.panel.message.setText(f"curve: {len(self.draft)} points; Finish (Enter) splits the region (the last point goes to the boundary)")
        self._refresh()

    def _finish_draft(self) -> None:
        """Cut the mesh along the drawn curve (its ends on the boundary) and split the region
        along it: one version."""
        try:
            new, chain = api.retopo.cut(self.net, self.draft, self.draft_region)
        except ValueError as exc:
            self.panel.message.setText(f"draw curve: {exc}")
            return
        split, message = api.retopo.apply(new, "split_region", path=chain)
        if split is None:
            self.panel.message.setText(f"split region: {message}")
            return
        self.history.push(split)
        self._clear_draft()
        self.regions = []
        self._show_current("split region: done (the mesh was refined along the curve)")

    # -- reconstruction (worker process) ---------------------------------------------------------
    def _save_current(self) -> str:
        self._saved += 1
        return str(api.retopo.save(self.net, self.folder / f"v{self._saved:03d}"))

    def _build(self, regions: list[int] | None = None, *, fit_only: bool = False) -> None:
        net_file = self._save_current()
        if fit_only:
            self._run("retopo.fit", {"network_file": net_file, "regions": regions}, BUILD_TIMEOUT_S,
                      f"Fitting {len(regions)} region(s)", self._fitted)  # fmt: skip
            return
        out = str(self.folder / f"v{self._saved:03d}.brep")
        self._run("retopo.build", {"network_file": net_file, "out_brep": out}, BUILD_TIMEOUT_S,
                  "Reconstructing the solid", self._built)  # fmt: skip

    def _fitted(self, fits: dict[int, dict]) -> None:
        self.fits.update({int(r): f for r, f in fits.items()})
        bad = [r for r, f in fits.items() if not f.get("ok")]
        self.panel.message.setText(f"fitted {len(fits)} region(s)" + (f"; refused: {', '.join(f'R{r}' for r in bad)}" if bad else ""))

    def _built(self, result: dict[str, Any]) -> None:
        self.built = result
        self.fits.update({int(r): f for r, f in result.get("fits", {}).items()})
        self.panel.report.setText(self._report_html(result))
        viewer = self.w.viewer
        if result.get("brep"):
            viewer.set_shape("result", scene.read_brep(result["brep"]), fit=False)
            dev = result.get("deviation")
            if dev is not None:
                viewer.set_deviation(np.asarray(self.view["vertices"]), np.asarray(self.view["triangles"]),
                                     np.asarray(self.view["labels"]), np.asarray(dev, float),
                                     "Deviation from the mesh", show=False)  # fmt: skip
            self.panel.show_group.button(1).setChecked(True)
            self._show_mode("solid")
        self._refresh()

    @staticmethod
    def _report_html(r: dict[str, Any]) -> str:
        blamed = _blamed(r)
        if not r.get("brep"):
            why = r.get("failed") or "the patches did not sew into a solid"
            return "<br>".join([f"<b>Not built</b>: {html.escape(why)}", *blamed])
        level = {"complete": "Complete solid", "partial": "Partial solid (some regions faceted)"}.get(r.get("level"), r.get("level", "built"))
        c = r.get("checks") or {}
        lines = [f"<b>{level}</b>: {c.get('faces', '?')} faces, "
                 f"{'valid' if c.get('valid') else '<b>not valid</b>'}, "
                 f"{'closed' if c.get('closed') and not c.get('free_edges') else '<b>open</b>'}, "
                 f"{c.get('solids', '?')} solid(s), "
                 f"{CROSSING.get(c.get('self_intersection'), 'self-intersection not checked')}"]  # fmt: skip
        if c.get("crossing_regions"):
            pairs = ", ".join(" and ".join(f"R{x}" for x in dict.fromkeys(p)) for p in c["crossing_regions"])
            lines.append(f"<b>faces cut through each other</b>: {pairs}")
        if c.get("pinched_vertices"):
            lines.append(f"<b>separate corners of the solid touch at {c['pinched_vertices']} point(s)</b>")
        dev = r.get("deviation")
        tol = 2.0 * float(r.get("tolerance_mm") or 0.05)  # the target (fit tolerance = half)
        if dev is not None and len(dev):
            d = np.abs(np.asarray(dev, float))
            lines.append(f"deviation from the mesh: max {d.max():.3g} mm, p95 {np.percentile(d, 95):.3g} mm, "
                         f"{100.0 * float(np.mean(d > tol)):.2g} % of vertices above {tol:.3g} mm")  # fmt: skip
        gap = float(r.get("edge_gap_mm") or 0.0)
        if gap > tol:
            lines.append(f"<b>an edge lies {gap:.3g} mm from one of its faces</b> (target {tol:.3g} mm)")
        if r.get("faceted_regions"):
            lines.append(f"faceted regions (no accepted surface): {', '.join(f'R{x}' for x in r['faceted_regions'][:12])}")
        if r.get("demoted_regions"):
            lines.append(f"regions demoted by the builder: {r['demoted_regions']}")
        if r.get("changed_regions"):
            to = [f"R{x['region']} of {' and '.join(f'R{q}' for q in x['now'])}" for x in r["changed_regions"][:12]]
            lines.append(f"regions that became part of another face: {', '.join(to)}")
        lines += blamed
        g1 = [x for x in r.get("curves", ()) if x.get("continuity") == "G1" and x.get("angle_deg") is not None]
        if g1:
            lines.append(f"G1 curves: largest normal angle {max(x['angle_deg'] for x in g1):.3g}°")
        return "<br>".join(lines)

    def _show_mode(self, mode: str) -> None:
        viewer = self.w.viewer
        has_solid = "result" in viewer.loaded()
        viewer.retopo.set_show_regions(mode == "regions" or not has_solid)
        if has_solid:
            viewer.set_visible(["result"], mode in ("solid", "deviation"))
            viewer.set_layer_visible("deviation", mode == "deviation")

    def _export(self) -> None:
        if not (self.built and self.built.get("brep")):
            return
        default = f"{Path(self.mesh).stem}_retopo.step"
        path, _ = QFileDialog.getSaveFileName(self.w, "Export STEP", default, "STEP (*.step *.stp)")
        if path:
            self._run("retopo.export_step", {"brep_file": self.built["brep"], "step_file": path}, START_TIMEOUT_S,
                      "Writing STEP", self._exported)  # fmt: skip

    def _exported(self, path: str) -> None:
        """Say where the file is, and whether it holds the solid that was built."""
        said = json.loads(Path(path).with_suffix(".report.json").read_text(encoding="utf-8"))["roundtrip"]
        same = "read back, it is the same solid" if said["passed"] else \
            f"read back, it is NOT the same solid: {'; '.join(said['reasons'])}"
        self.w.bottom.append_log(f"retopology: exported {path} (its checks beside it, .report.json); {same}")
        if not said["passed"]:
            self.panel.message.setText(f"{Path(path).name}: {same}")

    # -- worker ----------------------------------------------------------------------------------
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
        if self.active:
            self._refresh()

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
        self.w.bottom.append_log(f"retopology: {self._job} failed: {message}")
        if self.active:
            self.panel.message.setText(f"{self._job} failed: {message}")

    def _finished(self) -> None:
        self._timer.stop()
        thread, self.thread = self.thread, None
        if thread is not None:
            thread.deleteLater()
        self._refresh()
        self.w.update_state()


__all__ = ["RetopoPanel", "RetopoSession"]
