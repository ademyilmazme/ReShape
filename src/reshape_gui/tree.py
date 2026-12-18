# ruff: noqa: E501
"""The project tree: Inputs, Mode, Settings and Results (each run with its solid, report and
issues). Node ids are plain strings: ``project``, ``inputs``, ``in:reference``, ``mode``,
``settings``, ``results``, ``run:2``, ``run:2:solid``, ``run:2:report``, ``run:2:issues``; a body of
a geometry node with more than one body is ``<node>#<k>`` (``in:reference#2``).

Geometry nodes (the inputs shown in the viewer and the result solids) can be hidden and shown from
their context menu (Hide, Show, Show Only, Show All, Hide All), also for several selected nodes at
once. A hidden object keeps its node, drawn with a faded icon and in italics. Inputs the current
mode does not use are greyed; they stay selectable (their file is kept)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QFrame, QMenu, QTreeView

from . import icons
from .project import INPUT_KEYS, INPUT_TITLES, MODE_NAMES, Project
from .runs import RUNNING, RunRecord
from .theme import TREE_ICON_SIZE, TREE_INDENT, header_font

NODE_ROLE = Qt.ItemDataRole.UserRole + 1
ICON_ROLE = Qt.ItemDataRole.UserRole + 2
INPUT_ICONS = {"reference": "t_cad", "mesh": "t_mesh", "nodal": "t_nodal"}
DISABLED_COLOUR = "#A7B0BA"
EXPORT_ACTIONS = (
    ("export_step", "Export STEP...", "export_step", "write the selected result bodies to a STEP file"),
    ("export_brep", "Export BREP...", "export_brep", "write the selected result bodies to a BREP file"),
    ("export_nx", "Export to NX (imported solid)...", "export_nx",
     "a Siemens NX part with the selected bodies imported as a solid (not parametric)"),
    ("export_nx_features", "Export to NX (feature tree)...", "export_nx",
     "the feature history as native NX features, verified"),
)  # fmt: skip
REPAIR_ACTION = ("repair", "Repair && Edit CAD...", "repair",
                 "edit the result in the repair workspace: merge faces, remove extra edges and small "
                 "faces, delete, stitch, split, check")  # fmt: skip
VISIBILITY_ACTIONS = (
    ("hide", "Hide", "hide", "hide the selected objects in the 3D view"),
    ("show", "Show", "show", "show the selected objects in the 3D view"),
    ("show_only", "Show only", "show_only", "show the selected objects and hide all others"),
    ("show_all", "Show all", None, "show every object"),
    ("hide_all", "Hide all", None, "hide every object"),
)


def _run_icon(record: RunRecord) -> str:
    known = {"success", "failed", "cancelled", "inconclusive", "running"}
    status = record.status if record.status in known else "failed"
    return f"t_run_{status}"


class ProjectTree(QTreeView):
    """Selecting a node emits ``nodeSelected(id)`` (the current node, for the property panel) and
    ``selectionChanged(ids)`` (all selected nodes, for the viewer); ``select(id)`` selects one
    programmatically. A context-menu command emits ``contextAction(name, ids)``."""

    nodeSelected = Signal(str)
    selectionChanged = Signal(list)
    contextAction = Signal(str, list)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._model = QStandardItemModel(self)
        self._items: dict[str, QStandardItem] = {}
        self._geometry: dict[str, bool] = {}  # geometry node -> hidden
        self._updating = False
        self._current = "project"
        self.nx_available = False  # set by the main window: enables the NX export entries
        self.setModel(self._model)
        self.setObjectName("projectTree")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setIndentation(TREE_INDENT)
        self.setIconSize(QSize(TREE_ICON_SIZE, TREE_ICON_SIZE))
        self.setAnimated(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.selectionModel().currentChanged.connect(self._on_current)
        self.selectionModel().selectionChanged.connect(self._on_selection)

    # ----- model ------------------------------------------------------------------------------
    def _add(self, parent: QStandardItem, node_id: str, title: str, icon: str, *, tip: str = "",
             bold: bool = False, disabled: bool = False) -> QStandardItem:  # fmt: skip
        item = QStandardItem(title)
        item.setEditable(False)
        item.setData(node_id, NODE_ROLE)
        item.setData(icon, ICON_ROLE)
        item.setIcon(icons.icon(icon))
        item.setToolTip(tip or title)
        if bold:
            item.setFont(header_font())
        if disabled:
            item.setForeground(QBrush(QColor(DISABLED_COLOUR)))
        parent.appendRow(item)
        self._items[node_id] = item
        return item

    def rebuild(self, project: Project, runs: list[RunRecord], geometry: dict[str, bool] | None = None,
                bodies: dict[str, list[tuple[str, str]]] | None = None) -> None:  # fmt: skip
        """Rebuild from the project and the runs; the selection and the expansion survive.

        ``geometry``: the nodes that can be hidden and shown, with their hidden state;
        ``bodies``: per geometry node with several bodies, its ``(node id, title)`` children."""
        expanded = {k for k, item in self._items.items() if self.isExpanded(item.index())}
        selected = self.selected_ids()
        first = not self._items
        self._geometry = dict(geometry or {})
        bodies = bodies or {}
        self._updating = True
        try:
            self._model.clear()
            self._items.clear()
            root = self._model.invisibleRootItem()
            name = project.path.name if project.path else "Untitled project"
            top = self._add(
                root, "project", name, "t_project", bold=True, tip=str(project.path or name)
            )
            inputs = self._add(
                top, "inputs", "Inputs", "t_inputs", tip="the input files of the project"
            )
            required = set(project.required())
            for key in INPUT_KEYS:
                value = project.input_path(key)
                used = key in required
                text = INPUT_TITLES[key] + (
                    f": {value_name(value)}" if value else (": (not set)" if used else "")
                )
                tip = (value or "not set") + (
                    ""
                    if used
                    else f"\nNot used by {MODE_NAMES[project.mode]}: kept, used again in a mode that needs it"
                )
                node = self._add(
                    inputs, f"in:{key}", text, INPUT_ICONS[key], tip=tip, disabled=not used
                )
                self._add_bodies(node, f"in:{key}", bodies, INPUT_ICONS[key])
                seg_id = f"in:{key}:seg"
                if seg_id in self._geometry:
                    n = len(bodies.get(seg_id, [])) or 1
                    seg = self._add(node, seg_id, f"Segmentation ({n} region{'s' * (n != 1)})",
                                    "segmentation", tip="the regions Mode 1 builds faces from, "
                                    "in colours (right-click: show, hide)")  # fmt: skip
                    self._add_bodies(seg, seg_id, bodies, "segmentation")
            self._add(
                top,
                "mode",
                MODE_NAMES[project.mode],
                "t_mode",
                tip="the reconstruction mode and the inputs it needs",
            )
            self._add(
                top,
                "settings",
                f"Settings ({project.tier})",
                "t_settings",
                tip="accuracy tier and mode options",
            )
            results = self._add(
                top, "results", "Results", "t_results", tip="the runs of this session"
            )
            for record in runs:
                run = self._add(results, f"run:{record.index}", record.title, _run_icon(record), bold=True,
                                tip=f"{record.title}: select to show its result")  # fmt: skip
                if record.status == RUNNING:
                    continue
                if record.step is not None:
                    title = (f"Result solid (edited, version {record.edit_pos})"
                             if getattr(record, "edited", False) else "Result solid")  # fmt: skip
                    node = self._add(run, f"run:{record.index}:solid", title, "t_solid",
                                     tip="the reconstructed solid (right-click: show, hide, export, "
                                         "repair)")  # fmt: skip
                    self._add_bodies(node, f"run:{record.index}:solid", bodies, "t_solid")
                if record.report_md is not None or record.report_json is not None:
                    self._add(
                        run,
                        f"run:{record.index}:report",
                        "Report",
                        "t_report",
                        tip="report.md and report.json",
                    )
                n = len(record.issues)
                self._add(run, f"run:{record.index}:issues", f"Issues ({n})", "t_issue", disabled=n == 0,
                          tip="codes, messages and suggested actions in the Diagnostics panel")  # fmt: skip
            for node_id, item in self._items.items():
                if (first or node_id in expanded or node_id in ("project", "inputs", "results")
                        or (node_id.startswith("run:") and node_id.count(":") == 1)):  # fmt: skip
                    self.setExpanded(item.index(), True)
            self._restyle()
            keep = self._current if self._current in self._items else "project"
            self._current = keep
            self.setCurrentIndex(self._items[keep].index())
            for node_id in selected:
                if node_id in self._items and node_id != keep:
                    self.selectionModel().select(self._items[node_id].index(),
                                                 self.selectionModel().SelectionFlag.Select)  # fmt: skip
        finally:
            self._updating = False

    def _add_bodies(
        self,
        parent: QStandardItem,
        node_id: str,
        bodies: dict[str, list[tuple[str, str]]],
        icon: str,
    ) -> None:
        for child, title in bodies.get(node_id, []):
            self._add(parent, child, title, icon, tip=f"{title} (right-click: show, hide, export)")

    def set_geometry(self, geometry: dict[str, bool]) -> None:
        """New hidden states of the geometry nodes (no rebuild: selection and scroll stay)."""
        self._geometry = dict(geometry)
        self._restyle()

    def _restyle(self) -> None:
        for node_id, item in self._items.items():
            hidden = self._geometry.get(node_id, False)
            name = item.data(ICON_ROLE)
            item.setIcon(icons.hidden(name) if hidden else icons.icon(name))
            font = QFont(header_font() if item.font().bold() else item.font())
            font.setItalic(hidden)
            item.setFont(font)
            if node_id in self._geometry:
                state = "hidden in the 3D view" if hidden else "shown in the 3D view"
                tip = item.toolTip().split("\n[")[0]
                item.setToolTip(f"{tip}\n[{state}]")

    def is_hidden(self, node_id: str) -> bool:
        return self._geometry.get(node_id, False)

    # ----- selection ----------------------------------------------------------------------------
    def _on_current(self, current: Any, _previous: Any) -> None:
        if self._updating or not current.isValid():
            return
        node = current.data(NODE_ROLE)
        if node:
            self._current = node
            self.nodeSelected.emit(node)

    def _on_selection(self, *_args: Any) -> None:
        if not self._updating:
            self.selectionChanged.emit(self.selected_ids())

    def selected_ids(self) -> list[str]:
        if not self._items:
            return []
        out = [i.data(NODE_ROLE) for i in self.selectionModel().selectedIndexes()]
        return [n for n in out if n]

    def select(self, node_id: str) -> None:
        """Select one node (emits ``nodeSelected`` and ``selectionChanged``)."""
        item = self._items.get(node_id)
        if item is not None:
            index = item.index()
            parent = index.parent()
            while parent.isValid():
                self.setExpanded(parent, True)
                parent = parent.parent()
            self.selectionModel().setCurrentIndex(
                index, self.selectionModel().SelectionFlag.ClearAndSelect
            )
            self.scrollTo(index)

    @property
    def current_id(self) -> str:
        return self._current

    def node_ids(self) -> list[str]:
        return list(self._items)

    def titles(self) -> dict[str, str]:
        return {k: v.text() for k, v in self._items.items()}

    # ----- context menu -------------------------------------------------------------------------
    def menu_actions(self, nodes: Iterable[str]) -> list[tuple[str, str, bool]]:
        """``(name, text, enabled)`` of the context menu for these nodes."""
        geo = [n for n in nodes if n in self._geometry]
        any_hidden = any(self._geometry[n] for n in geo)
        any_shown = any(not self._geometry[n] for n in geo)
        enabled = {"hide": any_shown, "show": any_hidden, "show_only": bool(geo),
                   "show_all": bool(self._geometry), "hide_all": bool(self._geometry)}  # fmt: skip
        out = [(name, text, enabled[name]) for name, text, _icon, _tip in VISIBILITY_ACTIONS]
        if any(n.startswith("run:") and n.split("#")[0].endswith(":solid") for n in geo):
            out += [(name, text, self.nx_available or not name.startswith("export_nx"))
                    for name, text, _icon, _tip in EXPORT_ACTIONS]  # fmt: skip
            out.append((REPAIR_ACTION[0], REPAIR_ACTION[1], True))
        return out

    def _context_menu(self, position: QPoint) -> None:
        index = self.indexAt(position)
        node = index.data(NODE_ROLE) if index.isValid() else None
        if node is None:
            return
        nodes = self.selected_ids()
        if node not in nodes:
            self.select(node)
            nodes = [node]
        menu = QMenu(self)
        tips = {name: (icon, tip) for name, _t, icon, tip in (*VISIBILITY_ACTIONS, *EXPORT_ACTIONS,
                                                                REPAIR_ACTION)}  # fmt: skip
        for k, (name, text, enabled) in enumerate(self.menu_actions(nodes)):
            if k == 3 or name in ("export_step", "repair"):
                menu.addSeparator()
            icon, tip = tips[name]
            if name.startswith("export_nx") and not enabled:
                tip += " (disabled: Siemens NX was not found)"
            action = QAction(text, menu)
            if icon:
                action.setIcon(icons.icon(icon))
            action.setToolTip(tip)
            action.setStatusTip(tip)
            action.setEnabled(enabled)
            action.triggered.connect(
                lambda _c=False, n=name, ids=list(nodes): self.contextAction.emit(n, ids)
            )
            menu.addAction(action)
        menu.exec(self.viewport().mapToGlobal(position))


def value_name(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]
