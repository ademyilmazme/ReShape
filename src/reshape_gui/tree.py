# ruff: noqa: E501
"""The project tree: Inputs, Mode, Settings and Results (each run with its solid, report and
issues). Node ids are plain strings: ``project``, ``inputs``, ``in:reference``, ``mode``,
``settings``, ``results``, ``run:2``, ``run:2:solid``, ``run:2:report``, ``run:2:issues``,
``face``."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QFrame, QTreeView

from . import icons
from .project import INPUT_KEYS, INPUT_TITLES, MODE_NAMES, Project
from .runs import RUNNING, RunRecord
from .theme import COLORS, TREE_ICON_SIZE, TREE_INDENT, header_font

NODE_ROLE = Qt.ItemDataRole.UserRole + 1


def _run_icon(record: RunRecord) -> str:
    known = {"success", "failed", "cancelled", "inconclusive", "running"}
    status = record.status if record.status in known else "failed"
    return f"t_run_{status}"


class ProjectTree(QTreeView):
    """Selecting a node emits ``nodeSelected(id)``; ``select(id)`` selects one programmatically."""

    nodeSelected = Signal(str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._model = QStandardItemModel(self)
        self._items: dict[str, QStandardItem] = {}
        self._updating = False
        self._current = "project"
        self.setModel(self._model)
        self.setObjectName("projectTree")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setIndentation(TREE_INDENT)
        self.setIconSize(QSize(TREE_ICON_SIZE, TREE_ICON_SIZE))
        self.setAnimated(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.selectionModel().currentChanged.connect(self._on_current)

    # ----- model ------------------------------------------------------------------------------
    def _add(self, parent: QStandardItem, node_id: str, title: str, icon: str, *, tip: str = "",
             bold: bool = False, muted: bool = False) -> QStandardItem:  # fmt: skip
        item = QStandardItem(title)
        item.setEditable(False)
        item.setData(node_id, NODE_ROLE)
        item.setIcon(icons.icon(icon))
        item.setToolTip(tip or title)
        if bold:
            item.setFont(header_font())
        if muted:
            item.setForeground(QBrush(QColor(COLORS.text_muted)))
        parent.appendRow(item)
        self._items[node_id] = item
        return item

    def rebuild(self, project: Project, runs: list[RunRecord], face_title: str = "") -> None:
        """Rebuild from the project and the runs; the selection and the expansion survive."""
        expanded = {k for k, item in self._items.items() if self.isExpanded(item.index())}
        first = not self._items
        self._updating = True
        try:
            self._model.clear()
            self._items.clear()
            root = self._model.invisibleRootItem()
            name = project.path.name if project.path else "Untitled project"
            top = self._add(
                root, "project", name, "t_project", bold=True, tip=str(project.path or name)
            )
            inputs = self._add(top, "inputs", "Inputs", "t_inputs")
            required = set(project.required())
            for key in INPUT_KEYS:
                value = project.input_path(key)
                used = key in required
                text = INPUT_TITLES[key] + (
                    f": {value_name(value)}" if value else (": (not set)" if used else "")
                )
                tip = value or ("required in this mode" if used else "not used in this mode")
                self._add(inputs, f"in:{key}", text, {"reference": "t_cad", "mesh": "t_mesh", "nodal": "t_nodal"}[key],
                          tip=tip, muted=not used or not value)  # fmt: skip
            self._add(top, "mode", MODE_NAMES[project.mode], "t_mode")
            self._add(top, "settings", f"Settings ({project.tier})", "t_settings")
            results = self._add(top, "results", "Results", "t_results")
            for record in runs:
                run = self._add(
                    results, f"run:{record.index}", record.title, _run_icon(record), bold=True
                )
                if record.status == RUNNING:
                    continue
                if record.step is not None:
                    self._add(run, f"run:{record.index}:solid", "Result solid", "t_solid")
                if record.report_md is not None or record.report_json is not None:
                    self._add(run, f"run:{record.index}:report", "Report", "t_report")
                n = len(record.issues)
                self._add(
                    run, f"run:{record.index}:issues", f"Issues ({n})", "t_issue", muted=n == 0
                )
            if face_title:
                self._add(top, "face", face_title, "t_face")
            for node_id, item in self._items.items():
                if (
                    first
                    or node_id in expanded
                    or node_id in ("project", "inputs", "results")
                    or node_id.startswith("run:")
                    and node_id.count(":") == 1
                ):  # noqa: E501
                    self.setExpanded(item.index(), True)
            keep = self._current if self._current in self._items else "project"
            self._current = keep
            self.setCurrentIndex(self._items[keep].index())
        finally:
            self._updating = False

    def _on_current(self, current: Any, _previous: Any) -> None:
        if self._updating or not current.isValid():
            return
        node = current.data(NODE_ROLE)
        if node:
            self._current = node
            self.nodeSelected.emit(node)

    def select(self, node_id: str) -> None:
        """Select a node (emits ``nodeSelected``)."""
        item = self._items.get(node_id)
        if item is not None:
            self.setCurrentIndex(item.index())

    @property
    def current_id(self) -> str:
        return self._current

    def node_ids(self) -> list[str]:
        return list(self._items)

    def titles(self) -> dict[str, str]:
        return {k: v.text() for k, v in self._items.items()}


def value_name(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]
