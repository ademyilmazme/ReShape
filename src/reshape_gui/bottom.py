# ruff: noqa: E501
"""The bottom panel: a thin strip with the stage and the progress bar that expands to the message
log and the diagnostics (issues with codes and suggested actions). One panel, two views chosen
with a segmented switch; not tabs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QStackedWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import icons
from .theme import COLORS, HEADER_HEIGHT, STATUS_COLOURS

STRIP_HEIGHT = 26
SEVERITY_COLOURS = {
    "info": COLORS.text_muted,
    "warning": COLORS.warning_text,
    "error": COLORS.error_text,
    "fatal": COLORS.error_text,
}


SEVERITY_ICONS = {"info": "t_info", "warning": "t_issue", "error": "t_error", "fatal": "t_error"}


class BottomPanel(QFrame):
    """``toggled(collapsed)`` fires when the user (or code) collapses or expands the panel."""

    toggled = Signal(bool)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("bottomPanel")
        self._collapsed = False
        self.strip = QWidget()
        self.strip.setFixedHeight(STRIP_HEIGHT)
        self.disclosure = QToolButton()
        self.disclosure.setAutoRaise(True)
        self.disclosure.setArrowType(Qt.ArrowType.DownArrow)
        self.disclosure.setToolTip("Collapse or expand the messages and diagnostics")
        self.disclosure.clicked.connect(lambda: self.set_collapsed(not self._collapsed))
        self.stage = QLabel("Idle")
        self.stage.setMinimumWidth(160)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedSize(240, 10)
        self.bar.setStyleSheet(
            f"QProgressBar {{ border: 1px solid {COLORS.border}; border-radius: 2px; background: {COLORS.control}; }}"
            f"QProgressBar::chunk {{ background: {COLORS.focus_soft}; }}"
        )
        self.messages_button = self._switch("Messages", 0)
        self.issues_button = self._switch("Diagnostics", 1)
        self.messages_button.setChecked(True)
        group = QButtonGroup(self)
        group.setExclusive(True)
        group.addButton(self.messages_button, 0)
        group.addButton(self.issues_button, 1)
        group.idClicked.connect(self._switch_view)
        row = QHBoxLayout(self.strip)
        row.setContentsMargins(4, 0, 8, 0)
        row.setSpacing(8)
        row.addWidget(self.disclosure)
        row.addWidget(self.bar)
        row.addWidget(self.stage, 1)
        row.addWidget(self.messages_button)
        row.addWidget(self.issues_button)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFrameShape(QFrame.Shape.NoFrame)
        self.issues = QTreeWidget()
        self.issues.setColumnCount(4)
        self.issues.setHeaderLabels(["Severity", "Code", "Message", "Suggested action"])
        self.issues.setRootIsDecorated(False)
        self.issues.setUniformRowHeights(True)
        self.issues.setFrameShape(QFrame.Shape.NoFrame)
        self.issues.setAlternatingRowColors(True)
        self.issues.setIconSize(QSize(16, 16))
        self.issues.header().setStretchLastSection(True)
        self.issues.setColumnWidth(0, 80)
        self.issues.setColumnWidth(1, 190)
        self.issues.setColumnWidth(2, 380)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.log)
        self.stack.addWidget(self.issues)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.strip)
        layout.addWidget(self.stack, 1)
        self.update_counts()

    @staticmethod
    def _switch(text: str, _index: int) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setCheckable(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        button.setMinimumHeight(HEADER_HEIGHT - 2)
        return button

    # ----- state --------------------------------------------------------------------------------
    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        if collapsed == self._collapsed:
            return
        self._collapsed = collapsed
        self.stack.setVisible(not collapsed)
        self.disclosure.setArrowType(
            Qt.ArrowType.RightArrow if collapsed else Qt.ArrowType.DownArrow
        )
        self.setMaximumHeight(STRIP_HEIGHT + 2 if collapsed else 16777215)
        self.toggled.emit(collapsed)

    def _switch_view(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if self._collapsed:
            self.set_collapsed(False)

    def show_view(self, name: str) -> None:
        """Show ``messages`` or ``issues`` and expand the panel."""
        button = self.issues_button if name == "issues" else self.messages_button
        button.setChecked(True)
        self._switch_view(1 if name == "issues" else 0)

    # ----- content ------------------------------------------------------------------------------
    def set_progress(self, stage: str, fraction: float, message: str = "") -> None:
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        self.stage.setText(f"{stage}: {message}" if message else stage)

    def set_busy(self, text: str) -> None:
        """Work without a known fraction (an external program): a moving bar and the text."""
        self.bar.setRange(0, 0)
        self.stage.setText(text)

    def set_idle(self, text: str = "Idle", fraction: float = 0.0) -> None:
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(fraction * 1000))
        self.stage.setText(text)

    def append_log(self, text: str) -> None:
        self.log.appendPlainText(text)
        self.update_counts()

    def clear_log(self) -> None:
        self.log.clear()
        self.update_counts()

    def set_issues(self, issues: Sequence[Any]) -> None:
        self.issues.clear()
        for issue in issues:
            sev = str(getattr(issue.severity, "value", issue.severity))
            item = QTreeWidgetItem(
                [sev, issue.code, issue.message, getattr(issue, "hint", "") or ""]
            )
            colour = QBrush(QColor(SEVERITY_COLOURS.get(sev, COLORS.text)))
            item.setForeground(0, colour)
            item.setIcon(0, icons.icon(SEVERITY_ICONS.get(sev, "t_issue")))
            item.setToolTip(2, issue.message)
            item.setToolTip(3, getattr(issue, "hint", "") or "")
            self.issues.addTopLevelItem(item)
        self.update_counts()

    def issue_codes(self) -> list[str]:
        return [self.issues.topLevelItem(i).text(1) for i in range(self.issues.topLevelItemCount())]

    def update_counts(self) -> None:
        self.messages_button.setText(
            f"Messages ({self.log.blockCount() - 1 if self.log.toPlainText() else 0})"
        )
        n = self.issues.topLevelItemCount()
        self.issues_button.setText(f"Diagnostics ({n})")
        colour = COLORS.error_text if n else COLORS.text
        self.issues_button.setStyleSheet(f"QToolButton {{ color: {colour}; }}")

    def set_stage_colour(self, key: str) -> None:
        self.stage.setStyleSheet(f"color: {STATUS_COLOURS.get(key, COLORS.text)};")
