# ruff: noqa: E501
"""The feature history of the original NX part, edited to the shape of a Mode 3 result (report 45):
what the user is asked, the adapter's command line, and what came of it in words.

The original hot part is only read. The edited part is another file, and there is one only when a
fresh NX session found every feature to be the same object, no fault, and both ways no distance
above the limit. Otherwise the Mode 3 result stays what it was, and the report says why."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .exports import NxOutcome, NxThread, payload
from .workers import adapter_command

HISTORY_TIMEOUT_S = 9000.0  # the adapter ends its search by itself after an hour, then come checks
LEVELS = {  # what may be edited, and more about it
    1: ("Numbers: the values of free expressions", "Formulas stay formulas; what they give follows."),
    2: ("Definitions: curves, planes, directions and axes, in place",
        "Used where the numbers are not enough. The features stay the same objects, with their constraints."),
    3: ("Single faces: a face takes its cold surface where nothing else comes near enough",
        "The numbers that drove such a face lose their effect on it; the report says which ones. At most half of the "
        "surface is replaced, otherwise there is no part."),
}  # fmt: skip
LEVEL_WORDS = {0: "nothing to change", 1: "numbers", 2: "numbers and definitions", 3: "with single faces replaced"}
KINDS = {"feature": "features", "dependency": "dependencies", "selection rule": "selection rules",
         "number": "numbers", "formula": "formulas", "sketch relation": "sketch relations",
         "sketch dimension": "sketch dimensions"}  # fmt: skip
SHOWN = 25  # changed numbers that are listed


@dataclass(frozen=True, slots=True)
class HistoryRequest:
    """``part``: the original hot part; ``out``: the edited one; ``protected``: names of numbers and
    features that must stay as they are and do what they did."""

    part: str
    out: str
    levels: tuple[int, ...] = (1, 2, 3)
    protected: tuple[str, ...] = ()

    def problem(self) -> str:
        """Why this cannot be started; empty: it can."""
        if not self.part or not Path(self.part).is_file():
            return "Choose the original NX part of the hot shape."
        if not self.out:
            return "Choose a file for the edited part."
        if Path(self.out).exists() and os.path.samefile(self.part, self.out):
            return "Choose another file for the edited part: the original is never overwritten."
        if not self.levels:
            return "Choose at least one kind of editing."
        return ""


def history_command(request: HistoryRequest, result: str, reference: str, nodes: str) -> list[str]:
    """The adapter command line. ``result``: the folder of the Mode 3 job."""
    cmd = [*adapter_command(), "nx-history", "--part", request.part, "--result", str(result),
           "--reference", str(reference), "--nodes", str(nodes), "--out", request.out,
           "--levels", "".join(map(str, sorted(request.levels)))]  # fmt: skip
    for name in request.protected:
        cmd += ["--protect", name]
    return cmd


def _numbers(rows: list[dict[str, Any]]) -> list[str]:
    said = [f"  {r['name']}: {r['before']:.6g} -> {r['after']:.6g}" + (f" (by its formula {r['formula']})" if r.get("formula") else "")
            for r in rows[:SHOWN]]  # fmt: skip
    return said + [f"  and {len(rows) - SHOWN} more (see the report)"] * (len(rows) > SHOWN)


def _lost(drivers: dict[str, Any]) -> list[str]:
    words = {"masked": "has no effect any more", "partly masked": "has a smaller effect", "changed": "does something else",
             "refused": "cannot be changed any more"}  # fmt: skip
    return [f"  {d['name']} {words[d['result']]}" for d in drivers.get("drivers", ()) if d["result"] in words]


def _made(data: dict[str, Any]) -> NxOutcome:
    found, place = data.get("summary") or {}, Path(data["prt"])
    kept = {k["kind"]: k for k in found.get("kept", ())}
    counts = [f"{words} {kept[k]['kept']}/{kept[k]['of']}" for k, words in KINDS.items() if kept.get(k, {}).get("of")]
    lines = [f"NX part {place}: the original's own feature history, edited to the cold shape. The original file was not changed.",
             f"Verified: {data.get('message')}", f"The same as in the original: {', '.join(counts)}."]  # fmt: skip
    if rows := found.get("numbers"):
        lines += ["Numbers:", *_numbers(rows)]
    if patches := found.get("replaced_faces"):
        lines += ["Faces that took the cold surface (fixed in space):",
                  *(f"  {p['feature']}: a face of {p['made_by']}, {p['share_of_surface']:.1%} of the surface" for p in patches)]  # fmt: skip
    if lost := _lost(found.get("drivers") or {}):
        lines += ["Numbers that do not do what they did:", *lost]
    lines += [f"Note: {r}" for r in found.get("remarks", ())]
    lines.append(f"Report: {data.get('report')}")
    head = f"NX history edited ({LEVEL_WORDS.get(data.get('level'), '')}), verified, largest distance {found.get('largest_mm', 0.0):.3f} mm"
    state = "success"
    if data.get("code"):  # it is there, but not where it was to be
        head += f", saved as {place.name}: {Path(data['earlier_part']).name} is in use"
        lines.append(data.get("hint") or "")
        state = "inconclusive"
    return NxOutcome(True, "edited feature history", head, "\n".join(lines), str(place), state)


def _none(data: dict[str, Any]) -> NxOutcome:
    message = data.get("message") or "no reason was given"
    if data.get("code") == "cancelled":
        return NxOutcome(False, "", "NX history editing cancelled", "Nothing was written.", state="cancelled")
    lines = [message]
    if label := data.get("label"):
        lines.append(f"What is known: {label}.")
    for face in (data.get("summary") or {}).get("open_faces") or ():
        why = f": {w['said']}" if (w := face.get("witness")) and face["verdict"] == "excluded in domain" else ""
        lines.append(f"  face {face['face']} ({face['kind']}) stays {face['miss_mm']:.3f} mm off, {face['verdict']}{why}")
    lines += [data.get("hint") or "", "The Mode 3 result is unchanged."]
    if data.get("report"):
        lines.append(f"Report: {data['report']}")
    if data.get("log_folder"):
        lines.append(f"Records of NX: {data['log_folder']}")
    return NxOutcome(False, "", f"NX history not edited: {message}", "\n".join(s for s in lines if s))


def history_outcome(code: int | None, text: str) -> NxOutcome:
    """Read the adapter's exit code and JSON record."""
    if code is None:
        reason = text.split(":", 1)[0] if text else "stopped"
        state = "cancelled" if reason == "cancelled" else "failed"
        return NxOutcome(False, "", f"NX history editing {reason}", text[-2000:], state=state)
    data = payload(text)
    if data is None:
        return NxOutcome(False, "", "NX history not edited: the adapter wrote no result", text[-2000:])
    return _made(data) if data.get("prt") else _none(data)


def report_of(text: str) -> str:
    """The folder of the report that an outcome names, if any."""
    found = [line[len("Report: ") :] for line in text.splitlines() if line.startswith("Report: ")]
    return found[-1] if found else ""


class NxHistoryThread(NxThread):
    """Runs the adapter's ``nx-history``; like an export otherwise."""

    def __init__(self, request: HistoryRequest, result: str, reference: str, nodes: str,
                 parent: Any = None) -> None:  # fmt: skip
        command = history_command(request, result, reference, nodes)
        super().__init__(command, history_outcome, HISTORY_TIMEOUT_S, parent)


class HistoryDialog(QDialog):
    """Asks for the original part, the file for the edited one, what may be edited and what must
    stay. ``pick``: opens the file dialogs (exchanged in tests)."""

    def __init__(self, default_out: str, parent: QWidget | None = None, *, part: str = "",
                 pick: Callable[..., str] | None = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.setWindowTitle("Edit the NX feature history to this shape")
        self.setMinimumWidth(620)
        self._pick = pick or self._ask_file
        about = QLabel("ReShape changes the features of the <b>original hot NX part</b> until the part is the cold "
                       "shape of this Mode 3 result (within 0.10 mm both ways). The original is only read; the edited "
                       "part is a new file, written only when a fresh NX session has verified it.")  # fmt: skip
        about.setWordWrap(True)
        self.part, self.out, self.protected = QLineEdit(part), QLineEdit(default_out), QLineEdit()
        self.part.setPlaceholderText("the NX part that the hot STEP file was exported from")
        self.protected.setPlaceholderText("names of numbers or features, separated by commas")
        self.protected.setToolTip("They are not edited, and the part is refused if one of these numbers loses its effect.")
        self.levels = {k: QCheckBox(what) for k, (what, _) in LEVELS.items()}
        form = QFormLayout()
        form.addRow("Original NX part:", self._row(self.part, "part"))
        form.addRow("Edited part:", self._row(self.out, "out"))
        for k, box in self.levels.items():
            box.setChecked(True)
            box.setToolTip(LEVELS[k][1])
            form.addRow("May be edited:" if k == 1 else "", box)
        form.addRow("Must stay as it is:", self.protected)
        self.trouble = QLabel("")
        self.trouble.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Edit history")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        for item in (about, self.trouble, self.buttons):
            if item is self.trouble:
                box.addLayout(form)
            box.addWidget(item)
        for edit in (self.part, self.out):
            edit.textChanged.connect(self._look)
        for check in self.levels.values():
            check.toggled.connect(self._look)
        self._look()

    def _row(self, edit: QLineEdit, what: str) -> QWidget:
        button = QPushButton("Browse...")
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda: self.browse(what))
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(edit)
        line.addWidget(button)
        return row

    def _ask_file(self, what: str, start: str) -> str:
        if what == "part":
            return QFileDialog.getOpenFileName(self, "The original NX part of the hot shape", start, "NX part (*.prt)")[0]
        return QFileDialog.getSaveFileName(self, "Save the edited NX part", start, "NX part (*.prt)")[0]

    def browse(self, what: str) -> None:
        edit = self.part if what == "part" else self.out
        if chosen := self._pick(what, edit.text() or self.part.text()):
            edit.setText(chosen)

    def request(self) -> HistoryRequest:
        names = tuple(s.strip() for s in self.protected.text().split(",") if s.strip())
        return HistoryRequest(self.part.text().strip(), self.out.text().strip(),
                              tuple(k for k, box in self.levels.items() if box.isChecked()), names)  # fmt: skip

    def _look(self) -> None:
        problem = self.request().problem()
        self.trouble.setText(problem)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not problem)


__all__ = ["HISTORY_TIMEOUT_S", "HistoryDialog", "HistoryRequest", "NxHistoryThread", "history_command",
           "history_outcome", "report_of"]  # fmt: skip
