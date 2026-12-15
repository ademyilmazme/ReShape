"""3D view of the reference and the result, with a placeholder when OpenGL is unavailable."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.STEPControl import STEPControl_Reader
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

_COLOURS = {"reference": (0.55, 0.60, 0.70), "result": (0.85, 0.45, 0.20)}


def read_step(path: str | os.PathLike[str]) -> Any:
    """Read a STEP file into a ``TopoDS_Shape``; raises ``ValueError`` if it cannot be read."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"cannot read STEP file {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"no shape in STEP file {path}")
    return shape


def viewer_available() -> bool:
    """False where an OpenGL window cannot be created (offscreen, minimal, or forced off)."""
    if os.environ.get("RESHAPE_GUI_NO_VIEWER"):
        return False
    return os.environ.get("QT_QPA_PLATFORM", "").lower() not in ("offscreen", "minimal")


class ViewerPanel(QWidget):
    """Viewer with per-shape visibility toggles and fit-all.

    Shapes are read from STEP on ``show_step`` and kept; if the OCC viewer is not available a
    placeholder label is shown and the toggles only track state.
    """

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._shapes: dict[str, Any] = {}
        self._ais: dict[str, Any] = {}
        self._canvas: Any = None
        self._ready = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._canvas = self._make_canvas()
        if self._canvas is None:
            self.placeholder = QLabel("3D viewer unavailable (no OpenGL context)")
            self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.placeholder.setMinimumHeight(200)
            layout.addWidget(self.placeholder, 1)
        else:
            self.placeholder = None
            layout.addWidget(self._canvas, 1)
        bar = QHBoxLayout()
        self.toggles: dict[str, QCheckBox] = {}
        for key in ("reference", "result"):
            box = QCheckBox(key.capitalize())
            box.setChecked(True)
            box.setEnabled(False)
            box.toggled.connect(lambda on, k=key: self.set_visible(k, on))
            self.toggles[key] = box
            bar.addWidget(box)
        self.fit_button = QPushButton("Fit all")
        self.fit_button.clicked.connect(self.fit_all)
        bar.addStretch(1)
        bar.addWidget(self.fit_button)
        layout.addLayout(bar)

    @property
    def has_viewer(self) -> bool:
        return self._canvas is not None

    def _make_canvas(self) -> Any:
        if not viewer_available():
            return None
        try:
            from OCC.Display import backend

            backend.load_backend("pyside6")
            from OCC.Display.qtDisplay import qtViewer3d

            return qtViewer3d(self)
        except Exception:  # noqa: BLE001 - any failure means: no viewer, window still works
            return None

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        if self._canvas is not None and not self._ready:
            try:
                self._canvas.InitDriver()
                self._canvas.display.set_bg_gradient_color([30, 34, 44], [90, 100, 120])
                self._ready = True
                for key in self._shapes:
                    self._display(key)
            except Exception:  # noqa: BLE001
                self._swap_for_placeholder()

    def _swap_for_placeholder(self) -> None:
        canvas, self._canvas, self._ready = self._canvas, None, False
        self._ais.clear()
        if canvas is not None:
            canvas.setParent(None)
            canvas.deleteLater()
        self.placeholder = QLabel("3D viewer unavailable (OpenGL initialisation failed)")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout().insertWidget(0, self.placeholder, 1)

    def _display(self, key: str) -> None:
        if not self._ready:
            return
        r, g, b = _COLOURS[key]
        ais = self._canvas.display.DisplayShape(
            self._shapes[key], color=Quantity_Color(r, g, b, Quantity_TOC_RGB), update=False
        )
        ais = ais[0] if isinstance(ais, list | tuple) else ais
        self._ais[key] = ais
        if not self.toggles[key].isChecked():
            self._canvas.display.Context.Erase(ais, False)
        self._canvas.display.Repaint()

    def show_step(self, key: str, path: str | os.PathLike[str]) -> None:
        """Load ``path`` as the ``key`` ("reference" or "result") shape. Raises ``ValueError``."""
        shape = read_step(Path(path))
        self.clear(key)
        self._shapes[key] = shape
        self.toggles[key].setEnabled(True)
        self._display(key)
        self.fit_all()

    def clear(self, key: str) -> None:
        self._shapes.pop(key, None)
        ais = self._ais.pop(key, None)
        if ais is not None and self._ready:
            self._canvas.display.Context.Remove(ais, True)
        self.toggles[key].setEnabled(key in self._shapes)

    def loaded(self) -> list[str]:
        return sorted(self._shapes)

    def set_visible(self, key: str, on: bool) -> None:
        ais = self._ais.get(key)
        if ais is None or not self._ready:
            return
        ctx = self._canvas.display.Context
        if on:
            ctx.Display(ais, False)
        else:
            ctx.Erase(ais, False)
        self._canvas.display.Repaint()

    def fit_all(self) -> None:
        if self._ready:
            self._canvas.display.FitAll()
