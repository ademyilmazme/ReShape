# ruff: noqa: E501
"""The 3D viewport: an OCC V3d/AIS view with its own compact icon toolbar.

Layers (each can be shown or hidden): ``reference`` (the input CAD), ``deformed`` (the target STL
mesh, or the nodal points of Mode 3 coloured by displacement magnitude), ``result`` (the
reconstructed solid) and ``deviation`` (the result's surface in contour bands with a colour
legend). The scene state lives in plain Python (so it works, and is testable, where no OpenGL
context exists); the OCC objects are created when the canvas is ready.

Mouse: left drag rotates, middle drag pans, right drag and the wheel zoom, a click selects a
face of the reference or the result.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from . import icons, scene
from .theme import COLORS, TOOLBAR_ICON_SIZE, VIEWPORT

ROLES = ("reference", "deformed", "result", "deviation")
ROLE_TITLES = {
    "reference": "Reference (original CAD)",
    "deformed": "Deformed (target mesh / nodal field)",
    "result": "Reconstructed result",
    "deviation": "Deviation contour",
}
ROLE_COLOURS = {
    "reference": VIEWPORT.reference,
    "deformed": VIEWPORT.deformed,
    "result": VIEWPORT.result,
}
GHOST_TRANSPARENCY = 0.72
GLASS_TRANSPARENCY = 0.5
RESULT_IN_OVERLAY = 0.3
FIT_MARGIN = 0.12
MIN_RANGE_MM = 1e-4  # a legend narrower than 0.1 micrometre means nothing
DEVIATION_COEFFICIENT = 0.0002  # display tessellation: finer than the AIS default (0.001)
DEVIATION_ANGLE = 0.2


def viewer_available() -> bool:
    """False where an OpenGL window cannot be created (offscreen, minimal, or forced off)."""
    if os.environ.get("RESHAPE_GUI_NO_VIEWER"):
        return False
    return os.environ.get("QT_QPA_PLATFORM", "").lower() not in ("offscreen", "minimal")


@dataclass(slots=True)
class Layer:
    """One displayed item: its data, its OCC objects (once drawn) and its face map (CAD only)."""

    kind: str  # "shape" | "mesh" | "points" | "bands"
    shape: Any = None
    data: Any = None
    ais: Any = None
    faces: Any = None
    band_faces: list[Any] = field(default_factory=list)


class LegendBar(QWidget):
    """Colour legend of the deviation contour: a ramp with value ticks, drawn beside the view."""

    WIDTH = 74

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(self.WIDTH)
        self._range = (0.0, 1.0)
        self._title = ""
        self._unit = "mm"
        self.setVisible(False)

    def set_range(self, low: float, high: float, title: str, unit: str = "mm") -> None:
        self._range, self._title, self._unit = (low, high), title, unit
        self.update()

    def ticks(self) -> list[tuple[float, float]]:
        """(fraction from the bottom, value) of the legend labels."""
        low, high = self._range
        return [(k / 4, low + (high - low) * k / 4) for k in range(5)]

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(COLORS.panel))
        font = QFont(self.font())
        font.setPointSizeF(8.0)
        p.setFont(font)
        p.setPen(QColor(VIEWPORT.legend_text))
        p.drawText(QRectF(4, 6, self.width() - 8, 16), Qt.AlignmentFlag.AlignLeft, self._title)
        top, bottom, x0, bw = 34.0, float(self.height()) - 16.0, 8.0, 14.0
        n = scene.BANDS
        h = (bottom - top) / n
        p.setPen(Qt.PenStyle.NoPen)
        for band in range(n):
            r, g, b = scene.ramp_rgb((band + 0.5) / n)
            p.setBrush(QColor.fromRgbF(r, g, b))
            p.drawRect(QRectF(x0, bottom - (band + 1) * h, bw, h + 0.6))
        p.setPen(QPen(QColor(COLORS.border_hover), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(x0, top, bw, bottom - top))
        p.setPen(QColor(VIEWPORT.legend_text))
        for frac, value in self.ticks():
            y = bottom - frac * (bottom - top)
            p.drawLine(int(x0 + bw), int(y), int(x0 + bw + 3), int(y))
            p.drawText(QRectF(x0 + bw + 5, y - 8, self.width() - x0 - bw - 6, 16),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{value:.3g}")  # fmt: skip
        p.setPen(QColor(COLORS.text_muted))
        p.drawText(
            QRectF(4, bottom + 1, self.width() - 8, 14), Qt.AlignmentFlag.AlignLeft, self._unit
        )
        p.end()


def _canvas_class() -> Any:
    """``qtViewer3d`` with a click that selects only when the mouse did not drag, and a gentler wheel."""
    from OCC.Display import backend

    backend.load_backend("pyside6")
    from OCC.Display.qtDisplay import qtViewer3d

    class OccCanvas(qtViewer3d):
        clicked = Signal(int, int)

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._press_at: tuple[int, int] | None = None
            self._moved = False

        def wheelEvent(self, event: Any) -> None:  # noqa: N802
            self._display.ZoomFactor(1.25 if event.angleDelta().y() > 0 else 0.8)

        def mousePressEvent(self, event: Any) -> None:  # noqa: N802
            self._press_at = (event.pos().x(), event.pos().y())
            self._moved = False
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
            if self._press_at is not None and event.buttons():
                dx, dy = event.pos().x() - self._press_at[0], event.pos().y() - self._press_at[1]
                self._moved = self._moved or abs(dx) + abs(dy) > 4
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
            pos = event.pos()
            if event.button() == Qt.MouseButton.LeftButton and not self._moved:
                self.clicked.emit(pos.x(), pos.y())
            self._press_at = None
            self._drawbox = False
            self.cursor = "arrow"

    return OccCanvas


class ViewerPanel(QFrame):
    """Viewport with toolbar, legend and banner. ``facePicked(rows)`` carries the (name, value)
    rows of a clicked face (an empty list when the click hit nothing)."""

    facePicked = Signal(list)
    stateChanged = Signal()

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportPanel")
        self._layers: dict[str, Layer] = {}
        self._visible = {"reference": True, "deformed": True, "result": True, "deviation": True}
        self._display_mode = "shaded"
        self._glass = False
        self._overlay = False
        self._mesh_edges = False
        self._deviation_range: tuple[float, float] = (0.0, 1.0)
        self._ready = False
        self._selected: tuple[str, int] | None = None
        self.canvas: Any = None
        self.placeholder: QLabel | None = None
        self.banner = QLabel("")
        self.banner.setObjectName("staleBanner")
        self.banner.setVisible(False)
        self.legend = LegendBar()
        self.actions: dict[str, QAction] = {}
        self.toolbar = self._create_toolbar()

        self.canvas = self._make_canvas()
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        if self.canvas is None:
            self.placeholder = QLabel("3D viewer unavailable (no OpenGL context)")
            self.placeholder.setObjectName("panelMessage")
            self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            body.addWidget(self.placeholder, 1)
        else:
            self.canvas.setMinimumSize(200, 150)
            self.canvas.clicked.connect(self._on_click)
            body.addWidget(self.canvas, 1)
        body.addWidget(self.legend)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.banner)
        layout.addLayout(body, 1)
        self._sync_actions()

    # ------------------------------------------------------------------------------------ toolbar
    def _action(self, key: str, text: str, tip: str, slot: Any, *, checkable: bool = False,
                checked: bool = False, group: QActionGroup | None = None) -> QAction:  # fmt: skip
        action = QAction(icons.icon(self._icon_name(key)), text, self)
        action.setToolTip(f"{text}: {tip}" if tip else text)
        action.setStatusTip(tip or text)
        action.setCheckable(checkable)
        action.setChecked(checked)
        if group is not None:
            group.addAction(action)
        if checkable:
            action.toggled.connect(lambda on, f=slot: f(on))
        else:
            action.triggered.connect(lambda _c=False, f=slot: f())
        self.actions[key] = action
        return action

    @staticmethod
    def _icon_name(key: str) -> str:
        return {
            "fit": "fit", "iso": "view_iso", "front": "view_front", "back": "view_back", "top": "view_top",
            "bottom": "view_bottom", "left": "view_left", "right": "view_right", "shaded": "shaded",
            "wireframe": "wireframe", "shaded_edges": "shaded_edges", "transparency": "transparency",
            "reference": "show_reference", "deformed": "show_deformed", "result": "show_result",
            "overlay": "overlay", "mesh_edges": "mesh_edges", "deviation": "deviation",
            "screenshot": "screenshot",
        }[key]  # fmt: skip

    def _create_toolbar(self) -> QToolBar:
        bar = QToolBar("Viewport")
        bar.setObjectName("viewportToolBar")
        bar.setMovable(False)
        bar.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        bar.addAction(
            self._action("fit", "Fit all", "fit the whole scene in the view (F)", self.fit_all)
        )
        bar.addSeparator()
        for key, title in (("iso", "Isometric"), ("front", "Front"), ("back", "Back"), ("top", "Top"),
                           ("bottom", "Bottom"), ("left", "Left"), ("right", "Right")):  # fmt: skip
            bar.addAction(
                self._action(key, title, f"{title.lower()} view", lambda k=key: self.set_view(k))
            )
        bar.addSeparator()
        modes = QActionGroup(self)
        for key, title, tip in (("shaded", "Shaded", "solid surfaces"), ("wireframe", "Wireframe", "edges only"),
                                ("shaded_edges", "Shaded with edges", "solid surfaces and edges")):  # fmt: skip
            bar.addAction(self._action(key, title, tip, lambda on, k=key: on and self.set_display_mode(k),
                                       checkable=True, checked=key == "shaded", group=modes))  # fmt: skip
        bar.addAction(self._action("transparency", "Transparency", "see through the CAD surfaces",
                                   self.set_glass, checkable=True))  # fmt: skip
        bar.addSeparator()
        for role in ("reference", "deformed", "result"):
            bar.addAction(self._action(role, ROLE_TITLES[role], "show or hide",
                                       lambda on, r=role: self.set_layer_visible(r, on),
                                       checkable=True, checked=True))  # fmt: skip
        bar.addAction(self._action("overlay", "Overlay comparison",
                                   "the reference as a ghost over the result", self.set_overlay, checkable=True))  # fmt: skip
        bar.addSeparator()
        bar.addAction(self._action("mesh_edges", "Mesh edges", "show the triangle edges of meshes",
                                   self.set_mesh_edges, checkable=True))  # fmt: skip
        bar.addAction(self._action("deviation", ROLE_TITLES["deviation"],
                                   "colour the result by its distance to the target (with legend)",
                                   lambda on: self.set_layer_visible("deviation", on),
                                   checkable=True, checked=True))  # fmt: skip
        bar.addSeparator()
        bar.addAction(self._action("screenshot", "Save screenshot", "write the view to an image file",
                                   self.save_screenshot_dialog))  # fmt: skip
        return bar

    def _sync_actions(self) -> None:
        for role in ROLES:
            action = self.actions[role]
            present = role in self._layers
            action.setEnabled(present)
            action.blockSignals(True)
            action.setChecked(self._visible[role] and present)
            action.blockSignals(False)
        for key in ("overlay",):
            self.actions[key].setEnabled("reference" in self._layers and "result" in self._layers)
        self.actions["mesh_edges"].blockSignals(True)
        self.actions["mesh_edges"].setChecked(self._mesh_edges)
        self.actions["mesh_edges"].blockSignals(False)
        self.actions["overlay"].blockSignals(True)
        self.actions["overlay"].setChecked(self._overlay)
        self.actions["overlay"].blockSignals(False)
        legend_on = "deviation" in self._layers and self._visible["deviation"]
        self.legend.setVisible(legend_on)
        self.stateChanged.emit()

    # ------------------------------------------------------------------------------------ canvas
    @property
    def has_viewer(self) -> bool:
        return self.canvas is not None

    def _make_canvas(self) -> Any:
        if not viewer_available():
            return None
        try:
            return _canvas_class()(self)
        except Exception:  # noqa: BLE001 - any failure means: no viewer, the window still works
            return None

    @property
    def _display(self) -> Any:
        return self.canvas.display

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        if self.canvas is not None and not self._ready:
            try:
                self.canvas.InitDriver()
                self._display.View.SetBgGradientColors(
                    scene.colour(VIEWPORT.background_top),
                    scene.colour(VIEWPORT.background_bottom),
                    2,
                    True,
                )
                self._display.display_triedron()
                self._configure_highlight()
                self._ready = True
                for role in list(self._layers):
                    self._draw(role)
                self.fit_all()
            except Exception:  # noqa: BLE001
                self._swap_for_placeholder()

    def _configure_highlight(self) -> None:
        try:
            from OCC.Core.Prs3d import Prs3d_TypeOfHighlight_Dynamic, Prs3d_TypeOfHighlight_Selected

            ctx = self._display.Context
            ctx.HighlightStyle(Prs3d_TypeOfHighlight_Selected).SetColor(
                scene.colour(VIEWPORT.selection)
            )
            ctx.HighlightStyle(Prs3d_TypeOfHighlight_Dynamic).SetColor(scene.colour("#F2B84B"))
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

    def _swap_for_placeholder(self) -> None:
        canvas, self.canvas, self._ready = self.canvas, None, False
        if canvas is not None:
            canvas.setParent(None)
            canvas.deleteLater()
        self.placeholder = QLabel("3D viewer unavailable (OpenGL initialisation failed)")
        self.placeholder.setObjectName("panelMessage")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout().itemAt(2).layout().insertWidget(0, self.placeholder, 1)  # type: ignore[union-attr]

    def _render(self) -> None:
        if self._ready:
            self.canvas.update()

    def render_now(self) -> None:
        """Redraw synchronously (screenshots)."""
        if self._ready:
            self._display.Repaint()

    # ------------------------------------------------------------------------------------ content
    def state(self) -> dict[str, tuple[bool, bool]]:
        """``{role: (present, shown)}`` of every layer, for tests and the status line."""
        return {r: (r in self._layers, r in self._layers and self._visible[r]) for r in ROLES}

    def loaded(self) -> list[str]:
        return sorted(self._layers)

    def set_banner(self, text: str) -> None:
        self.banner.setText(text)
        self.banner.setVisible(bool(text))

    def set_shape(self, role: str, shape: Any) -> None:
        """Show a CAD shape as ``reference`` or ``result``."""
        self.clear(role)
        self._layers[role] = Layer("shape", shape=shape, faces=scene.face_map(shape))
        self._after_change(role, fit=True)

    def set_mesh(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        """Show a triangle mesh as the ``deformed`` layer."""
        self.clear("deformed")
        self._layers["deformed"] = Layer("mesh", shape=scene.mesh_shape(vertices, triangles))
        self._after_change("deformed", fit=True)

    def set_points(self, points: np.ndarray, values: np.ndarray) -> None:
        """Show nodal points coloured by ``values`` (displacement magnitude) as ``deformed``."""
        self.clear("deformed")
        high = scene.nice_limit(float(np.max(values))) if len(values) else 1.0
        self._layers["deformed"] = Layer(
            "points", data=(np.asarray(points), np.asarray(values), 0.0, high)
        )
        self._after_change("deformed", fit=True)

    def set_deviation(self, vertices: np.ndarray, triangles: np.ndarray, groups: np.ndarray, values: np.ndarray,
                      signed: bool, title: str, *, show: bool = True) -> None:  # fmt: skip
        """Show the result's surface in contour bands of ``values``; sets the legend."""
        self.clear("deviation")
        peak = (
            max(scene.nice_limit(float(np.max(np.abs(values)))), MIN_RANGE_MM)
            if len(values)
            else 1.0
        )
        low, high = (-peak, peak) if signed else (0.0, peak)
        self._deviation_range = (low, high)
        self.legend.set_range(low, high, title)
        compound, faces = scene.banded_shape(vertices, triangles, groups, values, low, high)
        self._layers["deviation"] = Layer("bands", shape=compound, band_faces=faces)
        self._visible["deviation"] = show
        self._after_change("deviation", fit=False)

    def clear(self, role: str) -> None:
        layer = self._layers.pop(role, None)
        if layer is not None and layer.ais is not None and self._ready:
            self._display.Context.Remove(layer.ais, False)
        if self._selected is not None and self._selected[0] == role:
            self._selected = None
        if role == "result":
            self._overlay = False
        self._sync_actions()
        self._apply_all()

    def clear_all(self) -> None:
        for role in list(self._layers):
            self.clear(role)

    def _after_change(self, role: str, *, fit: bool) -> None:
        if self._ready:
            self._draw(role)
            if fit and len([r for r in self._layers if r != "deviation"]) <= 1:
                self.fit_all()
        self._sync_actions()
        self._apply_all()

    def _draw(self, role: str) -> None:
        layer = self._layers[role]
        ctx = self._display.Context
        if layer.kind in ("shape", "mesh"):
            from OCC.Core.AIS import AIS_Shape

            ais = AIS_Shape(layer.shape)
            ais.SetColor(scene.colour(ROLE_COLOURS[role]))
            ais.Attributes().SetDeviationCoefficient(DEVIATION_COEFFICIENT)
            ais.Attributes().SetDeviationAngle(DEVIATION_ANGLE)
        elif layer.kind == "bands":
            from OCC.Core.AIS import AIS_ColoredShape

            ais = AIS_ColoredShape(layer.shape)
            for face, band in layer.band_faces:
                ais.SetCustomColor(face, scene.band_colour(band))
        else:
            pts, vals, low, high = layer.data
            ais = scene.point_cloud(pts, vals, low, high)
            self._point_style(ais)
        layer.ais = ais
        ctx.Display(ais, False)
        if layer.kind == "shape":
            ctx.Activate(ais, 4, False)  # face selection
        else:
            ctx.Deactivate(ais)
        self._style(role)

    @staticmethod
    def _point_style(ais: Any) -> None:
        try:
            from OCC.Core.Aspect import Aspect_TOM_BALL
            from OCC.Core.Prs3d import Prs3d_PointAspect

            aspect = Prs3d_PointAspect(Aspect_TOM_BALL, scene.colour("#000000"), 5.0)
            ais.Attributes().SetPointAspect(aspect)
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

    # ------------------------------------------------------------------------------------ styling
    def _apply_all(self) -> None:
        if not self._ready:
            return
        for role in self._layers:
            self._style(role)
        self._render()

    def _style(self, role: str) -> None:
        layer = self._layers[role]
        if layer.ais is None:
            return
        ctx, ais = self._display.Context, layer.ais
        shown = self._visible[role]
        if role == "result" and self.layer_visible("deviation"):
            shown = False  # the contour is the same surface, coloured
        overlay = self._overlay and "reference" in self._layers and "result" in self._layers
        if role == "reference" and overlay:
            transparency = GHOST_TRANSPARENCY
        elif role == "result" and overlay:
            transparency = RESULT_IN_OVERLAY
        elif self._glass and layer.kind != "points":
            transparency = GLASS_TRANSPARENCY
        else:
            transparency = 0.0
        if layer.kind == "mesh" and "result" in self._layers:
            transparency = max(
                transparency, 0.72
            )  # a target mesh over the result stays see-through
        if layer.kind in ("shape", "mesh", "bands"):
            ctx.SetTransparency(ais, transparency, False)
        if layer.kind == "shape":
            ctx.SetDisplayMode(ais, 0 if self._display_mode == "wireframe" else 1, False)
            ghost = role == "reference" and overlay
            self._set_edges(ais, self._display_mode != "shaded" or ghost, ctx)
        elif layer.kind == "mesh":
            self._set_mesh_edges(ais, self._mesh_edges or self._display_mode != "shaded", ctx)
        elif layer.kind == "bands":
            self._set_mesh_edges(ais, self._mesh_edges, ctx)
        if shown:
            ctx.Display(ais, False)
            if layer.kind != "shape":
                ctx.Deactivate(ais)
        else:
            ctx.Erase(ais, False)

    @staticmethod
    def _set_edges(ais: Any, on: bool, ctx: Any) -> None:
        drawer = ais.Attributes()
        if drawer.FaceBoundaryDraw() != on:
            drawer.SetFaceBoundaryDraw(on)
            ais.SetToUpdate()
            ctx.Redisplay(ais, False)

    @staticmethod
    def _set_mesh_edges(ais: Any, on: bool, ctx: Any) -> None:
        try:
            aspect = ais.Attributes().ShadingAspect().Aspect()
            if bool(aspect.ToDrawEdges()) != on:
                aspect.SetEdgeOn() if on else aspect.SetEdgeOff()
                aspect.SetEdgeColor(scene.colour(VIEWPORT.mesh_edge))
                ais.SetToUpdate()
                ctx.Redisplay(ais, False)
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

    # ------------------------------------------------------------------------------------ slots
    def set_layer_visible(self, role: str, on: bool) -> None:
        self._visible[role] = bool(on)
        self._sync_actions()
        self._apply_all()

    def layer_visible(self, role: str) -> bool:
        return role in self._layers and self._visible[role]

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        action = self.actions.get(mode)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self._apply_all()

    @property
    def display_mode(self) -> str:
        return self._display_mode

    def set_glass(self, on: bool) -> None:
        self._glass = bool(on)
        if self.actions["transparency"].isChecked() != self._glass:
            self.actions["transparency"].setChecked(self._glass)
        self._apply_all()

    def set_overlay(self, on: bool) -> None:
        self._overlay = bool(on)
        if self._overlay:
            for role in ("reference", "result"):
                self._visible[role] = True
        self._sync_actions()
        self._apply_all()

    @property
    def overlay(self) -> bool:
        return self._overlay

    def set_mesh_edges(self, on: bool) -> None:
        self._mesh_edges = bool(on)
        self._sync_actions()
        self._apply_all()

    def fit_all(self) -> None:
        if self._ready:
            self._display.View.FitAll(FIT_MARGIN, False)
            self._display.View.ZFitAll()
            self._render()

    def set_view(self, name: str) -> None:
        if not self._ready:
            return
        d = self._display
        {"iso": d.View_Iso, "front": d.View_Front, "back": d.View_Rear, "top": d.View_Top,
         "bottom": d.View_Bottom, "left": d.View_Left, "right": d.View_Right}[name]()  # fmt: skip
        self.fit_all()

    def save_screenshot(self, path: str | os.PathLike[str]) -> bool:
        """Write the view to an image file (PNG/JPG/BMP by suffix); False without a viewer."""
        if not self._ready:
            return False
        self.render_now()
        return bool(self._display.View.Dump(str(path)))

    def save_screenshot_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save screenshot", "view.png", "PNG image (*.png)"
        )
        if path:
            self.save_screenshot(Path(path).with_suffix(".png"))

    # ------------------------------------------------------------------------------------ picking
    def _on_click(self, x: int, y: int) -> None:
        d = self._display
        d.Context.ClearSelected(False)
        d.MoveTo(x, y)
        d.Select(x, y)
        rows: list[tuple[str, str]] = []
        self._selected = None
        for picked in d.selected_shapes:
            face = scene.as_face(picked)
            if face is None:
                continue
            for role in ("result", "reference"):
                layer = self._layers.get(role)
                if layer is None or layer.faces is None:
                    continue
                index = layer.faces.FindIndex(face)
                if index > 0:
                    self._selected = (role, index)
                    rows = [
                        ("Object", ROLE_TITLES[role]),
                        *scene.face_info(layer.shape, face, index),
                    ]
                    break
            if rows:
                break
        self.facePicked.emit(rows)

    def clear_selection(self) -> None:
        if self._ready:
            self._display.Context.ClearSelected(True)
        self._selected = None
