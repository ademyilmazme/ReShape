# ruff: noqa: E501
"""The 3D viewport: an OCC V3d/AIS view with its own compact icon toolbar.

Objects: ``reference`` (the input CAD), ``deformed`` (the target STL mesh, or the nodal points of
Mode 3 coloured by displacement magnitude) and ``result`` (the reconstructed solid). A CAD object
with more than one body (solid) is displayed body by body, each its own ``AIS_Shape``; a body's
object id is ``<role>#<k>`` (1-based). Every object and body can be hidden and shown; the hidden
set is kept by id, so it survives switching the displayed result and every display mode.

The deviation contour is a way of showing the result: when it is on, the result's surface is drawn
in the contour bands and the legend (``legend.LegendOverlay``: OpenCascade's ``AIS_ColorScale``)
appears in the top-left corner. The nodal points of Mode 3 are coloured by the same kind of scale
and have the legend when no contour is shown. Standard shaded geometry is the default.

The scene state lives in plain Python (so it works, and is testable, where no OpenGL context
exists); the OCC objects are created when the canvas is ready.

Mouse: left drag rotates, middle drag pans, right drag and the wheel zoom, a click selects a face.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolBar,
    QVBoxLayout,
)

from . import icons, scene
from .editview import EditView
from .legend import ContourScale, LegendOverlay
from .retopoview import RetopoView
from .theme import TOOLBAR_ICON_SIZE, VIEWPORT

ROLES = ("reference", "deformed", "segmentation", "result", "deviation")
OBJECT_ROLES = ("reference", "deformed", "segmentation", "result")
ROLE_TITLES = {
    "reference": "Reference (original CAD)",
    "deformed": "Deformed (target mesh / nodal field)",
    "segmentation": "Mesh segmentation (regions)",
    "result": "Reconstructed result",
    "deviation": "Deviation contour",
}
SEG_LINES = {  # key: (title, tip, colour, width, on at first)
    "seg_sharp": ("Feature edges", "the sharp mesh edges found by the edge classifier",
                  "#C8463F", 2.0, True),
    "seg_boundary": ("Region boundaries", "the mesh edges between two regions", "#1E232B", 1.5,
                     False),
    "seg_cad": ("CAD face boundaries", "the edges of the reconstructed result over the regions",
                "#2C5A85", 2.0, False),
}  # fmt: skip
ROLE_COLOURS = {
    "reference": VIEWPORT.reference,
    "deformed": VIEWPORT.deformed,
    "result": VIEWPORT.result,
}
GHOST_TRANSPARENCY = 0.72
GLASS_TRANSPARENCY = 0.5
RESULT_IN_OVERLAY = 0.3
FIT_MARGIN = 0.08
DEVIATION_COEFFICIENT = 0.0002  # display tessellation: finer than the AIS default (0.001)
DEVIATION_ANGLE = 0.2


def viewer_available() -> bool:
    """False where an OpenGL window cannot be created (offscreen, minimal, or forced off)."""
    if os.environ.get("RESHAPE_GUI_NO_VIEWER"):
        return False
    return os.environ.get("QT_QPA_PLATFORM", "").lower() not in ("offscreen", "minimal")


def role_of(object_id: str) -> str:
    return object_id.split("#", 1)[0]


@dataclass(slots=True)
class Layer:
    """One displayed item: its data, its bodies, their OCC objects (once drawn) and the face map
    (CAD only). ``scale`` is the colour scale of a coloured layer (bands, points)."""

    kind: str  # "shape" | "mesh" | "points" | "bands" | "regions"
    shape: Any = None
    data: Any = None
    bodies: list[Any] = field(default_factory=list)
    ais: list[Any] = field(default_factory=list)
    faces: Any = None
    band_faces: list[Any] = field(default_factory=list)
    scale: ContourScale | None = None
    coloured: bool = False  # points drawn in the colours of their scale (contour mode)
    extra: dict[str, Any] = field(default_factory=dict)  # regions: edge overlays by key


def _canvas_class() -> Any:
    """``qtViewer3d`` with a click that selects only when the mouse did not drag, a gentler wheel
    and a ``resized`` signal."""
    from OCC.Display import backend

    backend.load_backend("pyside6")
    from OCC.Display.qtDisplay import qtViewer3d

    class OccCanvas(qtViewer3d):
        clicked = Signal(int, int)
        boxed = Signal(int, int, int, int)  # Shift+drag: the box (x0, y0, x1, y1)
        resized = Signal()

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._press_at: tuple[int, int] | None = None
            self._moved = False

        def wheelEvent(self, event: Any) -> None:  # noqa: N802
            self._display.ZoomFactor(1.25 if event.angleDelta().y() > 0 else 0.8)

        def resizeEvent(self, event: Any) -> None:  # noqa: N802
            super().resizeEvent(event)
            self.resized.emit()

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
            if event.button() == Qt.MouseButton.LeftButton and getattr(self, "_select_area", False) \
                    and self._drawbox:  # fmt: skip
                x, y, dx, dy = self._drawbox
                self.boxed.emit(min(x, x + dx), min(y, y + dy), max(x, x + dx), max(y, y + dy))
                self._select_area = False
                self.update()
            elif event.button() == Qt.MouseButton.LeftButton and not self._moved:
                self.clicked.emit(pos.x(), pos.y())
            self._press_at = None
            self._drawbox = False
            self.cursor = "arrow"

    return OccCanvas


class ViewerPanel(QFrame):
    """Viewport with toolbar and banner.

    Signals: ``objectPicked(object_id, rows)`` after a click (the picked body and the (name, value)
    rows of its face; ``""`` and ``[]`` when the click hit nothing); ``visibilityChanged()`` when
    an object is hidden or shown; ``stateChanged()`` after any change of the scene."""

    objectPicked = Signal(str, list)
    visibilityChanged = Signal()
    stateChanged = Signal()
    editSelectionChanged = Signal(str, list)  # repair workspace: kind, 0-based indices
    retopoClicked = Signal(object, str)  # Retopology workspace: view ray of a click, pick mode

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportPanel")
        self._layers: dict[str, Layer] = {}
        self._hidden: set[str] = set()  # object ids hidden by the user (roles and bodies)
        self._contour = False  # the deviation contour replaces the shaded result
        self._display_mode = "shaded"
        self._glass = False
        self._overlay = False
        self._mesh_edges = False
        self._seg_lines = {key: spec[4] for key, spec in SEG_LINES.items()}
        self._ready = False
        self._selected: tuple[str, int] | None = None
        self._highlighted: list[Any] = []
        self._highlight_ids: list[str] = []
        self.legend: LegendOverlay | None = None
        self.canvas: Any = None
        self.placeholder: QLabel | None = None
        self.banner = QLabel("")
        self.banner.setObjectName("staleBanner")
        self.banner.setVisible(False)
        self.actions: dict[str, QAction] = {}
        self.edit = EditView(self)
        self.retopo = RetopoView(self)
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
            self.canvas.boxed.connect(self._on_box)
            self.canvas.resized.connect(self._relayout_legend)
            body.addWidget(self.canvas, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.banner)
        layout.addLayout(body, 1)
        self._sync_actions()

    # ------------------------------------------------------------------------------------ toolbar
    def _action(self, key: str, text: str, tip: str, slot: Any, *, checkable: bool = False,
                checked: bool = False, group: QActionGroup | None = None, shortcut: str = "") -> QAction:  # fmt: skip
        action = QAction(icons.icon(self._icon_name(key)), text, self)
        if shortcut:
            action.setShortcut(shortcut)
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        suffix = f" ({shortcut})" if shortcut else ""
        action.setToolTip(f"{text}: {tip}{suffix}" if tip else text + suffix)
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
            "screenshot": "screenshot", "segmentation": "segmentation", "seg_sharp": "seg_sharp",
            "seg_boundary": "seg_boundary", "seg_cad": "seg_cad",
        }[key]  # fmt: skip

    def _create_toolbar(self) -> QToolBar:
        bar = QToolBar("Viewport")
        bar.setObjectName("viewportToolBar")
        bar.setMovable(False)
        bar.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        bar.addAction(
            self._action(
                "fit", "Fit all", "fit the visible objects in the view", self.fit_all, shortcut="F"
            )
        )
        bar.addSeparator()
        for key, title in (("iso", "Isometric"), ("front", "Front"), ("back", "Back"), ("top", "Top"),
                           ("bottom", "Bottom"), ("left", "Left"), ("right", "Right")):  # fmt: skip
            bar.addAction(
                self._action(
                    key,
                    title,
                    f"look at the model from the {title.lower()} direction",
                    lambda k=key: self.set_view(k),
                )  # fmt: skip
            )
        bar.addSeparator()
        modes = QActionGroup(self)
        for key, title, tip in (("shaded", "Shaded", "solid surfaces (default)"), ("wireframe", "Wireframe", "edges only"),
                                ("shaded_edges", "Shaded with edges", "solid surfaces and their edges")):  # fmt: skip
            bar.addAction(self._action(key, title, tip, lambda on, k=key: on and self.set_display_mode(k),
                                       checkable=True, checked=key == "shaded", group=modes))  # fmt: skip
        bar.addAction(self._action("transparency", "Transparency", "see through the CAD surfaces",
                                   self.set_glass, checkable=True))  # fmt: skip
        bar.addSeparator()
        for role, tip in (("reference", "show or hide the reference CAD"),
                          ("deformed", "show or hide the target mesh or nodal field"),
                          ("segmentation", "show or hide the regions of the mesh segmentation"),
                          ("result", "show or hide the reconstructed result")):  # fmt: skip
            bar.addAction(self._action(role, ROLE_TITLES[role], tip,
                                       lambda on, r=role: self.set_layer_visible(r, on),
                                       checkable=True, checked=True))  # fmt: skip
        bar.addAction(self._action("overlay", "Overlay comparison",
                                   "the reference as a ghost over the result", self.set_overlay, checkable=True))  # fmt: skip
        bar.addSeparator()
        bar.addAction(self._action("mesh_edges", "Mesh edges", "show the triangle edges of meshes and contours",
                                   self.set_mesh_edges, checkable=True))  # fmt: skip
        for key, (title, tip, _c, _w, on) in SEG_LINES.items():
            bar.addAction(self._action(key, title, tip, lambda v, k=key: self.set_segmentation_lines(k, v),
                                       checkable=True, checked=on))  # fmt: skip
        bar.addAction(self._action("deviation", ROLE_TITLES["deviation"],
                                   "colour the result by its distance to the target, with the colour scale",
                                   lambda on: self.set_layer_visible("deviation", on),
                                   checkable=True, checked=False))  # fmt: skip
        bar.addSeparator()
        bar.addAction(self._action("screenshot", "Save screenshot", "write the view to a PNG image",
                                   self.save_screenshot_dialog))  # fmt: skip
        return bar

    def _sync_actions(self) -> None:
        for role in ROLES:
            action = self.actions[role]
            present = role in self._layers or (role == "deviation" and self._points() is not None)
            action.setEnabled(present)
            action.blockSignals(True)
            action.setChecked(self.layer_visible(role))
            action.blockSignals(False)
        self.actions["overlay"].setEnabled("reference" in self._layers and "result" in self._layers)
        for key, on in (("mesh_edges", self._mesh_edges), ("overlay", self._overlay),
                        *self._seg_lines.items()):  # fmt: skip
            self.actions[key].blockSignals(True)
            self.actions[key].setChecked(on)
            self.actions[key].blockSignals(False)
        seg = "segmentation" in self._layers
        for key in SEG_LINES:
            self.actions[key].setEnabled(seg and (key != "seg_cad" or "result" in self._layers))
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

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def context(self) -> Any:
        return self._display.Context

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
                self.legend = LegendOverlay(self._display.Context, scene.colour)
                self.legend.dpr = float(self.canvas.devicePixelRatioF())
                self._ready = True
                for role in list(self._layers):
                    self._draw(role)
                self._apply_all()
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
        return {r: (r in self._layers, self.layer_visible(r)) for r in ROLES}

    def loaded(self) -> list[str]:
        return sorted(self._layers)

    def set_banner(self, text: str) -> None:
        self.banner.setText(text)
        self.banner.setVisible(bool(text))

    def set_shape(self, role: str, shape: Any, *, fit: bool = True) -> None:
        """Show a CAD shape as ``reference`` or ``result`` (one object per body)."""
        self.clear(role, keep_highlight=True)
        self._layers[role] = Layer(
            "shape", shape=shape, bodies=scene.bodies(shape), faces=scene.face_map(shape)
        )
        self._after_change(role, fit=fit)

    def set_mesh(self, vertices: np.ndarray, triangles: np.ndarray, *, fit: bool = True) -> None:
        """Show a triangle mesh as the ``deformed`` object."""
        self.clear("deformed", keep_highlight=True)
        self._layers["deformed"] = Layer("mesh", shape=scene.mesh_shape(vertices, triangles))
        self._after_change("deformed", fit=fit)

    def set_points(self, points: np.ndarray, values: np.ndarray, *, fit: bool = True,
                   title: str = "|Displacement| of the nodes") -> None:  # fmt: skip
        """Show nodal points coloured by ``values`` (displacement magnitude) as ``deformed``."""
        self.clear("deformed", keep_highlight=True)
        scale = ContourScale.of(values, title)
        self._layers["deformed"] = Layer(
            "points", data=(np.asarray(points), np.asarray(values)), scale=scale
        )
        self._after_change("deformed", fit=fit)

    def set_deviation(self, vertices: np.ndarray, triangles: np.ndarray, groups: np.ndarray, values: np.ndarray,
                      title: str, *, show: bool | None = None) -> None:  # fmt: skip
        """The result's surface in contour bands of ``values`` over their own range; ``show``
        switches the contour on or off (``None``: as it is)."""
        self.clear("deviation")
        scale = ContourScale.of(values, title)
        compound, faces = scene.banded_shape(vertices, triangles, groups, values, scale)
        self._layers["deviation"] = Layer("bands", shape=compound, band_faces=faces, scale=scale)
        if show is not None:
            self._contour = bool(show)
        self._after_change("deviation", fit=False)

    def set_segmentation(self, vertices: np.ndarray, triangles: np.ndarray, labels: np.ndarray,
                         regions: list[dict], edges: dict[str, np.ndarray]) -> None:  # fmt: skip
        """Show a mesh segmentation (``reshape.api.mesh_segmentation``): one object per region
        in its own colour (``segmentation#k`` for the k-th row of ``regions``), with the feature
        edges and region boundaries as overlays."""
        self.clear("segmentation", keep_highlight=True)
        ids = [int(r["region"]) for r in regions]
        faces = scene.region_faces(vertices, triangles, labels, ids)
        compound = scene.compound_of(faces)
        lines = {"seg_sharp": scene.segment_lines(vertices, edges.get("sharp", np.zeros((0, 2)))),
                 "seg_boundary": scene.segment_lines(vertices, edges.get("boundary", np.zeros((0, 2))))}  # fmt: skip
        self._layers["segmentation"] = Layer(
            "regions", shape=compound, bodies=faces, faces=scene.face_map(compound),
            data={"rows": list(regions), "lines": lines},
        )  # fmt: skip
        self._after_change("segmentation", fit=False)

    def region_rows(self, object_id: str) -> list[dict]:
        """The rows of the regions of a segmentation object (the role: all of them)."""
        layer = self._layers.get("segmentation")
        if layer is None or role_of(object_id) != "segmentation":
            return []
        rows = layer.data["rows"]
        if "#" in object_id:
            k = int(object_id.split("#", 1)[1])
            return [rows[k - 1]] if 0 < k <= len(rows) else []
        return list(rows)

    def body_titles(self, role: str) -> list[str]:
        """Titles of the bodies of ``role`` in the project tree."""
        layer = self._layers.get(role)
        if layer is not None and layer.kind == "regions":
            return [f"R{r['region']}: {scene.REGION_KINDS.get(r['kind'], r['kind'])}"
                    for r in layer.data["rows"]]  # fmt: skip
        return [f"Body {k}" for k in range(1, self.body_count(role) + 1)]

    def set_segmentation_lines(self, key: str, on: bool) -> None:
        self._seg_lines[key] = bool(on)
        self._sync_actions()
        self._apply_all()

    def clear(self, role: str, *, keep_highlight: bool = False) -> None:
        layer = self._layers.pop(role, None)
        if layer is not None and self._ready:
            self._clear_highlight()
            for ais in [*layer.ais, *layer.extra.values()]:
                self._display.Context.Remove(ais, False)
        if self._selected is not None and self._selected[0] == role:
            self._selected = None
        if role == "result":
            self._overlay = False
        if not keep_highlight:
            self._highlight_ids = [i for i in self._highlight_ids if role_of(i) != role]
        self._sync_actions()
        self._apply_all()

    def clear_all(self) -> None:
        for role in list(self._layers):
            self.clear(role)

    def _after_change(self, role: str, *, fit: bool) -> None:
        if self._ready:
            self._draw(role)
        self._sync_actions()
        self._apply_all()
        if fit:
            self.fit_all()

    def _draw(self, role: str) -> None:
        layer = self._layers[role]
        ctx = self._display.Context
        layer.ais = []
        if layer.kind == "shape" and role == "result" and self.edit.active:
            layer.ais.append(self.edit.make_ais(layer.shape, (DEVIATION_COEFFICIENT, DEVIATION_ANGLE)))
        elif layer.kind == "shape":
            from OCC.Core.AIS import AIS_Shape

            for body in layer.bodies:
                ais = AIS_Shape(body)
                ais.SetColor(scene.colour(ROLE_COLOURS[role]))
                ais.Attributes().SetDeviationCoefficient(DEVIATION_COEFFICIENT)
                ais.Attributes().SetDeviationAngle(DEVIATION_ANGLE)
                # no iso-lines: every line drawn is a B-Rep edge (report 31: what looks like
                # fragmentation is then always real faces)
                ais.Attributes().UIsoAspect().SetNumber(0)
                ais.Attributes().VIsoAspect().SetNumber(0)
                layer.ais.append(ais)
        elif layer.kind == "mesh":
            from OCC.Core.AIS import AIS_Shape

            ais = AIS_Shape(layer.shape)
            ais.SetColor(scene.colour(ROLE_COLOURS[role]))
            layer.ais.append(ais)
        elif layer.kind == "bands":
            from OCC.Core.AIS import AIS_ColoredShape

            ais = AIS_ColoredShape(layer.shape)
            for face, band in layer.band_faces:
                ais.SetCustomColor(face, scene.band_colour(layer.scale, band))
            layer.ais.append(ais)
        elif layer.kind == "regions":
            from OCC.Core.AIS import AIS_Shape

            for k, face in enumerate(layer.bodies):
                ais = AIS_Shape(face)
                ais.SetColor(scene.region_colour(int(layer.data["rows"][k]["region"])))
                layer.ais.append(ais)
        else:
            pts, vals = layer.data
            layer.coloured = self._points_coloured()
            ais = scene.point_cloud(
                pts, vals, layer.scale, "" if layer.coloured else VIEWPORT.deformed
            )
            self._point_style(ais)
            layer.ais.append(ais)
        for ais in layer.ais:
            ctx.Display(ais, False)
            if layer.kind == "shape" and role == "result" and self.edit.active:
                ctx.Activate(ais, 4 if self.edit.kind == "face" else 2, False)
            elif layer.kind in ("shape", "regions"):
                ctx.Activate(ais, 4, False)  # face selection (a region is one face)
            else:
                ctx.Deactivate(ais)

    @staticmethod
    def _point_style(ais: Any) -> None:
        try:
            from OCC.Core.Aspect import Aspect_TOM_BALL
            from OCC.Core.Prs3d import Prs3d_PointAspect

            aspect = Prs3d_PointAspect(Aspect_TOM_BALL, scene.colour("#000000"), 5.0)
            ais.Attributes().SetPointAspect(aspect)
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

    # ------------------------------------------------------------------------------------ objects
    def object_ids(self) -> list[str]:
        """The objects that can be hidden and shown: each present role, then its bodies when it
        has more than one."""
        out: list[str] = []
        for role in OBJECT_ROLES:
            layer = self._layers.get(role)
            if layer is None:
                continue
            out.append(role)
            if len(layer.bodies) > 1:
                out += [f"{role}#{k}" for k in range(1, len(layer.bodies) + 1)]
        return out

    def body_count(self, role: str) -> int:
        layer = self._layers.get(role)
        return (
            len(layer.bodies)
            if layer is not None and layer.kind in ("shape", "regions")
            else (1 if layer else 0)
        )

    def body_shape(self, object_id: str) -> Any:
        """The shape of an object (a role: the whole shape; ``role#k``: the body)."""
        layer = self._layers.get(role_of(object_id))
        if layer is None:
            return None
        if "#" in object_id:
            k = int(object_id.split("#", 1)[1])
            return layer.bodies[k - 1] if 0 < k <= len(layer.bodies) else None
        return layer.shape

    def is_hidden(self, object_id: str) -> bool:
        """Hidden by the user, itself or through its role."""
        return object_id in self._hidden or role_of(object_id) in self._hidden

    def is_shown(self, object_id: str) -> bool:
        return role_of(object_id) in self._layers and not self.is_hidden(object_id)

    def set_visible(self, object_ids: Iterable[str], on: bool) -> None:
        """Show or hide objects; showing a body of a hidden role shows that body only."""
        ids = [i for i in object_ids if role_of(i) in OBJECT_ROLES]
        for oid in ids:
            role = role_of(oid)
            if on:
                if oid != role and role in self._hidden:
                    self._hidden.discard(role)
                    self._hidden.update(f"{role}#{k}" for k in range(1, self.body_count(role) + 1))
                self._hidden.discard(oid)
                if oid == role:
                    self._hidden -= {h for h in self._hidden if role_of(h) == role}
            else:
                self._hidden.add(oid)
        self._visibility_changed()

    def show_only(self, object_ids: Iterable[str]) -> None:
        """Hide every object except ``object_ids`` (and the roles they belong to)."""
        keep = {i for i in object_ids if role_of(i) in OBJECT_ROLES}
        hidden: set[str] = set()
        for role in OBJECT_ROLES:
            if role not in self._layers:
                continue
            bodies = (
                [f"{role}#{k}" for k in range(1, self.body_count(role) + 1)]
                if self.body_count(role) > 1
                else []
            )
            if role in keep:
                continue
            picked = [b for b in bodies if b in keep]
            if picked:
                hidden.update(b for b in bodies if b not in keep)
            else:
                hidden.add(role)
        self._hidden = hidden
        self._visibility_changed()

    def show_all(self) -> None:
        self._hidden.clear()
        self._visibility_changed()

    def hide_all(self) -> None:
        self._hidden = {r for r in OBJECT_ROLES if r in self._layers}
        self._visibility_changed()

    def _visibility_changed(self) -> None:
        self._sync_actions()
        self._apply_all()
        self.visibilityChanged.emit()

    def highlight(self, object_ids: Iterable[str]) -> None:
        """Highlight objects selected elsewhere (the project tree) in the selection colour."""
        self._highlight_ids = [i for i in object_ids if role_of(i) in self._layers]
        self._apply_highlight()
        self._render()

    def _clear_highlight(self) -> None:
        """Remove the tree highlight (before anything is erased: an erased object would keep its
        highlight drawn)."""
        ctx = self._display.Context
        for ais in self._highlighted:
            ctx.Unhilight(ais, False)
        self._highlighted = []

    def _apply_highlight(self) -> None:
        if not self._ready:
            return
        ctx = self._display.Context
        self._clear_highlight()
        try:
            from OCC.Core.Prs3d import Prs3d_TypeOfHighlight_Selected

            style = ctx.HighlightStyle(Prs3d_TypeOfHighlight_Selected)
        except Exception:  # noqa: BLE001
            return
        for oid in self._highlight_ids:
            for ais in self._ais_of(oid):
                if ctx.IsDisplayed(ais):
                    ctx.HilightWithColor(ais, style, False)
                    self._highlighted.append(ais)

    def _ais_of(self, object_id: str) -> list[Any]:
        layer = self._layers.get(role_of(object_id))
        if layer is None:
            return []
        if "#" in object_id:
            k = int(object_id.split("#", 1)[1])
            return [layer.ais[k - 1]] if 0 < k <= len(layer.ais) else []
        return list(layer.ais)

    # ------------------------------------------------------------------------------------ styling
    def _points(self) -> Layer | None:
        layer = self._layers.get("deformed")
        return layer if layer is not None and layer.kind == "points" else None

    def _points_coloured(self) -> bool:
        """Contour mode colours the nodal points by value, unless the result's contour is shown
        (one scale on screen at a time)."""
        return self._contour and not self.layer_visible("deviation")

    def _sync_points(self) -> None:
        layer = self._points()
        if layer is not None and layer.ais and layer.coloured != self._points_coloured():
            for ais in layer.ais:
                self._display.Context.Remove(ais, False)
            self._draw("deformed")

    def _apply_all(self) -> None:
        if not self._ready:
            return
        self._clear_highlight()
        self._sync_points()
        for role in self._layers:
            self._style(role)
        self._update_legend()
        self._apply_highlight()
        self._render()

    def _style(self, role: str) -> None:
        layer = self._layers[role]
        if not layer.ais:
            return
        ctx = self._display.Context
        role_shown = self.layer_visible(role)
        if role == "result" and self.layer_visible("deviation"):
            role_shown = False  # the contour is the same surface, coloured
        overlay = self._overlay and "reference" in self._layers and "result" in self._layers
        if role == "reference" and overlay:
            transparency = GHOST_TRANSPARENCY
        elif role == "result" and overlay:
            transparency = RESULT_IN_OVERLAY
        elif self._glass and layer.kind != "points":
            transparency = GLASS_TRANSPARENCY
        else:
            transparency = 0.0
        if layer.kind == "mesh" and self.layer_visible("result"):
            transparency = max(
                transparency, 0.72
            )  # a target mesh over the result stays see-through
        if layer.kind == "regions":
            self._style_lines(layer, role_shown)
        for k, ais in enumerate(layer.ais, start=1):
            shown = role_shown and not (len(layer.ais) > 1 and f"{role}#{k}" in self._hidden)
            if layer.kind in ("shape", "mesh", "bands", "regions"):
                ctx.SetTransparency(ais, transparency, False)
            if layer.kind == "shape":
                ctx.SetDisplayMode(ais, 0 if self._display_mode == "wireframe" else 1, False)
                ghost = role == "reference" and overlay
                editing = role == "result" and self.edit.active  # every edge shown while editing
                self._set_edges(ais, self._display_mode != "shaded" or ghost or editing, ctx)
            elif layer.kind == "mesh":
                self._set_mesh_edges(ais, self._mesh_edges or self._display_mode != "shaded", ctx)
            elif layer.kind in ("bands", "regions"):
                self._set_mesh_edges(ais, self._mesh_edges, ctx)
            if shown:
                ctx.Display(ais, False)
                if layer.kind != "shape":
                    ctx.Deactivate(ais)
            else:
                ctx.Erase(ais, False)

    def _style_lines(self, layer: Layer, role_shown: bool) -> None:
        """The edge overlays of the segmentation: created when first shown (the CAD face
        boundaries again when the result changed), displayed while switched on."""
        from OCC.Core.AIS import AIS_Shape

        ctx = self._display.Context
        result = self._layers.get("result")
        sources = dict(layer.data["lines"])
        sources["seg_cad"] = result.shape if result is not None else None
        for key, (_t, _tip, colour, width, _on) in SEG_LINES.items():
            src = sources.get(key)
            ais = layer.extra.get(key)
            if ais is not None and key == "seg_cad" and layer.data.get("cad_of") is not src:
                ctx.Remove(ais, False)
                ais = layer.extra.pop(key)
                ais = None
            want = role_shown and self._seg_lines[key] and src is not None
            if want and ais is None:
                shape = scene.shape_edges(src) if key == "seg_cad" else src
                ais = AIS_Shape(shape)
                ais.SetColor(scene.colour(colour))
                ais.SetWidth(width)
                layer.extra[key] = ais
                if key == "seg_cad":
                    layer.data["cad_of"] = src
            if ais is None:
                continue
            if want:
                ctx.Display(ais, False)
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

    # ------------------------------------------------------------------------------------ legend
    def legend_scale(self) -> ContourScale | None:
        """The scale the legend shows, only in contour mode: the result's contour when it is
        shown, else the value-coloured nodal points when they are shown; else none."""
        if not self._contour:
            return None
        if self.layer_visible("deviation"):
            return self._layers["deviation"].scale
        if self._points() is not None and self.layer_visible("deformed"):
            return self._points().scale
        return None

    def _view_height(self) -> int:
        return int(self.canvas.height() * self.canvas.devicePixelRatioF())

    def _update_legend(self) -> None:
        if self.legend is None:
            return
        scale = self.legend_scale()
        if scale is None:
            self.legend.hide()
        elif scale != self.legend.scale:
            self.legend.show(scale, self._view_height())

    def _relayout_legend(self) -> None:
        if self._ready and self.legend is not None and self.legend.shown:
            self.legend.dpr = float(self.canvas.devicePixelRatioF())
            self.legend.layout(self._view_height())
            self._render()

    # ------------------------------------------------------------------------------------ slots
    def set_layer_visible(self, role: str, on: bool) -> None:
        if role == "deviation":
            self._contour = bool(on)
            self._sync_actions()
            self._apply_all()
            return
        self.set_visible([role], on)

    def layer_visible(self, role: str) -> bool:
        if role == "deviation":
            return "deviation" in self._layers and self._contour and self.layer_visible("result")
        return role in self._layers and role not in self._hidden

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        action = self.actions.get(mode)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self._apply_all()

    @property
    def display_mode(self) -> str:
        return self._display_mode

    @property
    def contour(self) -> bool:
        return self._contour

    def set_glass(self, on: bool) -> None:
        self._glass = bool(on)
        if self.actions["transparency"].isChecked() != self._glass:
            self.actions["transparency"].setChecked(self._glass)
        self._apply_all()

    def set_overlay(self, on: bool) -> None:
        self._overlay = bool(on)
        if self._overlay:
            self._hidden -= {"reference", "result"}
        self._sync_actions()
        self._apply_all()
        self.visibilityChanged.emit()

    @property
    def overlay(self) -> bool:
        return self._overlay

    def set_mesh_edges(self, on: bool) -> None:
        self._mesh_edges = bool(on)
        self._sync_actions()
        self._apply_all()

    def fit_all(self) -> None:
        """Fit the visible objects in the view."""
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
    # -- repair workspace -------------------------------------------------------------------
    def start_edit(self, shape: Any) -> None:
        """Show ``shape`` as the result for editing (repair workspace, ``editview``)."""
        self.edit.start(shape)
        self.set_shape("result", shape, fit=False)
        self.set_visible(["result"], True)

    def stop_edit(self) -> None:
        if not self.edit.active:
            return
        self.edit.stop()
        if "result" in self._layers:
            self.clear_selection()
            self._after_change("result", fit=False)

    def _pick_mode(self) -> str:
        from PySide6.QtWidgets import QApplication

        mods = QApplication.keyboardModifiers()
        return "toggle" if mods & Qt.KeyboardModifier.ControlModifier else "replace"

    def _on_box(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if not (self.edit.active and self._ready):
            return
        self._display.SelectArea(x0, y0, x1, y1)
        mode = "add" if self._pick_mode() == "toggle" else "replace"
        self.edit.take(list(self._display.selected_shapes), mode)
        self._display.Context.ClearSelected(True)
        self.editSelectionChanged.emit(*self.edit.selection())

    def _on_click(self, x: int, y: int) -> None:
        d = self._display
        if self.retopo.active:  # the session picks on the mesh with the view ray
            try:
                ray = tuple(float(t) for t in d.View.ConvertWithProj(x, y))
            except (AttributeError, RuntimeError, TypeError):
                return
            self.retopoClicked.emit(ray, self._pick_mode())
            return
        if self.edit.active:
            d.Context.ClearSelected(False)
            d.MoveTo(x, y)
            d.Select(x, y)
            try:  # the view's line through the click: a point and the viewing direction
                ray = tuple(float(t) for t in d.View.ConvertWithProj(x, y))
            except (AttributeError, RuntimeError, TypeError):
                ray = None
            self.edit.take(list(d.selected_shapes), self._pick_mode(), ray=ray)
            d.Context.ClearSelected(True)
            self.editSelectionChanged.emit(*self.edit.selection())
            return
        d.Context.ClearSelected(False)
        d.MoveTo(x, y)
        d.Select(x, y)
        rows: list[tuple[str, str]] = []
        picked_id = ""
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
                    picked_id = role
                    if len(layer.bodies) > 1:
                        for k, body in enumerate(layer.bodies, start=1):
                            if scene.face_map(body).Contains(face):
                                picked_id = f"{role}#{k}"
                                break
                    rows = [
                        ("Object", ROLE_TITLES[role]),
                        *scene.face_info(layer.shape, face, index),
                    ]
                    break
            if rows:
                break
            layer = self._layers.get("segmentation")
            if layer is not None and layer.faces is not None:
                index = layer.faces.FindIndex(face)
                if index > 0:
                    picked_id = f"segmentation#{index}" if len(layer.bodies) > 1 else "segmentation"
                    rows = [("Object", ROLE_TITLES["segmentation"]),
                            *scene.region_rows(layer.data["rows"][index - 1])]  # fmt: skip
                    break
        self.objectPicked.emit(picked_id, rows)

    def clear_selection(self) -> None:
        if self._ready:
            self._display.Context.ClearSelected(True)
        self._selected = None


__all__ = [
    "OBJECT_ROLES",
    "ROLES",
    "ROLE_TITLES",
    "Layer",
    "ViewerPanel",
    "role_of",
    "viewer_available",
]
