# ruff: noqa: E501
"""Toolbar and tree icons drawn with QPainter (no image assets).

A few strokes on a 20 x 20 grid rendered at 3x for crisp high-DPI output, neutral ink with one
muted accent, three stroke weights and an explicit disabled variant of every icon. ``icon(name)``
returns a cached ``QIcon``; ``NAMES`` lists what exists.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)

from .theme import ICON_DISABLED_OPACITY

INK = "#3B4552"
ACCENT = "#2C5A85"
RED = "#C8463F"
GREEN = "#2E7D4F"
AMBER = "#D99A1E"
RAMP = ("#2B3FCF", "#2E8FE0", "#33C4D6", "#4FD08A", "#A5DB4A", "#F2E34A", "#F2A53A", "#E4452F")
_SIZE = 20
_SCALE = 3

Draw = Callable[[QPainter], None]
_DRAWERS: dict[str, Draw] = {}


def _stroke(width: float) -> float:
    if width > 2.0:
        return width
    if width < 1.05:
        return 1.0
    return 1.3 if width < 1.5 else 1.6


def _pen(color: str = INK, width: float = 1.4, dashed: bool = False) -> QPen:
    pen = QPen(QColor(color), _stroke(width))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if dashed:
        pen.setDashPattern([2.0, 1.6])
    return pen


def _render(draw: Draw, opacity: float = 1.0) -> QPixmap:
    pixmap = QPixmap(_SIZE * _SCALE, _SIZE * _SCALE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setOpacity(opacity)
    painter.scale(_SCALE, _SCALE)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    draw(painter)
    painter.end()
    pixmap.setDevicePixelRatio(_SCALE)
    return pixmap


def _poly(*points: tuple[float, float]) -> QPolygonF:
    return QPolygonF([QPointF(x, y) for x, y in points])


def _fill(colour: str, alpha: float = 1.0) -> QBrush:
    c = QColor(colour)
    c.setAlphaF(alpha)
    return QBrush(c)


def _ramp_brush(x0: float, y0: float, x1: float, y1: float) -> QBrush:
    gradient = QLinearGradient(QPointF(x0, y0), QPointF(x1, y1))
    last = len(RAMP) - 1
    for k, colour in enumerate(RAMP):
        gradient.setColorAt(k / last, QColor(colour))
    return QBrush(gradient)


def _register(name: str) -> Callable[[Draw], Draw]:
    def deco(fn: Draw) -> Draw:
        _DRAWERS[name] = fn
        return fn

    return deco


@cache
def icon(name: str) -> QIcon:
    """The cached icon ``name`` (normal and disabled pixmaps)."""
    draw = _DRAWERS[name]
    result = QIcon(_render(draw))
    result.addPixmap(_render(draw, ICON_DISABLED_OPACITY), QIcon.Mode.Disabled)
    return result


# ------------------------------------------------------------------------------------------ commands
@_register("new")
def _new(p: QPainter) -> None:
    page = QPainterPath(QPointF(5, 3))
    page.lineTo(12, 3)
    page.lineTo(15.5, 6.5)
    page.lineTo(15.5, 17)
    page.lineTo(5, 17)
    page.closeSubpath()
    p.setPen(_pen())
    p.drawPath(page)
    p.drawLine(QPointF(12, 3), QPointF(12, 6.5))
    p.drawLine(QPointF(12, 6.5), QPointF(15.5, 6.5))
    p.setPen(_pen(ACCENT, 1.5))
    p.drawLine(QPointF(10.2, 9.5), QPointF(10.2, 14.5))
    p.drawLine(QPointF(7.7, 12), QPointF(12.7, 12))


@_register("open")
def _open(p: QPainter) -> None:
    p.setPen(_pen())
    back = QPainterPath(QPointF(2.5, 15.5))
    back.lineTo(2.5, 5)
    back.lineTo(7.5, 5)
    back.lineTo(9, 7)
    back.lineTo(15, 7)
    back.lineTo(15, 9)
    p.drawPath(back)
    p.setBrush(_fill("#E6ECF3"))
    p.drawPolygon(_poly((2.5, 15.5), (5, 9), (18, 9), (15.5, 15.5)))


@_register("save")
def _save(p: QPainter) -> None:
    p.setPen(_pen())
    p.drawRoundedRect(QRectF(3.5, 3.5, 13, 13), 1.5, 1.5)
    p.drawRect(QRectF(6.5, 3.5, 7, 4.5))
    p.setPen(_pen(ACCENT, 1.3))
    p.drawRect(QRectF(6.5, 11, 7, 5.5))


@_register("add_cad")
def _add_cad(p: QPainter) -> None:
    _cube(p, 2.5, ACCENT)
    p.setPen(_pen(GREEN, 1.6))
    p.drawLine(QPointF(15.5, 2.5), QPointF(15.5, 7.5))
    p.drawLine(QPointF(13, 5), QPointF(18, 5))


@_register("add_mesh")
def _add_mesh(p: QPainter) -> None:
    _mesh_glyph(p)
    p.setPen(_pen(GREEN, 1.6))
    p.drawLine(QPointF(15.5, 2.5), QPointF(15.5, 7.5))
    p.drawLine(QPointF(13, 5), QPointF(18, 5))


@_register("add_nodal")
def _add_nodal(p: QPainter) -> None:
    _points_glyph(p)
    p.setPen(_pen(GREEN, 1.6))
    p.drawLine(QPointF(15.5, 2.5), QPointF(15.5, 7.5))
    p.drawLine(QPointF(13, 5), QPointF(18, 5))


@_register("run")
def _run(p: QPainter) -> None:
    p.setPen(_pen(GREEN, 1.2))
    p.setBrush(_fill("#3FA866"))
    p.drawPolygon(_poly((6, 3.5), (16, 10), (6, 16.5)))


@_register("cancel")
def _cancel(p: QPainter) -> None:
    p.setPen(_pen(RED, 1.2))
    p.setBrush(_fill("#D8625A"))
    p.drawRoundedRect(QRectF(4.5, 4.5, 11, 11), 1.5, 1.5)


@_register("export_step")
def _export_step(p: QPainter) -> None:
    _cube(p, 2.5, INK, scale=0.82)
    p.setPen(_pen(ACCENT, 1.6))
    p.drawLine(QPointF(11, 16.5), QPointF(18, 16.5))
    p.drawLine(QPointF(15.2, 14), QPointF(18, 16.5))
    p.drawLine(QPointF(15.2, 19), QPointF(18, 16.5))


@_register("export_nx")
def _export_nx(p: QPainter) -> None:
    p.setPen(_pen())
    p.drawRoundedRect(QRectF(2.5, 3.5, 15, 13), 1.5, 1.5)
    p.setPen(_pen(ACCENT, 1.8))
    p.drawLine(QPointF(6, 7), QPointF(6, 13))
    p.drawLine(QPointF(6, 7), QPointF(11, 13))
    p.drawLine(QPointF(11, 7), QPointF(11, 13))
    p.drawLine(QPointF(14, 7), QPointF(14, 13))


@_register("report")
def _report(p: QPainter) -> None:
    p.setPen(_pen())
    p.drawRoundedRect(QRectF(4.5, 2.5, 11, 15), 1.5, 1.5)
    p.setPen(_pen(ACCENT, 1.0))
    for y in (6.5, 9.5, 12.5):
        p.drawLine(QPointF(7, y), QPointF(13, y))


@_register("folder_open")
def _folder_open(p: QPainter) -> None:
    _open(p)


@_register("about")
def _about(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.4))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    p.drawLine(QPointF(10, 9), QPointF(10, 14))
    p.drawPoint(QPointF(10, 6.3))


# ------------------------------------------------------------------------------------------ viewport
_ISO = {
    "ft": (10, 11),
    "fb": (10, 17),
    "lt": (3, 7),
    "lb": (3, 13),
    "rt": (17, 7),
    "rb": (17, 13),
    "bt": (10, 3),
    "bb": (10, 9),
}
_FACES = {
    "top": ("bt", "lt", "ft", "rt"),
    "front": ("lt", "ft", "fb", "lb"),
    "right": ("ft", "rt", "rb", "fb"),
    "left": ("bt", "lt", "lb", "bb"),
    "back": ("bt", "rt", "rb", "bb"),
    "bottom": ("lb", "fb", "rb", "bb"),
}


def _iso_face(p: QPainter, face: str, colour: str, alpha: float) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_fill(colour, alpha))
    p.drawPolygon(_poly(*[_ISO[k] for k in _FACES[face]]))


def _iso_cube(p: QPainter, highlight: str | None) -> None:
    for face in ("top", "front", "right"):
        _iso_face(p, face, "#E6ECF3", 1.0)
    if highlight:
        _iso_face(p, highlight, ACCENT, 0.8 if highlight in ("top", "front", "right") else 0.5)
    p.setPen(_pen(INK, 1.2))
    for a, b in (("bt", "lt"), ("lt", "lb"), ("lb", "fb"), ("fb", "rb"), ("rb", "rt"), ("rt", "bt"),
                 ("lt", "ft"), ("ft", "rt"), ("ft", "fb")):  # fmt: skip
        p.drawLine(QPointF(*_ISO[a]), QPointF(*_ISO[b]))
    p.setPen(_pen(INK, 1.0, dashed=True))
    for a, b in (("bb", "bt"), ("bb", "lb"), ("bb", "rb")):
        p.drawLine(QPointF(*_ISO[a]), QPointF(*_ISO[b]))


def _register_view(name: str, face: str | None) -> None:
    _DRAWERS[name] = lambda p, f=face: _iso_cube(p, f)


for _name, _face in (("view_iso", None), ("view_top", "top"), ("view_front", "front"), ("view_right", "right"),
                     ("view_left", "left"), ("view_back", "back"), ("view_bottom", "bottom")):  # fmt: skip
    _register_view(_name, _face)


def _cube(p: QPainter, margin: float, colour: str, scale: float = 1.0) -> None:
    p.save()
    p.translate(margin * (1 - scale) * 2, margin * (1 - scale) * 2)
    p.scale(scale, scale)
    for face, alpha in (("top", 1.0), ("front", 1.0), ("right", 1.0)):
        _iso_face(p, face, "#E6ECF3", alpha)
    _iso_face(p, "top", colour, 0.35)
    p.setPen(_pen(colour, 1.3))
    for a, b in (("bt", "lt"), ("lt", "lb"), ("lb", "fb"), ("fb", "rb"), ("rb", "rt"), ("rt", "bt"),
                 ("lt", "ft"), ("ft", "rt"), ("ft", "fb")):  # fmt: skip
        p.drawLine(QPointF(*_ISO[a]), QPointF(*_ISO[b]))
    p.restore()


@_register("fit")
def _fit(p: QPainter) -> None:
    p.setPen(_pen())
    for (ax, ay), (dx, dy) in (
        ((3, 3), (1, 1)),
        ((17, 3), (-1, 1)),
        ((17, 17), (-1, -1)),
        ((3, 17), (1, -1)),
    ):
        p.drawLine(QPointF(ax, ay), QPointF(ax + 4 * dx, ay))
        p.drawLine(QPointF(ax, ay), QPointF(ax, ay + 4 * dy))
    p.setPen(_pen(ACCENT, 1.3))
    p.drawRect(QRectF(7, 7.5, 6, 5))


@_register("shaded")
def _shaded(p: QPainter) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_fill("#E6ECF3"))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    grad = QLinearGradient(QPointF(5, 5), QPointF(15, 15))
    grad.setColorAt(0.0, QColor(255, 255, 255, 0))
    grad.setColorAt(1.0, QColor(ACCENT))
    p.setBrush(QBrush(grad))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    p.setPen(_pen(INK, 1.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(10, 10), 7, 7)


def _sphere_grid(p: QPainter, colour: str) -> None:
    p.setPen(_pen(colour, 1.1))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    p.drawEllipse(QPointF(10, 10), 7, 2.8)
    p.drawEllipse(QPointF(10, 10), 2.8, 7)


@_register("wireframe")
def _wireframe(p: QPainter) -> None:
    _sphere_grid(p, INK)


@_register("shaded_edges")
def _shaded_edges(p: QPainter) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_fill("#CFDCEA"))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    _sphere_grid(p, ACCENT)


@_register("transparency")
def _transparency(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.2))
    p.setBrush(_fill(ACCENT, 0.18))
    p.drawRoundedRect(QRectF(3, 6, 10, 10), 1.5, 1.5)
    p.setBrush(_fill("#E0A030", 0.35))
    p.drawRoundedRect(QRectF(7, 3, 10, 10), 1.5, 1.5)


def _tri_glyph(p: QPainter, colour: str, dashed: bool = False, filled: bool = True) -> None:
    p.setPen(_pen(colour, 1.4, dashed))
    p.setBrush(_fill(colour, 0.16) if filled else Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(QRectF(3.5, 3.5, 13, 13), 2.5, 2.5)


@_register("show_reference")
def _show_reference(p: QPainter) -> None:
    _cube(p, 2.5, "#6E86A3")
    p.setPen(_pen("#6E86A3", 1.2))


@_register("show_deformed")
def _show_deformed(p: QPainter) -> None:
    _mesh_glyph(p, "#C28A22")


@_register("show_result")
def _show_result(p: QPainter) -> None:
    _cube(p, 2.5, GREEN)


@_register("overlay")
def _overlay(p: QPainter) -> None:
    p.setPen(_pen("#6E86A3", 1.3))
    p.setBrush(_fill("#6E86A3", 0.25))
    p.drawRoundedRect(QRectF(2.5, 4.5, 10, 10), 2, 2)
    p.setPen(_pen(GREEN, 1.3))
    p.setBrush(_fill(GREEN, 0.25))
    p.drawEllipse(QPointF(12.2, 11.2), 5.2, 5.2)


def _mesh_glyph(p: QPainter, colour: str = INK) -> None:
    p.setPen(_pen(colour, 1.1))
    p.drawRoundedRect(QRectF(3, 3, 14, 14), 1.5, 1.5)
    for t in (7.7, 12.3):
        p.drawLine(QPointF(t, 3), QPointF(t, 17))
        p.drawLine(QPointF(3, t), QPointF(17, t))
    p.drawLine(QPointF(3, 17), QPointF(17, 3))


def _points_glyph(p: QPainter) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    for k, (x, y) in enumerate([(4, 14), (8, 8), (12, 13), (15, 6), (6, 4), (14, 16), (10, 11)]):
        p.setBrush(_fill(RAMP[(k * 2) % len(RAMP)]))
        p.drawEllipse(QPointF(x, y), 1.9, 1.9)


@_register("mesh_edges")
def _mesh_edges(p: QPainter) -> None:
    _mesh_glyph(p, ACCENT)


@_register("deviation")
def _deviation(p: QPainter) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_ramp_brush(3, 17, 3, 3))
    p.drawRect(QRectF(3, 3, 6, 14))
    p.setPen(_pen(INK, 1.0))
    for y in (3.5, 8.2, 12.8, 16.5):
        p.drawLine(QPointF(11, y), QPointF(17, y))


@_register("segmentation")
def _segmentation(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.0))
    for colour, pts in (("#E4452F", [(3, 3), (10, 3), (9, 9), (3, 10)]),
                        ("#2E8FE0", [(10, 3), (17, 3), (17, 11), (9, 9)]),
                        ("#4FD08A", [(3, 10), (9, 9), (11, 17), (3, 17)]),
                        ("#F2A53A", [(9, 9), (17, 11), (17, 17), (11, 17)])):  # fmt: skip
        p.setBrush(_fill(colour, 0.85))
        p.drawPolygon(_poly(*pts))


@_register("seg_sharp")
def _seg_sharp(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.0))
    p.drawPolyline(_poly((3, 16), (10, 4), (17, 16)))
    p.setPen(_pen(RED, 2.2))
    p.drawPoint(QPointF(10, 4))
    p.drawLine(QPointF(10, 4), QPointF(10, 17))


@_register("seg_boundary")
def _seg_boundary(p: QPainter) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_fill("#2E8FE0", 0.55))
    p.drawRect(QRectF(3, 3, 7, 14))
    p.setBrush(_fill("#4FD08A", 0.55))
    p.drawRect(QRectF(10, 3, 7, 14))
    p.setPen(_pen(INK, 2.0))
    p.drawLine(QPointF(10, 3), QPointF(10, 17))


@_register("seg_cad")
def _seg_cad(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.6))
    p.drawRoundedRect(QRectF(3, 4, 14, 12), 2.0, 2.0)
    p.drawLine(QPointF(10, 4), QPointF(10, 16))
    p.setPen(_pen(ACCENT, 1.0, dashed=True))
    p.drawLine(QPointF(3, 10), QPointF(17, 10))


@_register("screenshot")
def _screenshot(p: QPainter) -> None:
    p.setPen(_pen())
    p.drawRoundedRect(QRectF(2.5, 6, 15, 10), 1.5, 1.5)
    p.drawLine(QPointF(7, 6), QPointF(8.2, 4))
    p.drawLine(QPointF(8.2, 4), QPointF(11.8, 4))
    p.drawLine(QPointF(11.8, 4), QPointF(13, 6))
    p.drawEllipse(QPointF(10, 11), 2.8, 2.8)


@_register("select")
def _select(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.2))
    p.setBrush(_fill(INK, 0.9))
    p.drawPolygon(
        _poly((5, 3), (5, 15), (8.2, 12), (10.8, 17.5), (13, 16.4), (10.5, 11), (14.5, 11))
    )


# ------------------------------------------------------------------------------------------ tree
@_register("t_project")
def _t_project(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.3))
    p.setBrush(_fill("#DCE7F2"))
    p.drawRoundedRect(QRectF(3, 3, 14, 14), 2, 2)
    p.drawLine(QPointF(3, 8), QPointF(17, 8))


@_register("t_inputs")
def _t_inputs(p: QPainter) -> None:
    p.setPen(_pen())
    p.setBrush(_fill("#E6ECF3"))
    p.drawPolygon(_poly((2.5, 15.5), (2.5, 5), (7.5, 5), (9, 7), (16, 7), (16, 15.5)))
    p.setPen(_pen(ACCENT, 1.5))
    p.drawLine(QPointF(8, 11), QPointF(14, 11))
    p.drawLine(QPointF(12, 9), QPointF(14, 11))
    p.drawLine(QPointF(12, 13), QPointF(14, 11))


@_register("t_results")
def _t_results(p: QPainter) -> None:
    p.setPen(_pen())
    p.setBrush(_fill("#E6ECF3"))
    p.drawPolygon(_poly((2.5, 15.5), (2.5, 5), (7.5, 5), (9, 7), (16, 7), (16, 15.5)))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_ramp_brush(5, 14, 14, 14))
    p.drawRect(QRectF(5, 10, 9, 3.5))


@_register("t_cad")
def _t_cad(p: QPainter) -> None:
    _cube(p, 2.5, ACCENT)


@_register("t_mesh")
def _t_mesh(p: QPainter) -> None:
    _mesh_glyph(p, "#C28A22")


@_register("t_nodal")
def _t_nodal(p: QPainter) -> None:
    _points_glyph(p)


@_register("t_mode")
def _t_mode(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.3))
    p.drawEllipse(QPointF(10, 10), 6.5, 6.5)
    p.setPen(_pen(INK, 1.2))
    p.drawLine(QPointF(10, 10), QPointF(10, 5.5))
    p.drawLine(QPointF(10, 10), QPointF(13.5, 12))


@_register("t_settings")
def _t_settings(p: QPainter) -> None:
    p.setPen(_pen())
    for y, x in ((5.5, 7), (10, 13), (14.5, 8.5)):
        p.drawLine(QPointF(3, y), QPointF(17, y))
        p.setBrush(_fill("#FFFFFF"))
        p.setPen(_pen(ACCENT, 1.3))
        p.drawEllipse(QPointF(x, y), 2.0, 2.0)
        p.setPen(_pen())


def _status_badge(colour: str) -> Draw:
    def draw(p: QPainter) -> None:
        p.setPen(_pen())
        p.setBrush(_fill("#E6ECF3"))
        p.drawRoundedRect(QRectF(3, 3, 12, 12), 2, 2)
        p.setPen(QPen(QColor("#FFFFFF"), 1.0))
        p.setBrush(_fill(colour))
        p.drawEllipse(QPointF(14.5, 14.5), 3.4, 3.4)

    return draw


for _status, _colour in (("success", GREEN), ("failed", RED), ("cancelled", AMBER), ("running", ACCENT),
                         ("inconclusive", AMBER), ("idle", "#8D97A3"),
                         ("success_with_warnings", AMBER)):  # fmt: skip
    _DRAWERS[f"t_run_{_status}"] = _status_badge(_colour)


@_register("t_solid")
def _t_solid(p: QPainter) -> None:
    _cube(p, 2.5, GREEN)


@_register("t_report")
def _t_report(p: QPainter) -> None:
    _report(p)


@_register("t_issue")
def _t_issue(p: QPainter) -> None:
    p.setPen(_pen(AMBER, 1.4))
    p.setBrush(_fill("#FFF2CC"))
    p.drawPolygon(_poly((10, 3.5), (17, 16), (3, 16)))
    p.setPen(_pen(INK, 1.4))
    p.drawLine(QPointF(10, 8), QPointF(10, 12))
    p.drawPoint(QPointF(10, 14.2))


@_register("t_info")
def _t_info(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.3))
    p.setBrush(_fill("#DCE7F2"))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    p.setPen(_pen(ACCENT, 1.5))
    p.drawLine(QPointF(10, 9), QPointF(10, 14))
    p.drawPoint(QPointF(10, 6.4))


@_register("t_error")
def _t_error(p: QPainter) -> None:
    p.setPen(_pen(RED, 1.3))
    p.setBrush(_fill("#FDEEEE"))
    p.drawEllipse(QPointF(10, 10), 7, 7)
    p.setPen(_pen(RED, 1.6))
    p.drawLine(QPointF(7.3, 7.3), QPointF(12.7, 12.7))
    p.drawLine(QPointF(12.7, 7.3), QPointF(7.3, 12.7))


@_register("t_face")
def _t_face(p: QPainter) -> None:
    p.setPen(_pen(RED, 1.2))
    p.setBrush(_fill("#D9531E", 0.45))
    p.drawPolygon(_poly((3, 12), (8, 5), (17, 5), (12, 12)))


def _eye(p: QPainter, colour: str = INK) -> None:
    p.setPen(_pen(colour, 1.3))
    path = QPainterPath(QPointF(2.5, 10))
    path.quadTo(QPointF(10, 2.5), QPointF(17.5, 10))
    path.quadTo(QPointF(10, 17.5), QPointF(2.5, 10))
    p.drawPath(path)
    p.setBrush(_fill(colour))
    p.drawEllipse(QPointF(10, 10), 2.4, 2.4)
    p.setBrush(Qt.BrushStyle.NoBrush)


@_register("show")
def _show(p: QPainter) -> None:
    _eye(p)


@_register("hide")
def _hide(p: QPainter) -> None:
    _eye(p, "#8A95A3")
    p.setPen(_pen(RED, 1.6))
    p.drawLine(QPointF(4, 16), QPointF(16, 4))


@_register("show_only")
def _show_only(p: QPainter) -> None:
    _eye(p, ACCENT)
    p.setPen(_pen(INK, 1.1))
    p.drawRect(QRectF(1.5, 1.5, 17, 17))


@_register("export_brep")
def _export_brep(p: QPainter) -> None:
    _cube(p, 2.5, INK, scale=0.82)
    p.setPen(_pen(GREEN, 1.6))
    p.drawLine(QPointF(11, 16.5), QPointF(18, 16.5))
    p.drawLine(QPointF(15.2, 14), QPointF(18, 16.5))
    p.drawLine(QPointF(15.2, 19), QPointF(18, 16.5))


@_register("export")
def _export(p: QPainter) -> None:
    p.setPen(_pen())
    p.drawRoundedRect(QRectF(2.5, 6.5, 11, 11), 1.5, 1.5)
    p.setPen(_pen(ACCENT, 1.6))
    p.drawLine(QPointF(8, 12), QPointF(17.5, 2.5))
    p.drawLine(QPointF(12, 2.5), QPointF(17.5, 2.5))
    p.drawLine(QPointF(17.5, 2.5), QPointF(17.5, 8))


@cache
def hidden(name: str) -> QIcon:
    """The icon ``name`` faded, with a small struck-through eye: an object hidden in the view."""
    base = _DRAWERS[name]

    def draw(p: QPainter) -> None:
        p.save()
        p.setOpacity(0.35)
        base(p)
        p.restore()
        p.save()
        p.translate(9.5, 9.5)
        p.scale(0.52, 0.52)
        p.setBrush(_fill("#FFFFFF", 0.9))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(10, 10), 9.5, 9.5)
        _eye(p, "#5C6773")
        p.setPen(_pen(RED, 2.4))
        p.drawLine(QPointF(4, 16), QPointF(16, 4))
        p.restore()

    result = QIcon(_render(draw))
    result.addPixmap(_render(draw, ICON_DISABLED_OPACITY), QIcon.Mode.Disabled)
    return result



# ------------------------------------------------------------------------- repair workspace (31)
@_register("repair")
def _repair(p: QPainter) -> None:  # a wrench over a face
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawPolygon(_poly((2.5, 15), (6.5, 9), (16, 9), (12, 15)))
    p.setPen(_pen(INK, 2.2))
    p.drawLine(QPointF(6, 13), QPointF(13.5, 5.5))
    p.setPen(_pen(INK, 1.3))
    p.drawArc(QRectF(12, 2, 6, 6), 200 * 16, 250 * 16)


@_register("retopo")
def _retopo(p: QPainter) -> None:  # a mesh patch with a curve drawn across it
    p.setPen(_pen(INK, 1.0))
    p.setBrush(_fill("#E3EEDC"))
    p.drawPolygon(_poly((2.5, 14.5), (5, 4), (15.5, 3.5), (15, 14)))
    p.setPen(_pen(INK, 0.6))
    for a, b in (((5, 4), (8.7, 14.3)), ((10, 3.7), (12, 14.1)), ((2.5, 14.5), (15.5, 3.5))):
        p.drawLine(QPointF(*a), QPointF(*b))
    p.setPen(_pen(ACCENT, 1.8))
    path = QPainterPath(QPointF(3.6, 9.5))
    path.cubicTo(QPointF(7, 6), QPointF(11, 12), QPointF(15.2, 8.5))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)


@_register("merge_faces")
def _merge_faces(p: QPainter) -> None:  # three patches become one
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#2E9E6B", 0.35))
    p.drawPolygon(_poly((2.5, 15.5), (6, 4.5), (17.5, 4.5), (14, 15.5)))
    p.setPen(_pen(INK, 1.0, dashed=True))
    p.drawLine(QPointF(9.8, 4.5), QPointF(7.2, 15.5))
    p.drawLine(QPointF(4.3, 10), QPointF(15.8, 10))


@_register("remove_edges")
def _remove_edges(p: QPainter) -> None:  # a polyline smoothed into one curve
    p.setPen(_pen(INK, 1.0, dashed=True))
    p.drawPolyline(_poly((2.5, 14), (6, 8), (10, 6), (14, 8), (17.5, 14)))
    p.setPen(_pen(ACCENT, 1.8))
    path = QPainterPath(QPointF(2.5, 15.5))
    path.quadTo(QPointF(10, 1.5), QPointF(17.5, 15.5))
    p.drawPath(path)


@_register("small_faces")
def _small_faces(p: QPainter) -> None:  # a sliver between two faces
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawRect(QRectF(2.5, 4, 6.5, 12))
    p.drawRect(QRectF(11, 4, 6.5, 12))
    p.setPen(_pen(RED, 1.2))
    p.setBrush(_fill(RED, 0.6))
    p.drawRect(QRectF(9, 4, 2, 12))


@_register("delete_face")
def _delete_face(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawPolygon(_poly((2.5, 15), (6.5, 6), (16, 6), (12, 15)))
    p.setPen(_pen(RED, 1.8))
    p.drawLine(QPointF(6.5, 8), QPointF(12.5, 14))
    p.drawLine(QPointF(12.5, 8), QPointF(6.5, 14))


@_register("stitch")
def _stitch(p: QPainter) -> None:  # two faces sewn along a seam
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawRect(QRectF(2.5, 4, 7, 12))
    p.drawRect(QRectF(10.5, 4, 7, 12))
    p.setPen(_pen(INK, 1.2))
    for y in (6, 10, 14):
        p.drawLine(QPointF(8, y - 1.2), QPointF(12, y + 1.2))


@_register("simplify")
def _simplify(p: QPainter) -> None:  # a wobbly freeform patch becomes a clean cylinder
    p.setPen(_pen(INK, 1.0, dashed=True))
    path = QPainterPath(QPointF(2.5, 6))
    path.cubicTo(QPointF(5, 2.5), QPointF(7, 9), QPointF(9.5, 6))
    p.drawPath(path)
    p.setPen(_pen(ACCENT, 1.3))
    p.setBrush(_fill("#DCE7F2"))
    p.drawRect(QRectF(5.5, 8, 9, 8))
    p.drawEllipse(QRectF(5.5, 6.5, 9, 3))
    p.drawLine(QPointF(10.5, 4), QPointF(14.5, 4))
    p.drawLine(QPointF(12.8, 2.5), QPointF(14.5, 4))


@_register("fair")
def _fair(p: QPainter) -> None:  # a wavy curve over its smooth fairing
    p.setPen(_pen(INK, 1.0, dashed=True))
    path = QPainterPath(QPointF(2, 10))
    path.cubicTo(QPointF(5, 3), QPointF(7, 15), QPointF(10, 8))
    path.cubicTo(QPointF(12, 4), QPointF(14, 12), QPointF(16, 9))
    p.drawPath(path)
    p.setPen(_pen(ACCENT, 1.4))
    smooth = QPainterPath(QPointF(2, 12))
    smooth.cubicTo(QPointF(7, 8.5), QPointF(11, 8.5), QPointF(16, 11))
    p.drawPath(smooth)


@_register("untrim")
def _untrim(p: QPainter) -> None:  # a trimmed patch (dashed) rebuilt on its own outline
    p.setPen(_pen(INK, 1.0, dashed=True))
    p.drawRect(QRectF(2.5, 2.5, 13, 13))
    p.setPen(_pen(ACCENT, 1.3))
    p.setBrush(_fill("#DCE7F2"))
    outline = QPainterPath(QPointF(4, 6))
    outline.cubicTo(QPointF(8, 3.5), QPointF(11, 4.5), QPointF(14, 5))
    outline.lineTo(QPointF(13, 14))
    outline.cubicTo(QPointF(10, 12.5), QPointF(7, 14.5), QPointF(5, 13))
    outline.closeSubpath()
    p.drawPath(outline)


@_register("inexact_edges")
def _inexact_edges(p: QPainter) -> None:  # a fuzzy edge drawn tight again
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawPolygon(_poly((2.5, 15.5), (2.5, 4.5), (9.5, 4.5), (9.5, 15.5)))
    p.drawPolygon(_poly((10.5, 15.5), (10.5, 4.5), (17.5, 4.5), (17.5, 15.5)))
    p.setPen(_pen(AMBER, 3.2))
    p.drawLine(QPointF(10, 4.5), QPointF(10, 9))
    p.setPen(_pen(GREEN, 1.4))
    p.drawLine(QPointF(10, 10), QPointF(10, 15.5))


@_register("short_edges")
def _short_edges(p: QPainter) -> None:  # a tiny edge in a boundary merged away
    p.setPen(_pen(ACCENT, 1.5))
    p.drawPolyline(_poly((2.5, 15), (8.8, 8.8), (11.2, 8.8), (17.5, 2.5)))
    p.setPen(_pen(RED, 1.8))
    p.drawLine(QPointF(8.8, 8.8), QPointF(11.2, 8.8))
    p.setBrush(_fill(RED))
    for x in (8.8, 11.2):
        p.drawEllipse(QPointF(x, 8.8), 1.1, 1.1)


@_register("fill")
def _fill_hole(p: QPainter) -> None:  # a hole closed by a new face
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawPolygon(_poly((2.5, 15.5), (6.5, 4.5), (17.5, 4.5), (13.5, 15.5)))
    p.setPen(_pen(GREEN, 1.2))
    p.setBrush(_fill(GREEN, 0.45))
    p.drawEllipse(QRectF(7, 7.5, 6.5, 5))


@_register("split_face")
def _split_face(p: QPainter) -> None:
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill("#DCE7F2"))
    p.drawPolygon(_poly((2.5, 15), (6.5, 5), (17.5, 5), (13.5, 15)))
    p.setPen(_pen(RED, 1.6))
    p.drawLine(QPointF(11.5, 2.5), QPointF(8.5, 17.5))


@_register("check")
def _check(p: QPainter) -> None:
    p.setPen(_pen(GREEN, 2.0))
    p.drawPolyline(_poly((3.5, 10.5), (8, 15), (16.5, 4.5)))


@_register("undo")
def _undo(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.5))
    path = QPainterPath(QPointF(5, 8))
    path.quadTo(QPointF(16, 4), QPointF(15, 15))
    p.drawPath(path)
    p.drawPolyline(_poly((8, 4), (4.5, 8), (8.5, 11)))


@_register("redo")
def _redo(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.5))
    path = QPainterPath(QPointF(15, 8))
    path.quadTo(QPointF(4, 4), QPointF(5, 15))
    p.drawPath(path)
    p.drawPolyline(_poly((12, 4), (15.5, 8), (11.5, 11)))


@_register("tangent")
def _tangent(p: QPainter) -> None:  # a face spreading to its smooth neighbours
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill(ACCENT, 0.25))
    path = QPainterPath(QPointF(2.5, 15))
    path.quadTo(QPointF(10, 2), QPointF(17.5, 15))
    p.drawPath(path)
    p.setBrush(_fill("#D9531E", 0.7))
    p.drawEllipse(QPointF(10, 10.5), 2.2, 2.2)


@_register("box_select")
def _box_select(p: QPainter) -> None:
    p.setPen(_pen(INK, 1.1, dashed=True))
    p.drawRect(QRectF(2.5, 3.5, 15, 12))
    p.setPen(_pen(ACCENT, 1.2))
    p.setBrush(_fill(ACCENT, 0.3))
    p.drawRect(QRectF(6, 7, 5, 5))

def application_icon() -> QIcon:
    """The window icon: the cube over a contour ramp."""

    def draw(p: QPainter) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_ramp_brush(2, 18, 18, 2))
        p.drawRoundedRect(QRectF(1.5, 1.5, 17, 17), 3.5, 3.5)
        p.setBrush(_fill("#FFFFFF", 0.92))
        for face in ("top", "front", "right"):
            p.drawPolygon(_poly(*[_ISO[k] for k in _FACES[face]]))
        p.setPen(_pen(INK, 1.1))
        for a, b in (("lt", "ft"), ("ft", "rt"), ("ft", "fb")):
            p.drawLine(QPointF(*_ISO[a]), QPointF(*_ISO[b]))

    return QIcon(_render(draw))


NAMES = tuple(sorted(_DRAWERS))
