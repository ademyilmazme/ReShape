# ruff: noqa: E501
"""Design tokens, Qt palette and application style sheet of the ReShape interface.

Compact engineering-application density (22 px rows and controls, a 26 px icon toolbar with 16 px icons, 1 px
borders, nearly square corners), one restrained accent for focus and selection, the Fusion base style under one
application style sheet, SVG glyphs for arrows and check marks (crisp at any DPI). The look follows the family of
the author's other desktop engineering tools; this module is self-contained.

All lengths are Qt logical pixels; Qt scales them by the device pixel ratio. ``configure_high_dpi`` must run before
the ``QApplication`` exists; ``apply_application_theme`` is idempotent (the main window calls it, so tests and the
application share the look).
"""

from __future__ import annotations

import hashlib
import html
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPalette
from PySide6.QtWidgets import QAbstractItemView, QApplication, QMenu, QToolTip, QWidget

# ------------------------------------------------------------------------------------------------- metrics
CONTROL_HEIGHT = 22
COMPACT_CONTROL_HEIGHT = 20
ROW_HEIGHT = 22
HEADER_HEIGHT = 22
TOOLBAR_BUTTON_SIZE = 26
TOOLBAR_ICON_SIZE = 16
SMALL_BUTTON_SIZE = 22
SMALL_ICON_SIZE = 16
TREE_ICON_SIZE = 16
TREE_INDENT = 16
SCROLLBAR_WIDTH = 10
SPLITTER_WIDTH = 4
INDICATOR_SIZE = 13
DROPDOWN_WIDTH = 16
SPIN_BUTTON_WIDTH = 14
BORDER_WIDTH = 1
BORDER_RADIUS = 2
SPACING_SM = 4
CONTROL_PADDING_H = 5
CELL_PADDING_H = 6
PROPERTY_LABEL_WIDTH = 150
TOOLTIP_MAX_WIDTH = 420
ICON_DISABLED_OPACITY = 0.38

FONT_FAMILIES = ("Segoe UI", "Selawik", "Noto Sans", "DejaVu Sans", "Liberation Sans", "Arial")
FONT_SIZE_NORMAL = 9.0  # pt
FONT_SIZE_SMALL = 8.0
FONT_SIZE_TITLE = 10.0
FONT_WEIGHT_NORMAL = 400
FONT_WEIGHT_HEADER = 600  # semibold: category and column headers


# ------------------------------------------------------------------------------------------------- colours
@dataclass(frozen=True, slots=True)
class ThemeColors:
    background: str = "#EEF0F3"  # window background, splitter gutters
    panel: str = "#FFFFFF"  # trees, tables, property grid
    panel_alt: str = "#F7F8FA"  # toolbars, status bar, section headers
    control: str = "#FFFFFF"
    control_readonly: str = "#F4F5F7"
    border: str = "#C3CAD3"
    border_subtle: str = "#E2E6EB"
    border_hover: str = "#97A3B1"
    focus: str = "#2C5A85"  # the one accent
    focus_soft: str = "#7FA2C4"
    selection: str = "#D5E3F1"
    selection_inactive: str = "#E2E9F1"
    selection_border: str = "#A9C2DB"
    selection_text: str = "#16212D"
    hover: str = "#EDF1F6"
    pressed: str = "#E1E7EE"
    checked: str = "#DCE7F2"
    disabled: str = "#8D97A3"
    disabled_border: str = "#D6DBE1"
    header: str = "#EEF1F5"
    header_text: str = "#2A3644"
    text: str = "#1D2733"
    text_secondary: str = "#4B5767"
    text_muted: str = "#7A8594"
    indicator: str = "#2C5A85"
    tooltip_bg: str = "#FFFFFF"
    tooltip_border: str = "#B8C1CC"
    warning_text: str = "#8A5300"
    warning_mark: str = "#D99A1E"
    warning_bg: str = "#FFF6E5"
    error_text: str = "#9B1C1C"
    error_mark: str = "#C8463F"
    error_bg: str = "#FDEEEE"
    alt_row: str = "#F8F9FB"
    grid: str = "#E7EAEE"
    arrow: str = "#4B5767"


@dataclass(frozen=True, slots=True)
class ViewportColors:
    """Colours of the 3D viewport (hex)."""

    background_top: str = "#F7F8FA"
    background_bottom: str = "#CDD5E0"
    reference: str = "#8FA4BD"  # the reference CAD
    deformed: str = "#E0A030"  # the deformed target mesh / nodal points
    result: str = "#2E8B6E"  # the reconstructed result
    edge: str = "#26303C"  # B-Rep edges
    mesh_edge: str = "#6F7F92"  # triangle edges
    selection: str = "#D9531E"  # a picked face
    legend_text: str = "#1D2733"
    banner_text: str = "#6B3A00"
    banner_fill: str = "#FFF2CC"


COLORS = ThemeColors()
VIEWPORT = ViewportColors()
STATUS_COLOURS = {
    "success": "#2E7D4F",
    "failed": "#C62828",
    "cancelled": "#B26A00",
    "inconclusive": "#B26A00",
    "success_with_warnings": "#B26A00",
    "running": "#2C5A85",
    "idle": "#7A8594",
}


def rgb(hex_color: str) -> tuple[float, float, float]:
    """'#RRGGBB' -> (r, g, b) floats in [0, 1]."""
    h = hex_color.lstrip("#")
    return int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0


# ------------------------------------------------------------------------------------------------- glyphs
def _svg_assets() -> dict[str, str]:
    c = COLORS

    def chevron(points: str, color: str, width: float = 1.4, box: int = 10) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{box}" height="{box}" viewBox="0 0 {box} {box}">'
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>'
        )

    def check(color: str) -> str:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
            f'<polyline points="2.4,6.3 5,8.8 9.8,3.4" fill="none" stroke="{color}" stroke-width="1.7" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>'
        )

    def dot(color: str) -> str:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
            f'<circle cx="6" cy="6" r="2.6" fill="{color}"/></svg>'
        )

    return {
        "arrow_down": chevron("2,3.6 5,6.6 8,3.6", c.arrow),
        "arrow_down_disabled": chevron("2,3.6 5,6.6 8,3.6", c.disabled_border),
        "arrow_down_small": chevron("1.5,2.5 4,5 6.5,2.5", c.arrow, 1.2, 8),
        "arrow_up": chevron("2,6.4 5,3.4 8,6.4", c.arrow),
        "arrow_up_disabled": chevron("2,6.4 5,3.4 8,6.4", c.disabled_border),
        "arrow_right": chevron("3.6,2 6.6,5 3.6,8", c.arrow),
        "branch_closed": chevron("3.8,2.2 6.6,5 3.8,7.8", c.text_muted, 1.3),
        "branch_open": chevron("2.2,3.8 5,6.6 7.8,3.8", c.text_secondary, 1.3),
        "check": check(c.indicator),
        "check_disabled": check(c.disabled),
        "radio_dot": dot(c.indicator),
    }


def asset_dir() -> Path:
    """The folder of the style's SVG glyphs, written once per glyph set."""
    assets = _svg_assets()
    digest = hashlib.sha1("".join(assets[k] for k in sorted(assets)).encode()).hexdigest()[:10]
    folder = Path(tempfile.gettempdir()) / f"reshape-theme-{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in assets.items():
        path = folder / f"{name}.svg"
        if not path.exists():
            path.write_text(text, encoding="utf-8")
    return folder


def _url(folder: Path, name: str) -> str:
    return f"url({(folder / f'{name}.svg').as_posix()})"


# ------------------------------------------------------------------------------------------------- style sheet
def application_stylesheet() -> str:
    """The application's style sheet: every widget family, then the panels scoped by object name."""
    a, c = asset_dir(), COLORS
    h = CONTROL_HEIGHT - 2 * BORDER_WIDTH
    return f"""
QWidget {{ color: {c.text}; }}
QMainWindow, QDialog {{ background: {c.background}; }}
QToolTip {{ background: {c.tooltip_bg}; color: {c.text}; border: 1px solid {c.tooltip_border}; padding: 3px 5px;
    font-size: {FONT_SIZE_SMALL}pt; }}
QLabel {{ background: transparent; }}
QLabel:disabled {{ color: {c.disabled}; }}

QComboBox, QLineEdit, QAbstractSpinBox {{ background: {c.control}; color: {c.text};
    border: 1px solid {c.border}; border-radius: {BORDER_RADIUS}px; min-height: {h}px; max-height: {h}px;
    padding: 0px {CONTROL_PADDING_H}px; selection-background-color: {c.selection};
    selection-color: {c.selection_text}; }}
QComboBox:hover, QLineEdit:hover, QAbstractSpinBox:hover {{ border-color: {c.border_hover}; }}
QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:on {{ border-color: {c.focus}; }}
QComboBox:disabled, QLineEdit:disabled, QAbstractSpinBox:disabled {{ background: {c.control_readonly};
    color: {c.disabled}; border-color: {c.disabled_border}; }}
QComboBox {{ padding-right: {DROPDOWN_WIDTH + 2}px; combobox-popup: 0; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: {DROPDOWN_WIDTH}px;
    border: none; background: transparent; }}
QComboBox::down-arrow {{ image: {_url(a, "arrow_down")}; width: 10px; height: 10px; }}
QComboBox::down-arrow:disabled {{ image: {_url(a, "arrow_down_disabled")}; }}
QComboBox QAbstractItemView {{ background: {c.panel}; border: 1px solid {c.border}; outline: 0;
    selection-background-color: {c.selection}; selection-color: {c.selection_text}; padding: 1px 0px; }}
QComboBox QAbstractItemView::item {{ min-height: {ROW_HEIGHT - 2}px; padding: 0px {CONTROL_PADDING_H + 1}px; }}
QAbstractSpinBox {{ padding-right: {SPIN_BUTTON_WIDTH + 2}px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border;
    width: {SPIN_BUTTON_WIDTH}px; border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; margin-top: 1px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; margin-bottom: 1px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {c.hover}; }}
QAbstractSpinBox::up-arrow {{ image: {_url(a, "arrow_up")}; width: 8px; height: 8px; }}
QAbstractSpinBox::down-arrow {{ image: {_url(a, "arrow_down")}; width: 8px; height: 8px; }}

QCheckBox, QRadioButton {{ spacing: {SPACING_SM + 2}px; min-height: {ROW_HEIGHT - 4}px; }}
QCheckBox::indicator, QRadioButton::indicator, QAbstractItemView::indicator {{ width: {INDICATOR_SIZE}px;
    height: {INDICATOR_SIZE}px; }}
QCheckBox::indicator, QAbstractItemView::indicator {{ border: 1px solid {c.border}; border-radius: {BORDER_RADIUS}px;
    background: {c.control}; }}
QCheckBox::indicator:hover {{ border-color: {c.border_hover}; }}
QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{ border-color: {c.focus_soft};
    image: {_url(a, "check")}; }}
QCheckBox::indicator:checked:disabled {{ image: {_url(a, "check_disabled")}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {c.disabled}; }}
QCheckBox::indicator:disabled {{ background: {c.control_readonly}; border-color: {c.disabled_border}; }}
QRadioButton::indicator {{ border: 1px solid {c.border}; border-radius: 7px; background: {c.control}; }}
QRadioButton::indicator:checked {{ border-color: {c.focus_soft}; image: {_url(a, "radio_dot")}; }}

QPushButton {{ background: {c.control}; border: 1px solid {c.border}; border-radius: {BORDER_RADIUS}px;
    min-height: {h}px; max-height: {h}px; padding: 0px 12px; min-width: 52px; }}
QPushButton:hover {{ border-color: {c.border_hover}; background: #F7F9FB; }}
QPushButton:pressed {{ background: {c.pressed}; }}
QPushButton:default {{ background: {c.focus}; color: #FFFFFF; border-color: #244A6E;
    font-weight: {FONT_WEIGHT_HEADER}; }}
QPushButton:default:hover {{ background: #33689A; }}
QPushButton:disabled {{ background: {c.control_readonly}; color: {c.disabled}; border-color: {c.disabled_border}; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: {BORDER_RADIUS}px;
    padding: 2px; }}
QToolButton:hover {{ background: {c.hover}; border-color: {c.border_subtle}; }}
QToolButton:pressed {{ background: {c.pressed}; }}
QToolButton:checked {{ background: {c.checked}; border-color: {c.selection_border}; }}
QToolButton:disabled {{ color: {c.disabled}; }}
QToolButton::menu-indicator {{ image: {_url(a, "arrow_down_small")}; subcontrol-origin: padding;
    subcontrol-position: bottom right; width: 7px; height: 7px; right: 1px; bottom: 2px; }}

QAbstractItemView {{ background: {c.panel}; alternate-background-color: {c.alt_row}; border: none; outline: 0;
    selection-background-color: {c.selection}; selection-color: {c.selection_text}; }}
QTreeView::item, QListView::item {{ min-height: {ROW_HEIGHT - 2}px; padding: 0px 2px; border: none; }}
QTreeView::item:hover, QListView::item:hover {{ background: {c.hover}; }}
QTreeView::item:selected, QListView::item:selected, QTableView::item:selected {{ background: {c.selection};
    color: {c.selection_text}; }}
QTreeView::item:selected:!active, QTableView::item:selected:!active {{ background: {c.selection_inactive};
    color: {c.selection_text}; }}
QTableView {{ gridline-color: {c.grid}; }}
QTableView::item {{ padding: 0px {CELL_PADDING_H}px; border: none; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:has-children:!has-siblings:closed,
QTreeView::branch:closed:has-children:has-siblings {{ image: {_url(a, "branch_closed")}; }}
QTreeView::branch:open:has-children:!has-siblings,
QTreeView::branch:open:has-children:has-siblings {{ image: {_url(a, "branch_open")}; }}
QHeaderView {{ background: {c.header}; border: none; }}
QHeaderView::section {{ background: {c.header}; color: {c.header_text}; font-size: {FONT_SIZE_SMALL + 0.5}pt;
    font-weight: {FONT_WEIGHT_HEADER}; border: none; border-bottom: 1px solid {c.border};
    border-right: 1px solid {c.border_subtle}; padding: 0px {CELL_PADDING_H}px; min-height: {HEADER_HEIGHT - 1}px; }}
QHeaderView::section:vertical {{ color: {c.text_muted}; font-weight: {FONT_WEIGHT_NORMAL};
    border-bottom: 1px solid {c.border_subtle}; border-right: 1px solid {c.border}; }}
QTableCornerButton::section {{ background: {c.header}; border: none; border-bottom: 1px solid {c.border}; }}

QMenuBar {{ background: {c.panel_alt}; border: none; border-bottom: 1px solid {c.border_subtle}; padding: 0px 2px; }}
QMenuBar::item {{ background: transparent; padding: 3px 8px; }}
QMenuBar::item:selected {{ background: {c.hover}; }}
QMenuBar::item:pressed {{ background: {c.selection}; }}
QMenu {{ background: {c.panel}; border: 1px solid {c.border}; padding: 3px 0px; }}
QMenu::item {{ background: transparent; padding: 3px 22px 3px 26px; margin: 0px 3px;
    border: 1px solid transparent; border-radius: {BORDER_RADIUS}px; }}
QMenu::item:selected {{ background: {c.selection}; color: {c.selection_text}; border-color: {c.selection_border}; }}
QMenu::item:disabled {{ color: {c.disabled}; background: transparent; border-color: transparent; }}
QMenu::icon {{ padding-left: 6px; }}
QMenu::indicator {{ left: 6px; width: {INDICATOR_SIZE}px; height: {INDICATOR_SIZE}px; }}
QMenu::indicator:non-exclusive:checked {{ image: {_url(a, "check")}; }}
QMenu::indicator:exclusive:checked {{ image: {_url(a, "radio_dot")}; }}
QMenu::separator {{ height: 1px; background: {c.border_subtle}; margin: 3px 4px; }}
QMenu::right-arrow {{ image: {_url(a, "arrow_right")}; width: 8px; height: 8px; right: 4px; }}

QScrollBar:vertical {{ background: {c.panel_alt}; width: {SCROLLBAR_WIDTH}px; margin: 0px; border: none; }}
QScrollBar:horizontal {{ background: {c.panel_alt}; height: {SCROLLBAR_WIDTH}px; margin: 0px; border: none; }}
QScrollBar::handle {{ background: #C5CBD3; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:hover {{ background: #A7B0BB; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0px; height: 0px; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QAbstractScrollArea::corner {{ background: {c.panel_alt}; border: none; }}
QSplitter::handle {{ background: {c.background}; }}
QSplitter::handle:horizontal {{ width: {SPLITTER_WIDTH}px; }}
QSplitter::handle:vertical {{ height: {SPLITTER_WIDTH}px; }}
QSplitter::handle:hover {{ background: #C8D5E2; }}
QSplitter::handle:pressed {{ background: {c.focus_soft}; }}
QSplitter#navigatorSplitter::handle {{ background: {c.panel}; }}
QSplitter#navigatorSplitter::handle:hover {{ background: #C8D5E2; }}

QStatusBar {{ background: {c.panel_alt}; color: {c.text_secondary}; border-top: 1px solid {c.border_subtle};
    font-size: {FONT_SIZE_SMALL}pt; min-height: 22px; }}
QStatusBar::item {{ border: none; }}
QGroupBox {{ border: 1px solid {c.border_subtle}; border-radius: {BORDER_RADIUS}px; margin-top: 14px; padding: 6px;
    background: {c.panel}; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 6px; padding: 0px 3px;
    color: {c.header_text}; font-weight: {FONT_WEIGHT_HEADER}; }}

QToolBar {{ background: {c.panel_alt}; border: none; spacing: 1px; padding: 1px 3px; }}
QToolBar::separator {{ background: {c.border_subtle}; width: 1px; margin: 4px 3px; }}
QToolBar QToolButton {{ min-width: {TOOLBAR_BUTTON_SIZE - 6}px; min-height: {TOOLBAR_BUTTON_SIZE - 6}px; }}
QToolBar#mainToolBar {{ border-bottom: 1px solid {c.border_subtle}; }}
QToolBar#viewportToolBar {{ border-bottom: 1px solid {c.border_subtle};
    padding: 0px 2px; }}

QFrame#navigatorPanel, QFrame#viewportPanel, QFrame#bottomPanel {{ background: {c.panel};
    border: 1px solid {c.border_subtle}; }}
QTreeView#projectTree {{ background: {c.panel}; }}
QTreeView#propertyGrid {{ background: {c.panel}; }}
QLabel#propertyHeader {{ background: {c.panel_alt}; color: {c.header_text}; font-weight: {FONT_WEIGHT_HEADER};
    padding: 0px 8px; min-height: {HEADER_HEIGHT}px; max-height: {HEADER_HEIGHT}px;
    border-top: 1px solid {c.border_subtle}; border-bottom: 1px solid {c.border_subtle}; }}
QLabel#panelCaption {{ color: {c.header_text}; font-weight: {FONT_WEIGHT_HEADER}; padding: 0px 6px; }}
QLabel#staleBanner {{ color: {COLORS.warning_text}; background: {COLORS.warning_bg}; font-weight: {FONT_WEIGHT_HEADER};
    padding: 1px 6px; border: 1px solid #EFD49C; border-radius: {BORDER_RADIUS}px; }}
QLabel#panelMessage {{ color: {c.text_secondary}; padding: 6px; }}
"""


# ------------------------------------------------------------------------------------------------- fonts and palette
def application_font(size: float = FONT_SIZE_NORMAL) -> QFont:
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPointSizeF(size)
    font.setWeight(QFont.Weight(FONT_WEIGHT_NORMAL))
    return font


def header_font(size: float = FONT_SIZE_NORMAL) -> QFont:
    """Semibold: category, section and case headers."""
    font = application_font(size)
    font.setWeight(QFont.Weight(FONT_WEIGHT_HEADER))
    return font


def application_palette() -> QPalette:
    c = COLORS
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: c.background,
        QPalette.ColorRole.WindowText: c.text,
        QPalette.ColorRole.Base: c.control,
        QPalette.ColorRole.AlternateBase: c.alt_row,
        QPalette.ColorRole.Text: c.text,
        QPalette.ColorRole.Button: c.panel_alt,
        QPalette.ColorRole.ButtonText: c.text,
        QPalette.ColorRole.Highlight: c.selection,
        QPalette.ColorRole.HighlightedText: c.selection_text,
        QPalette.ColorRole.ToolTipBase: c.tooltip_bg,
        QPalette.ColorRole.ToolTipText: c.text,
        QPalette.ColorRole.PlaceholderText: c.text_muted,
        QPalette.ColorRole.Link: c.focus,
        QPalette.ColorRole.Light: "#FFFFFF",
        QPalette.ColorRole.Midlight: c.border_subtle,
        QPalette.ColorRole.Mid: c.border,
        QPalette.ColorRole.Dark: c.border_hover,
        QPalette.ColorRole.Shadow: "#7A8594",
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(c.disabled))
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(c.control_readonly)
    )
    return palette


class TooltipWrapper(QObject):
    """Long plain tooltips shown as wrapped rich text (they wrap at the tooltip's maximum width)."""

    WRAP_AT = 70

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt)
        if event.type() != QEvent.Type.ToolTip or not isinstance(obj, QWidget):
            return False
        view = obj.parent()
        if isinstance(view, QAbstractItemView) and obj is view.viewport():
            index = view.indexAt(event.pos())
            text = index.data(Qt.ItemDataRole.ToolTipRole) if index.isValid() else ""
        elif isinstance(obj, QMenu):
            action = obj.actionAt(event.pos())
            text = action.toolTip() if action is not None and obj.toolTipsVisible() else ""
        else:
            text = obj.toolTip()
        text = text or ""
        if len(text) <= self.WRAP_AT or text.lstrip().startswith("<"):
            return False
        QToolTip.showText(
            event.globalPos(),
            "<p style='white-space:pre-wrap; margin:0; max-width:"
            f"{TOOLTIP_MAX_WIDTH}px'>" + html.escape(text) + "</p>",
            obj,
        )
        return True


THEME_PROPERTY = "reshapeTheme"
BASE_STYLE_PROPERTY = "reshapeBaseStyle"  # recorded: a style-sheet style hides the base style
BASE_STYLE = "Fusion"


def configure_high_dpi() -> None:
    """Before the QApplication: exact fractional scale factors (125 %, 150 %), never rounded to 100 / 200 %."""
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )


def apply_application_theme(app: QApplication | None = None) -> QApplication | None:
    """Fusion, the theme font, palette and style sheet, and tooltip wrapping (once per application)."""
    app = app or QApplication.instance()
    if app is None or app.property(THEME_PROPERTY):
        return app
    app.setStyle(BASE_STYLE)
    app.setProperty(BASE_STYLE_PROPERTY, BASE_STYLE)
    app.setFont(application_font())
    app.setPalette(application_palette())
    QToolTip.setFont(application_font(FONT_SIZE_SMALL))
    app.setStyleSheet(application_stylesheet())
    wrapper = TooltipWrapper(app)
    app.installEventFilter(wrapper)
    app.setProperty(THEME_PROPERTY, True)
    app._reshape_tooltips = wrapper  # keep the filter alive
    return app
