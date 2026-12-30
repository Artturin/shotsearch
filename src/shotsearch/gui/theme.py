"""Cross-platform dark and light themes for the Qt GUI (Linux and Windows)."""
from __future__ import annotations

import weakref
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QProxyStyle,
    QStyle,
    QStyleOption,
    QStyleOptionComboBox,
    QStyleOptionComplex,
    QStyleOptionSpinBox,
    QWidget,
)

SETTINGS_KEY = "ui/theme"
_APPLIED_THEME_PROP = "_shotsearch_applied_theme"
_INSTALLED_STYLES: weakref.WeakKeyDictionary[QApplication, _ThemedFusionStyle] = weakref.WeakKeyDictionary()


class ThemeMode(str, Enum):
    """User-selectable GUI theme preference persisted in QSettings."""

    SYSTEM = "system"
    DARK = "dark"
    LIGHT = "light"


@dataclass(frozen=True)
class _ThemeColors:
    bg_window: str
    bg_panel: str
    bg_input: str
    bg_alt: str
    bg_button: str
    bg_button_hover: str
    bg_button_pressed: str
    border: str
    border_subtle: str
    border_hover: str
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_inactive: str
    accent_disabled: str
    text_primary: str
    text_muted: str
    text_disabled: str
    link: str
    palette_light: str
    palette_midlight: str
    palette_dark: str
    palette_shadow: str
    scroll_handle: str
    scroll_hover: str
    check_border: str
    check_border_hover: str
    check_border_disabled: str
    check_fill_disabled: str


DARK_COLORS = _ThemeColors(
    bg_window="#16181d",
    bg_panel="#1c1f26",
    bg_input="#101217",
    bg_alt="#1b1e25",
    bg_button="#242832",
    bg_button_hover="#2e3442",
    bg_button_pressed="#1e222b",
    border="#2c313d",
    border_subtle="#232732",
    border_hover="#3d4455",
    accent="#3b6fd8",
    accent_hover="#4b7ee6",
    accent_pressed="#305ec0",
    accent_inactive="#2b467a",
    accent_disabled="#273042",
    text_primary="#e6e9ef",
    text_muted="#8d96a8",
    text_disabled="#5e6678",
    link="#6ca0ff",
    palette_light="#4a5368",
    palette_midlight="#363d4e",
    palette_dark="#4c556a",
    palette_shadow="#0a0c0f",
    scroll_handle="#343a49",
    scroll_hover="#474f63",
    check_border="#545e75",
    check_border_hover="#7280a0",
    check_border_disabled="#323846",
    check_fill_disabled="#2b364b",
)

LIGHT_COLORS = _ThemeColors(
    bg_window="#f3f5f8",
    bg_panel="#e9edf3",
    bg_input="#ffffff",
    bg_alt="#eaeef5",
    bg_button="#ffffff",
    bg_button_hover="#eef1f7",
    bg_button_pressed="#dfe4ee",
    border="#cdd4e0",
    border_subtle="#dce1ea",
    border_hover="#a9b4c7",
    accent="#2563eb",
    accent_hover="#3b78f5",
    accent_pressed="#1d4ed8",
    accent_inactive="#93b4f5",
    accent_disabled="#c9d6f0",
    text_primary="#181c24",
    text_muted="#596375",
    text_disabled="#97a0b0",
    link="#1d4ed8",
    palette_light="#ffffff",
    palette_midlight="#e4e8f0",
    palette_dark="#9aa3b5",
    palette_shadow="#687285",
    scroll_handle="#c3cad7",
    scroll_hover="#9ea8ba",
    check_border="#8e98ab",
    check_border_hover="#596375",
    check_border_disabled="#cdd4e0",
    check_fill_disabled="#9bb5eb",
)


def _build_stylesheet(c: _ThemeColors) -> str:
    return f"""
QMainWindow, QDialog {{
    background-color: {c.bg_window};
    color: {c.text_primary};
}}
QMenuBar {{
    background-color: {c.bg_panel};
    border-bottom: 1px solid {c.border_subtle};
    padding: 1px 6px;
    spacing: 2px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 3px 9px;
    border-radius: 4px;
}}
QMenuBar::item:selected {{
    background-color: {c.bg_button_hover};
}}
QMenu {{
    background-color: {c.bg_panel};
    border: 1px solid {c.border};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: {c.accent};
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {c.border};
    margin: 4px 8px;
}}
QLineEdit {{
    background-color: {c.bg_input};
    color: {c.text_primary};
    border: 1px solid {c.border};
    border-radius: 6px;
    padding: 3px 8px;
    selection-background-color: {c.accent};
    selection-color: #ffffff;
}}
QComboBox > QLineEdit, QSpinBox > QLineEdit {{
    border: none;
    background: transparent;
    padding: 0px 2px;
    border-radius: 0px;
}}
QPlainTextEdit {{
    background-color: {c.bg_input};
    color: {c.text_primary};
    border: 1px solid {c.border};
    border-radius: 6px;
    padding: 0px 4px;
    selection-background-color: {c.accent};
    selection-color: #ffffff;
}}
QLineEdit:focus, QPlainTextEdit:focus {{
    border-color: {c.accent_hover};
}}
QLineEdit:disabled, QPlainTextEdit:disabled {{
    background-color: {c.bg_panel};
    color: {c.text_disabled};
    border-color: {c.border_subtle};
}}
QComboBox > QLineEdit:disabled, QSpinBox > QLineEdit:disabled {{
    background: transparent;
    border: none;
}}
QComboBox QAbstractItemView {{
    background-color: {c.bg_panel};
    color: {c.text_primary};
    border: 1px solid {c.border};
    selection-background-color: {c.accent};
    selection-color: #ffffff;
    outline: 0;
}}
QPushButton {{
    background-color: {c.bg_button};
    color: {c.text_primary};
    border: 1px solid {c.border};
    border-radius: 6px;
    padding: 4px 10px;
}}
QPushButton:hover {{
    background-color: {c.bg_button_hover};
    border-color: {c.border_hover};
}}
QPushButton:pressed {{
    background-color: {c.bg_button_pressed};
}}
QPushButton#primaryButton {{
    background-color: {c.accent};
    border-color: {c.accent_hover};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background-color: {c.accent_hover};
}}
QPushButton#primaryButton:pressed {{
    background-color: {c.accent_pressed};
}}
QPushButton:disabled, QPushButton#primaryButton:disabled {{
    background-color: {c.bg_panel};
    color: {c.text_disabled};
    border-color: {c.border_subtle};
}}
QDialogButtonBox {{
    dialogbuttonbox-buttons-have-icons: 0;
}}
QListView, QListWidget, QTableWidget {{
    background-color: {c.bg_input};
    color: {c.text_primary};
    border: 1px solid {c.border};
    border-radius: 6px;
    outline: 0;
}}
QHeaderView::section {{
    background-color: {c.bg_panel};
    color: {c.text_muted};
    border: none;
    border-bottom: 1px solid {c.border};
    border-right: 1px solid {c.border_subtle};
    padding: 5px 8px;
    font-weight: 600;
}}
QGroupBox {{
    border: 1px solid {c.border};
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: {c.text_muted};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
QTabWidget::pane {{
    border: 1px solid {c.border};
    border-radius: 6px;
    background-color: {c.bg_window};
    top: -1px;
}}
QTabBar::tab {{
    background-color: {c.bg_panel};
    color: {c.text_muted};
    border: 1px solid {c.border};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background-color: {c.bg_window};
    color: {c.text_primary};
    font-weight: 600;
}}
QTabBar::tab:hover:!selected {{
    background-color: {c.bg_button_hover};
    color: {c.text_primary};
}}
QDockWidget::title {{
    background-color: {c.bg_panel};
    border-top: 1px solid {c.border};
    border-bottom: 1px solid {c.border_subtle};
    padding: 2px 10px;
    font-weight: 600;
    color: {c.text_muted};
}}
QSplitter::handle {{
    background-color: transparent;
}}
QSplitter::handle:horizontal {{
    width: 6px;
}}
QSplitter::handle:vertical {{
    height: 4px;
}}
QSplitter::handle:hover {{
    background-color: {c.border};
    border-radius: 2px;
}}
QProgressBar {{
    background-color: {c.bg_input};
    border: 1px solid {c.border};
    border-radius: 5px;
    text-align: center;
    color: {c.text_primary};
    min-height: 14px;
}}
QProgressBar::chunk {{
    background-color: {c.accent};
    border-radius: 4px;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {c.scroll_handle};
    min-height: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c.scroll_hover};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {c.scroll_handle};
    min-width: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {c.scroll_hover};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    width: 0px;
}}
QStatusBar {{
    background-color: {c.bg_panel};
    border-top: 1px solid {c.border_subtle};
    color: {c.text_muted};
}}
QStatusBar QLabel {{
    background: transparent;
    color: {c.text_muted};
    padding: 0 6px;
}}
QLabel#detailPath {{
    font-weight: 600;
    color: {c.text_primary};
}}
QLabel#detailMeta {{
    color: {c.text_muted};
}}
QToolTip {{
    background-color: {c.bg_panel};
    color: {c.text_primary};
    border: 1px solid {c.border};
    border-radius: 4px;
    padding: 4px 6px;
}}
"""


DARK_STYLESHEET = _build_stylesheet(DARK_COLORS)
LIGHT_STYLESHEET = _build_stylesheet(LIGHT_COLORS)


def _build_palette(c: _ThemeColors) -> QPalette:
    palette = QPalette()
    text = QColor(c.text_primary)
    muted = QColor(c.text_muted)
    disabled = QColor(c.text_disabled)
    white = QColor("#ffffff")

    palette.setColor(QPalette.ColorRole.Window, QColor(c.bg_window))
    palette.setColor(QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Base, QColor(c.bg_input))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(c.bg_alt))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(c.bg_panel))
    palette.setColor(QPalette.ColorRole.ToolTipText, text)
    palette.setColor(QPalette.ColorRole.Text, text)
    palette.setColor(QPalette.ColorRole.PlaceholderText, muted)
    palette.setColor(QPalette.ColorRole.Button, QColor(c.bg_button))
    palette.setColor(QPalette.ColorRole.ButtonText, text)
    palette.setColor(QPalette.ColorRole.BrightText, white)
    palette.setColor(QPalette.ColorRole.Link, QColor(c.link))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(c.accent))
    palette.setColor(QPalette.ColorRole.HighlightedText, white)
    palette.setColor(QPalette.ColorRole.Light, QColor(c.palette_light))
    palette.setColor(QPalette.ColorRole.Midlight, QColor(c.palette_midlight))
    palette.setColor(QPalette.ColorRole.Mid, QColor(c.border))
    palette.setColor(QPalette.ColorRole.Dark, QColor(c.palette_dark))
    palette.setColor(QPalette.ColorRole.Shadow, QColor(c.palette_shadow))

    palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight, QColor(c.accent_inactive))
    palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.HighlightedText, text)

    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(c.accent_disabled))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, muted)
    return palette


class _ThemedFusionStyle(QProxyStyle):
    """Fusion with crisp high-contrast checkboxes, combo boxes, and spin boxes."""

    def __init__(self, colors: _ThemeColors) -> None:
        super().__init__("Fusion")
        self._colors = colors
        self.setObjectName("fusion")

    def set_colors(self, colors: _ThemeColors) -> None:
        self._colors = colors

    def sizeFromContents(
        self,
        ct: QStyle.ContentsType,
        opt: QStyleOption,
        size: QSize,
        widget: QWidget,
    ) -> QSize:
        base = super().sizeFromContents(ct, opt, size, widget)
        if ct == QStyle.ContentsType.CT_ComboBox:
            return QSize(base.width() + 4, base.height() + 2)
        if ct == QStyle.ContentsType.CT_SpinBox:
            return QSize(base.width() + 4, base.height() + 1)
        return base

    def _draw_input_frame(self, painter: QPainter, rect: QRectF, *, enabled: bool, focused: bool, hovered: bool) -> None:
        c = self._colors
        fill = QColor(c.bg_input if enabled else c.bg_panel)
        if not enabled:
            border = QColor(c.border_subtle)
        elif focused:
            border = QColor(c.accent_hover)
        elif hovered:
            border = QColor(c.border_hover)
        else:
            border = QColor(c.border)
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, 6.0, 6.0)

    @staticmethod
    def _draw_chevron(painter: QPainter, rect: QRectF, direction: Literal["up", "down"], color: QColor) -> None:
        cx, cy = rect.center().x(), rect.center().y()
        dx = min(3.4, rect.width() * 0.24)
        dy = min(2.0, rect.height() * 0.22)
        pen = QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if direction == "down":
            pts = [QPointF(cx - dx, cy - dy * 0.5), QPointF(cx, cy + dy * 0.7), QPointF(cx + dx, cy - dy * 0.5)]
        else:
            pts = [QPointF(cx - dx, cy + dy * 0.5), QPointF(cx, cy - dy * 0.7), QPointF(cx + dx, cy + dy * 0.5)]
        painter.drawPolyline(pts)

    def drawComplexControl(
        self,
        cc: QStyle.ComplexControl,
        opt: QStyleOptionComplex,
        painter: QPainter,
        widget: QWidget | None = None,
    ) -> None:
        if cc == QStyle.ComplexControl.CC_ComboBox and isinstance(opt, QStyleOptionComboBox) and widget is not None:
            c = self._colors
            enabled = bool(opt.state & QStyle.StateFlag.State_Enabled)
            focused = enabled and (
                bool(opt.state & QStyle.StateFlag.State_HasFocus)
                or bool(opt.state & QStyle.StateFlag.State_On)
                or widget.hasFocus()
            )
            hovered = enabled and bool(opt.state & QStyle.StateFlag.State_MouseOver)
            frame = QRectF(opt.rect).adjusted(0.5, 0.5, -0.5, -0.5)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._draw_input_frame(painter, frame, enabled=enabled, focused=focused, hovered=hovered)
            arrow_rect = QRectF(self.subControlRect(cc, opt, QStyle.SubControl.SC_ComboBoxArrow, widget))
            arrow_color = QColor(
                c.text_primary if (enabled and (hovered or focused)) else (c.text_muted if enabled else c.text_disabled)
            )
            self._draw_chevron(painter, arrow_rect, "down", arrow_color)
            painter.restore()
            return

        if cc == QStyle.ComplexControl.CC_SpinBox and isinstance(opt, QStyleOptionSpinBox) and widget is not None:
            c = self._colors
            enabled = bool(opt.state & QStyle.StateFlag.State_Enabled)
            focused = enabled and (bool(opt.state & QStyle.StateFlag.State_HasFocus) or widget.hasFocus())
            hovered = enabled and bool(opt.state & QStyle.StateFlag.State_MouseOver)
            frame = QRectF(opt.rect).adjusted(0.5, 0.5, -0.5, -0.5)
            up_rect = QRectF(self.subControlRect(cc, opt, QStyle.SubControl.SC_SpinBoxUp, widget))
            down_rect = QRectF(self.subControlRect(cc, opt, QStyle.SubControl.SC_SpinBoxDown, widget))
            active = opt.activeSubControls
            sunken = bool(opt.state & QStyle.StateFlag.State_Sunken)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._draw_input_frame(painter, frame, enabled=enabled, focused=focused, hovered=hovered)

            # Clip step-button hover/press fills inside the rounded input border
            clip = QPainterPath()
            clip.addRoundedRect(frame.adjusted(0.5, 0.5, -0.5, -0.5), 5.5, 5.5)
            painter.setClipPath(clip)
            for sub, rect, step_flag in (
                (QStyle.SubControl.SC_SpinBoxUp, up_rect, QAbstractSpinBox.StepEnabledFlag.StepUpEnabled),
                (QStyle.SubControl.SC_SpinBoxDown, down_rect, QAbstractSpinBox.StepEnabledFlag.StepDownEnabled),
            ):
                step_ok = enabled and bool(opt.stepEnabled & step_flag)
                if step_ok and hovered and (active & sub):
                    bg = QColor(c.bg_button_pressed if sunken else c.bg_button_hover)
                    painter.fillRect(rect, bg)
            painter.setClipping(False)

            div_x = min(up_rect.left(), down_rect.left())
            painter.setPen(QPen(QColor(c.border_subtle), 1.0))
            painter.drawLine(QPointF(div_x, frame.top() + 1.0), QPointF(div_x, frame.bottom() - 1.0))

            for sub, rect, direction, step_flag in (
                (QStyle.SubControl.SC_SpinBoxUp, up_rect, "up", QAbstractSpinBox.StepEnabledFlag.StepUpEnabled),
                (QStyle.SubControl.SC_SpinBoxDown, down_rect, "down", QAbstractSpinBox.StepEnabledFlag.StepDownEnabled),
            ):
                step_ok = enabled and bool(opt.stepEnabled & step_flag)
                color = QColor(
                    c.text_primary
                    if (step_ok and hovered and (active & sub))
                    else (c.text_muted if step_ok else c.text_disabled)
                )
                self._draw_chevron(painter, rect, direction, color)
            painter.restore()
            return

        super().drawComplexControl(cc, opt, painter, widget)

    def drawPrimitive(
        self,
        element: QStyle.PrimitiveElement,
        option: QStyleOption,
        painter: QPainter,
        widget: QWidget | None = None,
    ) -> None:
        if element != QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            super().drawPrimitive(element, option, painter, widget)
            return

        c = self._colors
        rect = QRectF(option.rect).adjusted(1.0, 1.0, -1.0, -1.0)
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        checked = bool(option.state & QStyle.StateFlag.State_On)
        indeterminate = bool(option.state & QStyle.StateFlag.State_NoChange)
        hovered = enabled and bool(option.state & QStyle.StateFlag.State_MouseOver)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if checked or indeterminate:
            fill = QColor(c.accent_hover if hovered else c.accent) if enabled else QColor(c.check_fill_disabled)
            border = fill
        else:
            fill = QColor(c.bg_input if enabled else c.bg_panel)
            border = QColor(c.check_border_hover if hovered else c.check_border) if enabled else QColor(
                c.check_border_disabled
            )

        painter.setBrush(fill)
        painter.setPen(QPen(border, 1.3))
        painter.drawRoundedRect(rect, 3.5, 3.5)

        if checked or indeterminate:
            mark = QColor("#ffffff" if enabled else c.text_muted)
            pen = QPen(mark, 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            w, h = rect.width(), rect.height()
            if checked:
                p1 = QPointF(rect.left() + w * 0.24, rect.top() + h * 0.53)
                p2 = QPointF(rect.left() + w * 0.43, rect.top() + h * 0.72)
                p3 = QPointF(rect.left() + w * 0.77, rect.top() + h * 0.30)
                painter.drawPolyline([p1, p2, p3])
            else:
                y = rect.center().y()
                painter.drawLine(QPointF(rect.left() + w * 0.25, y), QPointF(rect.right() - w * 0.25, y))
        painter.restore()


def saved_theme_mode(settings: QSettings) -> ThemeMode:
    """Read the persisted theme preference, falling back to `ThemeMode.SYSTEM`."""
    raw = settings.value(SETTINGS_KEY, ThemeMode.SYSTEM.value)
    try:
        return ThemeMode(str(raw))
    except ValueError:
        return ThemeMode.SYSTEM


def resolve_theme(mode: ThemeMode, os_scheme: Qt.ColorScheme) -> Literal["dark", "light"]:
    """Pick the effective theme for `mode`. `System` uses light when the OS explicitly reports
    light mode, and dark when the OS reports dark or unknown (e.g. sway without a Qt theme)."""
    if mode is ThemeMode.LIGHT:
        return "light"
    if mode is ThemeMode.DARK:
        return "dark"
    return "light" if os_scheme == Qt.ColorScheme.Light else "dark"


def apply_theme(app: QApplication, mode: ThemeMode = ThemeMode.SYSTEM) -> Literal["dark", "light"]:
    """Apply the Fusion theme for `mode` across Linux and Windows, returning `"dark"` or `"light"`.

    In `System` mode `unsetColorScheme()` lets Qt report the real OS preference (and keeps live
    `colorSchemeChanged` updates working). Explicit `Dark`/`Light` modes also set `colorScheme`
    so native Windows 10/11 title bars match the chosen theme.
    """
    hints = app.styleHints()
    if mode is ThemeMode.SYSTEM:
        hints.unsetColorScheme()
        resolved = resolve_theme(mode, hints.colorScheme())
    elif mode is ThemeMode.LIGHT:
        hints.setColorScheme(Qt.ColorScheme.Light)
        resolved = "light"
    else:
        hints.setColorScheme(Qt.ColorScheme.Dark)
        resolved = "dark"

    colors = LIGHT_COLORS if resolved == "light" else DARK_COLORS
    stylesheet = LIGHT_STYLESHEET if resolved == "light" else DARK_STYLESHEET
    proxy = _INSTALLED_STYLES.get(app)
    if proxy is not None and app.property(_APPLIED_THEME_PROP) == resolved and app.styleSheet() == stylesheet:
        return resolved

    if proxy is None:
        proxy = _ThemedFusionStyle(colors)
        _INSTALLED_STYLES[app] = proxy
        app_ref = weakref.ref(app)

        def _cleanup(_obj=None, *, _app_ref=app_ref, _proxy=proxy) -> None:
            target = _app_ref()
            if target is not None and _INSTALLED_STYLES.get(target) is _proxy:
                _INSTALLED_STYLES.pop(target, None)

        proxy.destroyed.connect(_cleanup)
        app.setStyle(proxy)
    else:
        proxy.set_colors(colors)

    app.setPalette(_build_palette(colors))
    app.setStyleSheet(stylesheet)
    app.setProperty(_APPLIED_THEME_PROP, resolved)
    return resolved
