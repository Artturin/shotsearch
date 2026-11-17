"""Starting the GUI: `shotsearch gui` ends up in run()."""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from PySide6.QtCore import QLoggingCategory, QSettings
from PySide6.QtWidgets import QApplication

from shotsearch.core import ModelManager, ShotSearch, ShotsearchError
from shotsearch.gui.main_window import MainWindow

APP_NAME = "shotsearch"


def configure_platform(environ=os.environ):
    """Prefer native Wayland when a compositor is there, with xcb (X11/XWayland) as the fallback.

    Qt takes a ';'-separated list and uses the first platform plugin that starts.
    An explicit QT_QPA_PLATFORM always wins.
    """
    if not environ.get("QT_QPA_PLATFORM") and environ.get("WAYLAND_DISPLAY"):
        environ["QT_QPA_PLATFORM"] = "wayland;xcb"


def quiet_known_qt_noise():
    """Drop the warnings Qt's Wayland text-input-v3 code prints on every focus change between
    two windows of one application ("Trying to disable 0x… but 0x… is focused").

    They come from Qt itself: a bare QMainWindow that opens a QDialog prints them too (Qt 6.12
    under sway). Only this category's warnings are filtered. Rules in QT_LOGGING_RULES take
    precedence, so `QT_LOGGING_RULES="qt.qpa.wayland.textinput.warning=true"` shows them again.
    """
    QLoggingCategory.setFilterRules("qt.qpa.wayland.textinput.warning=false")


def run(db_path: Path | None = None, device: str | None = None, argv: list[str] | None = None) -> int:
    """`device` overrides config.json for this run."""
    configure_platform()
    quiet_known_qt_noise()
    app = QApplication(argv if argv is not None else sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)   # QSettings: ~/.config/shotsearch/shotsearch.ini
    app.setDesktopFileName(APP_NAME)    # the Wayland app_id, e.g. for sway `for_window` rules
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C in the terminal ends the app

    core = ShotSearch(db_path, models=ModelManager())
    try:
        core.models.set_device(device or core.settings().device)
    except ShotsearchError:  # an unusable config.json: the settings dialog says so; start with "auto"
        core.models.set_device(device or "auto")
    window = MainWindow(core)
    window.show()
    try:
        return app.exec()
    finally:
        core.close()
