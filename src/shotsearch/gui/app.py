"""Starting the GUI: `shotsearch gui` ends up in run()."""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from PySide6.QtCore import QLoggingCategory, QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from shotsearch.core import ModelManager, ShotSearch, ShotsearchError, list_profiles, resolve_profile
from shotsearch.gui.main_window import MainWindow
from shotsearch.gui.theme import apply_theme, saved_theme_mode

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


def starting_profile(requested: str | None, settings: QSettings) -> str | None:
    """Which profile to open: the one asked for (flag or SHOTSEARCH_PROFILE), else the one used
    last in the GUI if it still exists, else the default."""
    if requested:
        return requested
    last = settings.value("profile/last")
    return last if isinstance(last, str) and last in list_profiles() else None


def profile_opener(models: ModelManager, device: str | None = None):
    """The window's `open_profile(name, db=None)`: every profile shares `models` (they stay loaded
    across a switch) and uses `device`, else the one in the profile's config.json."""

    def open_profile(name: str | None, db: Path | None = None) -> ShotSearch:
        core = ShotSearch(db, models=models, profile=resolve_profile(name))
        models.set_device(device or core.settings().device)  # never waits for a model load
        return core
    return open_profile


def show_startup_error(message: str):
    """Before there is a window: a profile or config.json that cannot be opened. As plain text: the
    message can quote config.json's keys or a profile name, which Qt would take for rich text."""
    box = QMessageBox(QMessageBox.Icon.Critical, APP_NAME, message)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.exec()


def run(db_path: Path | None = None, device: str | None = None, argv: list[str] | None = None,
        profile: str | None = None) -> int:
    """`device` overrides config.json, `db_path` the profile's index, for this run."""
    configure_platform()
    quiet_known_qt_noise()
    app = QApplication(argv if argv is not None else sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)   # QSettings: ~/.config/shotsearch/shotsearch.ini (%APPDATA% on Windows)
    app.setDesktopFileName(APP_NAME)    # the Wayland app_id, e.g. for sway `for_window` rules
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    apply_theme(app, saved_theme_mode(QSettings()))
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C in the terminal ends the app

    models = ModelManager()  # shared by every profile the window opens: models stay loaded across a switch
    open_profile = profile_opener(models, device)
    try:
        core = open_profile(starting_profile(profile, QSettings()), db_path)
    except ShotsearchError as e:  # an unknown profile, or a config.json that cannot be read
        show_startup_error(str(e))
        return 1
    window = MainWindow(core, open_profile=open_profile)
    window.show()
    try:
        return app.exec()
    finally:
        core.close()
