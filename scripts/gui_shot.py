"""Start the GUI as `shotsearch gui` does, run searches, and take compositor screenshots with grim."""
from __future__ import annotations

import os
import subprocess
import sys
import time

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from shotsearch.core import ModelManager, SearchMode
from shotsearch.gui.app import configure_platform, profile_opener, quiet_known_qt_noise
from shotsearch.gui.main_window import MainWindow
from shotsearch.gui.theme import ThemeMode, apply_theme, saved_theme_mode

out = sys.argv[1]
configure_platform()
quiet_known_qt_noise()

app = QApplication(sys.argv[:1])
app.setApplicationName("shotsearch")
app.setOrganizationName("shotsearch")
app.setDesktopFileName("shotsearch")
QSettings.setDefaultFormat(QSettings.Format.IniFormat)

theme_env = os.environ.get("SHOTSEARCH_THEME", "system")
mode = saved_theme_mode(QSettings()) if theme_env == "system" else ThemeMode(theme_env)
applied = apply_theme(app, mode)
print("GUI theme:", applied, flush=True)

open_profile = profile_opener(ModelManager())
core = open_profile(None)
w = MainWindow(core, open_profile=open_profile)
w.show()


def search(text: str, search_mode: SearchMode, row: int = 0):
    done: list[int] = []
    w.results_model.modelReset.connect(lambda: done.append(1))
    w.search_bar.set_mode(search_mode)
    w.search_bar.query_edit.setText(text)
    QTest.keyClick(w.search_bar.query_edit, Qt.Key.Key_Return)
    yield lambda: bool(done)
    yield lambda: (
        w.results_view.viewport().update(),
        w.runner.active_count == 0 and len(w.thumbnails) >= w.results_model.rowCount(),
    )[1]
    w.results_view.setCurrentIndex(w.results_model.index(row))
    yield lambda: not w.detail_pane.preview.pixmap().isNull() and w.runner.active_count == 0
    t0 = time.monotonic()
    yield lambda: time.monotonic() - t0 > 1.5


def shot(name: str) -> None:
    res = subprocess.run(["grim", f"{out}/{name}"], check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"grim failed for {name}: {res.stderr.strip()}")
    print(f"captured {name}", flush=True)


exit_code = 0


def script():
    yield lambda: w.stats_label.text() != ""
    yield from search("a cat", SearchMode.HYBRID, row=0)
    print("status:", w.stats_label.text(), "|", w.model_label.text(), flush=True)
    shot("gui-search.png")
    yield from search("nix install", SearchMode.HYBRID, row=0)
    shot("gui-text.png")
    w.close()
    app.quit()


steps = script()
cond = [next(steps)]
started = time.monotonic()


def poll() -> None:
    global exit_code
    if time.monotonic() - started > 300:
        print("TIMEOUT waiting for GUI screenshot steps", file=sys.stderr, flush=True)
        exit_code = 1
        w.close()
        app.quit()
        return
    try:
        if cond[0]():
            try:
                cond[0] = next(steps)
            except StopIteration:
                poller.stop()
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
        poller.stop()
        w.close()
        app.quit()


poller = QTimer()
poller.timeout.connect(poll)
poller.start(20)
rc = app.exec()
core.close()
sys.exit(exit_code or rc)
