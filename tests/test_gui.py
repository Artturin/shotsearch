"""The Qt frontend under QT_QPA_PLATFORM=offscreen (set in conftest), with stub models."""
import html
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import CATEGORIES, StubEmbedder, Stubs, make_image

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QLoggingCategory, QProcess, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import QInputDialog, QLabel, QListView

from shotsearch.core import (
    DEFAULT_MODEL,
    IndexOptions,
    ModelState,
    SearchMode,
    SearchQuery,
    Settings,
    ShotSearch,
    Stage,
    available_ocr_models,
    create_profile,
    list_profiles,
    ocr_model_params,
    resolve_profile,
)
from shotsearch.gui import MainWindow, opener
from shotsearch.gui.app import configure_platform, profile_opener, quiet_known_qt_noise, starting_profile
from shotsearch.gui.categories_dialog import CategoriesDialog
from shotsearch.gui.images import decode_thumbnail
from shotsearch.gui.settings_dialog import SettingsDialog
from shotsearch.gui.thumbnails import LruCache

WAIT = 5000  # ms; generous, the stubs answer in milliseconds


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(qtbot, app, settings):
    """A shown main window on an empty index."""
    window = MainWindow(app, settings)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    return window


@pytest.fixture
def indexed_window(qtbot, app, pics, settings):
    """A shown main window on an index that already holds the five test pictures."""
    # indexed by "an earlier run" with its own models, so this window starts with none loaded
    earlier = ShotSearch(app.db_path, models=Stubs().manager(), categories_path=app.categories_path)
    earlier.index(IndexOptions(paths=[pics]))
    earlier.close()
    window = MainWindow(app, settings)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    qtbot.waitUntil(lambda: window.search_bar.category_combo.count() == 4, timeout=WAIT)  # overview loaded
    return window


def open_index_panel(window):
    window.index_action.trigger()  # Ctrl+I: the panel lives in a dock that starts hidden
    assert window.index_dock.isVisible()
    return window.index_panel


def names(window):
    return [Path(r.path).name for r in window.results_model.results()]


def search(qtbot, window, text, mode=SearchMode.HYBRID, expect=None):
    """Type a query and press Enter; wait for the results of this search."""
    window.search_bar.set_mode(mode)
    window.search_bar.query_edit.setText(text)
    with qtbot.waitSignal(window.results_model.modelReset, timeout=WAIT):
        qtbot.keyClick(window.search_bar.query_edit, Qt.Key.Key_Return)
    if expect is not None:
        assert window.results_model.rowCount() == expect


# --------------------------------------------------------------------------- #
# search and results
# --------------------------------------------------------------------------- #

def test_enter_in_the_search_field_populates_the_model(qtbot, indexed_window):
    w = indexed_window
    search(qtbot, w, "red", SearchMode.SEMANTIC)
    assert w.results_model.rowCount() == 5 and set(names(w)[:3]) == {"red1.png", "red2.png", "red3.png"}
    assert w.statusBar().currentMessage() == "5 result(s)"
    index = w.results_model.index(0)
    assert index.data(Qt.ItemDataRole.DisplayRole) == names(w)[0]
    assert index.data(w.results_model.ResultRole).category == "reddish"

    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    assert names(w) == ["green.png"]


def test_search_button_mode_category_and_limit(qtbot, indexed_window):
    w = indexed_window
    w.search_bar.query_edit.setText("red")
    w.search_bar.set_mode(SearchMode.SEMANTIC)
    w.search_bar.limit_spin.setValue(2)
    with qtbot.waitSignal(w.results_model.modelReset, timeout=WAIT):
        qtbot.mouseClick(w.search_bar.search_button, Qt.MouseButton.LeftButton)
    assert w.results_model.rowCount() == 2

    combo = w.search_bar.category_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["All categories", "bluish", "greenish", "reddish"]
    combo.setCurrentIndex(combo.findData("bluish"))
    with qtbot.waitSignal(w.results_model.modelReset, timeout=WAIT):
        combo.activated.emit(combo.currentIndex())  # as when the user picks it: searches at once
    assert names(w) == ["blue.png"]
    assert w.search_bar.query() == SearchQuery("red", SearchMode.SEMANTIC, "bluish", 2)


def test_whole_words_searches_again_and_is_off_for_description_search(qtbot, indexed_window):
    w = indexed_window
    box = w.search_bar.whole_words_check
    assert not box.isChecked()
    search(qtbot, w, "pict", SearchMode.TEXT, expect=5)  # inside "picture"
    with qtbot.waitSignal(w.results_model.modelReset, timeout=WAIT):
        qtbot.mouseClick(box, Qt.MouseButton.LeftButton)  # searches at once
    assert box.isChecked() and w.results_model.rowCount() == 0
    assert w.search_bar.query() == SearchQuery("pict", SearchMode.TEXT, limit=w.search_bar.limit_spin.value(),
                                             whole_words=True)
    w.search_bar.set_mode(SearchMode.SEMANTIC)
    assert not box.isEnabled()  # description search has no text to match
    w.search_bar.set_mode(SearchMode.HYBRID)
    assert box.isEnabled()


def test_empty_query_and_no_matches_are_explained_in_the_status_bar(qtbot, indexed_window):
    w = indexed_window
    qtbot.keyClick(w.search_bar.query_edit, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: w.statusBar().currentMessage() == "Type a query or choose a category", timeout=WAIT)
    search(qtbot, w, "nomatchhere", SearchMode.TEXT, expect=0)
    assert w.statusBar().currentMessage() == "No matches"


def test_stale_search_results_are_ignored(qtbot, indexed_window, app):
    w = indexed_window
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    older = w._search_request - 1
    w.on_search_finished(older, app.search(SearchQuery("red", SearchMode.SEMANTIC)))
    w.on_search_failed(older, RuntimeError("late failure"))
    assert names(w) == ["green.png"] and w.statusBar().currentMessage() == "1 result(s)"


def test_a_slow_search_does_not_overwrite_a_newer_one(qtbot, indexed_window, stubs, monkeypatch):
    w = indexed_window
    search(qtbot, w, "red", SearchMode.SEMANTIC)  # loads the stub model
    gate, entered = threading.Event(), threading.Event()
    original = stubs.embedder.texts

    def slow_texts(texts):
        entered.set()
        gate.wait(5)
        return original(texts)

    monkeypatch.setattr(stubs.embedder, "texts", slow_texts)
    w.search_bar.query_edit.setText("blue")
    qtbot.keyClick(w.search_bar.query_edit, Qt.Key.Key_Return)  # hangs in the embedder
    qtbot.waitUntil(entered.is_set, timeout=WAIT)
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)  # answered meanwhile: the UI is not blocked
    gate.set()
    qtbot.waitUntil(lambda: w.runner.active_count == 0, timeout=WAIT)
    qtbot.wait(50)
    assert names(w) == ["green.png"]


def test_selecting_a_result_fills_the_detail_pane(qtbot, indexed_window, pics):
    w = indexed_window
    pane = w.detail_pane
    assert not pane.copy_path_button.isEnabled() and pane.preview.pixmap().isNull()
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    w.results_view.setCurrentIndex(w.results_model.index(0))
    qtbot.waitUntil(lambda: pane.text_edit.toPlainText() == "green picture", timeout=WAIT)
    assert pane.path_label.text() == str(pics / "green.png")
    assert pane.category_label.text() == "Category: greenish 1.00"
    assert "8×8" in pane.info_label.text() and "OCR confidence 0.90" in pane.info_label.text()
    assert pane.text_edit.isReadOnly()
    assert pane.text_edit.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse
    assert not pane.preview.pixmap().isNull() and pane.preview.pixmap().size() == QSize(8, 8)
    assert pane.preview.pixmap().toImage().pixelColor(0, 0).green() == 255

    search(qtbot, w, "nomatchhere", SearchMode.TEXT, expect=0)  # new results: the pane is cleared
    assert pane.text_edit.toPlainText() == "" and pane.path_label.text() == "" and pane.preview.pixmap().isNull()


class _Calls(list):
    xdg_open_starts: list[bool]


@pytest.fixture
def opened(monkeypatch):
    """What was opened, and how, without starting anything: ("xdg-open", path) or ("qt", QUrl).

    The QUrl as given: its toLocalFile() has forward slashes on Windows, unlike str(Path)."""
    calls = _Calls()
    xdg_open_starts = [True]  # set to [False] to act as if xdg-open is not installed

    def start_detached(program, args):
        calls.append((program, *args))
        return xdg_open_starts[0], (4242 if xdg_open_starts[0] else -1)

    monkeypatch.setattr(QProcess, "startDetached", start_detached)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: calls.append(("qt", url)) or True)
    calls.xdg_open_starts = xdg_open_starts
    return calls


def test_opens_with_xdg_open_outside_a_sandbox(monkeypatch):
    # Qt's openUrl goes through the desktop portal, which asks with an app chooser for every
    # local file instead of using the default applications in mimeapps.list
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("SNAP", raising=False)
    monkeypatch.setattr(opener.os.path, "exists", lambda p: False)
    assert opener.uses_xdg_open()
    monkeypatch.setattr(opener.os.path, "exists", lambda p: p == "/.flatpak-info")
    assert not opener.uses_xdg_open()  # inside Flatpak the portal is the way out of the sandbox
    monkeypatch.setattr(opener.os.path, "exists", lambda p: False)
    monkeypatch.setenv("SNAP", "/snap/shotsearch/1")
    assert not opener.uses_xdg_open()
    monkeypatch.delenv("SNAP")
    for platform in ("win32", "darwin"):
        monkeypatch.setattr(sys, "platform", platform)
        assert not opener.uses_xdg_open()


def test_open_local_falls_back_to_qt_without_xdg_open(opened, monkeypatch):
    monkeypatch.setattr(opener, "uses_xdg_open", lambda: True)
    assert opener.open_local("/some/pic.png")
    assert opened == [("xdg-open", "/some/pic.png")]
    opened.clear()
    opened.xdg_open_starts[0] = False
    assert opener.open_local("/some/pic.png")
    assert opened == [("xdg-open", "/some/pic.png"), ("qt", QUrl.fromLocalFile("/some/pic.png"))]
    opened.clear()
    monkeypatch.setattr(opener, "uses_xdg_open", lambda: False)
    assert opener.open_local("/some/pic.png")
    assert opened == [("qt", QUrl.fromLocalFile("/some/pic.png"))]


def test_double_click_and_open_folder_use_xdg_open(qtbot, indexed_window, pics, opened, monkeypatch):
    monkeypatch.setattr(opener, "uses_xdg_open", lambda: True)
    w = indexed_window
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    index = w.results_model.index(0)
    w.results_view.setCurrentIndex(index)
    w.results_view.activated.emit(index)  # double click or Enter
    assert opened == [("xdg-open", str(pics / "green.png"))]
    opened.clear()
    w.open_folder_action.trigger()
    assert opened == [("xdg-open", str(pics))]


def test_detail_buttons_copy_and_open_the_folder(qtbot, indexed_window, pics, opened, monkeypatch):
    monkeypatch.setattr(opener, "uses_xdg_open", lambda: False)
    w = indexed_window
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    w.results_view.setCurrentIndex(w.results_model.index(0))
    qtbot.waitUntil(lambda: w.detail_pane.text_edit.toPlainText() == "green picture", timeout=WAIT)
    clipboard = QGuiApplication.clipboard()

    qtbot.mouseClick(w.detail_pane.copy_path_button, Qt.MouseButton.LeftButton)
    assert clipboard.text() == str(pics / "green.png")
    qtbot.mouseClick(w.detail_pane.copy_text_button, Qt.MouseButton.LeftButton)
    assert clipboard.text() == "green picture"
    qtbot.mouseClick(w.detail_pane.open_folder_button, Qt.MouseButton.LeftButton)
    assert opened == [("qt", QUrl.fromLocalFile(str(pics)))]  # the folder, not the file


def test_shortcuts(qtbot, indexed_window, pics):
    w = indexed_window
    assert w.find_action.shortcut() == QKeySequence("Ctrl+F")
    assert w.index_action.shortcut() == QKeySequence("Ctrl+I")
    assert w.copy_path_action.shortcut() == QKeySequence("Ctrl+C")
    # Ctrl+C is scoped to the results, so it still copies selected text elsewhere
    assert w.copy_path_action.shortcutContext() == Qt.ShortcutContext.WidgetWithChildrenShortcut
    assert w.copy_path_action in w.results_view.actions()

    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    w.results_view.setCurrentIndex(w.results_model.index(0))
    w.results_view.setFocus()
    QGuiApplication.clipboard().clear()
    w.copy_path_action.trigger()
    assert QGuiApplication.clipboard().text() == str(pics / "green.png")

    w.find_action.trigger()
    assert w.search_bar.query_edit.hasFocus() and w.search_bar.query_edit.selectedText() == "green picture"
    assert w.index_dock.isHidden()
    w.index_action.trigger()
    assert w.index_dock.isVisible()


# --------------------------------------------------------------------------- #
# the grid and its thumbnails
# --------------------------------------------------------------------------- #

def test_grid_is_model_view_and_loads_thumbnails_only_when_painted(qtbot, indexed_window, pics):
    w = indexed_window
    view = w.results_view
    assert isinstance(view, QListView) and view.viewMode() == QListView.ViewMode.IconMode
    assert view.model() is w.results_model and view.findChildren(type(w.detail_pane)) == []
    search(qtbot, w, "red", SearchMode.SEMANTIC, expect=5)
    for path in pics.rglob("*.png"):  # painting the grid asks for the visible rows' thumbnails
        qtbot.waitUntil(lambda p=str(path): (view.viewport().update(), w.thumbnails.is_cached(p))[1], timeout=WAIT)
    pixmap = w.results_model.index(0).data(Qt.ItemDataRole.DecorationRole)
    assert isinstance(pixmap, QPixmap) and not pixmap.isNull()
    assert pixmap.devicePixelRatio() == w.thumbnails.device_pixel_ratio


def test_rows_that_are_not_visible_are_not_decoded(qtbot, app, settings, tmp_path):
    many = tmp_path / "many"
    for i in range(300):
        make_image(many / f"{i:03}.png", "red", (4 + i % 20, 4 + i // 20))
    app.index(IndexOptions(paths=[many]))
    app.db.close()
    w = MainWindow(app, settings)
    qtbot.addWidget(w)
    w.resize(900, 600)
    w.show()
    qtbot.waitExposed(w)
    w.search_bar.limit_spin.setValue(300)
    search(qtbot, w, "red", SearchMode.SEMANTIC, expect=300)
    qtbot.waitUntil(lambda: (w.results_view.viewport().update(), len(w.thumbnails) > 0)[1], timeout=WAIT)
    qtbot.waitUntil(lambda: w.runner.active_count == 0, timeout=WAIT)
    assert 0 < len(w.thumbnails) < 100  # a screenful, not all 300


def test_thumbnails_follow_the_device_pixel_ratio(qtbot, window, tmp_path):
    big = make_image(tmp_path / "big.png", "blue", (800, 400))
    loader = window.thumbnails
    box = loader.size
    for dpr in (1.0, 1.5, 2.0):  # 1.5: Wayland fractional scaling
        loader.set_device_pixel_ratio(dpr)
        assert loader.pixmap(str(big)) is None  # queued
        qtbot.waitUntil(lambda: loader.is_cached(str(big)), timeout=WAIT)
        pixmap = loader.pixmap(str(big))
        assert pixmap.devicePixelRatio() == dpr
        assert pixmap.width() == round(box.width() * dpr)             # device pixels: sharp at this scale
        assert pixmap.deviceIndependentSize().width() == pytest.approx(box.width(), abs=1)  # same logical size


def test_thumbnail_generation_drops_stale_results(qtbot, window, tmp_path):
    loader = window.thumbnails
    path, image = decode_thumbnail(str(make_image(tmp_path / "x.png", "red", (50, 50))), 100, 100, 1.0)
    assert isinstance(image, QImage) and image.size() == QSize(50, 50)  # never enlarged
    stale = loader.generation
    loader.invalidate()
    loader.on_decoded(stale, (path, image))
    assert not loader.is_cached(path)
    loader.on_decoded(loader.generation, (path, image))
    assert loader.is_cached(path)

    missing = str(tmp_path / "gone.png")
    assert loader.pixmap(missing) is None
    qtbot.waitUntil(lambda: loader.is_cached(missing), timeout=WAIT)
    assert loader.pixmap(missing).isNull()  # remembered as unreadable, not retried on every paint


def test_lru_cache_evicts_least_recently_used():
    cache = LruCache(max_cost=30)
    for key in "abc":
        cache.put(key, key.upper(), 10)
    assert cache.get("a") == "A"  # now the most recently used
    cache.put("d", "D", 10)
    assert "b" not in cache and all(k in cache for k in "acd") and cache.cost == 30
    cache.put("a", "A2", 25)  # replacing an entry accounts for its new cost
    assert cache.get("a") == "A2" and len(cache) == 1 and cache.cost == 25
    cache.put("huge", "H", 1000)  # larger than the budget: kept alone rather than thrashing
    assert len(cache) == 1 and cache.get("huge") == "H"


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #

def test_dry_run_index_reports_progress_and_writes_nothing(qtbot, window, app, tmp_path):
    folder = tmp_path / "shots"
    for i in range(120):  # the scan reports every 50 files
        make_image(folder / f"{i:03}.png", "red", (4 + i % 12, 4 + i // 12))
    panel = open_index_panel(window)
    events = []
    panel.progress_reported.connect(events.append)
    panel.set_folder(str(folder))
    panel.dry_run_check.setChecked(True)
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
        assert panel.is_running() and not panel.start_button.isEnabled() and panel.cancel_button.isEnabled()
        assert panel.progress_bar.maximum() == 0  # busy
    report = done.args[0]
    assert report.dry_run and len(report.plan.analyse) == 120
    assert [(e.stage, e.current) for e in events] == [(Stage.SCAN, 50), (Stage.SCAN, 100)]
    assert panel.progress_bar.maximum() > 0 and panel.progress_bar.value() == panel.progress_bar.maximum()
    summary = panel.summary_edit.toPlainText()
    assert summary.startswith("Dry run") and "   120 to analyse (new or changed)" in summary
    assert "     0 excluded folders skipped" in summary  # shown even when there are none
    assert not panel.is_running() and panel.start_button.isEnabled() and not panel.cancel_button.isEnabled()
    assert not app.db_path.exists()  # nothing written, not even an empty index
    assert panel.recent_folders() == []  # a dry run is not remembered as an indexed folder


def test_index_run_updates_progress_stats_and_categories(qtbot, window, app, pics):
    panel = open_index_panel(window)
    events = []
    panel.progress_reported.connect(events.append)
    panel.set_folder(str(pics))
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert done.args[0].analysed == 5
    analyse = [e for e in events if e.stage is Stage.ANALYSE]
    assert [e.current for e in analyse] == [0, 1, 2, 3, 4, 5]
    assert (panel.progress_bar.maximum(), panel.progress_bar.value()) == (5, 5)
    assert panel.summary_edit.toPlainText().startswith("Done. Analysed 5 image(s).")
    assert panel.recent_folders() == [str(pics)]
    qtbot.waitUntil(lambda: window.stats_label.text() == "5 images · 5 with text", timeout=WAIT)
    assert window.search_bar.category_combo.count() == 4
    assert window.model_label.text() == "Model: ready"


def test_stats_and_categories_follow_an_index_run_as_it_goes(qtbot, window, monkeypatch, tmp_path):
    folder = tmp_path / "shots"
    for i in range(20):  # two batches
        make_image(folder / f"{i:02}.png", ("red", "green", "blue")[i % 3], (4 + i, 4))
    real, calls, release = StubEmbedder.images, [], threading.Event()

    def images(self, ims):
        calls.append(1)
        if len(calls) == 2:  # the second batch, its text read: the first one is written by now
            release.wait(5)
        return real(self, ims)

    monkeypatch.setattr(StubEmbedder, "images", images)
    window.overview_pacer.seconds = 0  # not every few seconds: on every image
    panel = open_index_panel(window)
    panel.set_folder(str(folder))
    with qtbot.waitSignal(panel.finished, timeout=WAIT):
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: window.stats_label.text().startswith("16 images"), timeout=WAIT)
        assert panel.is_running() and window.search_bar.category_combo.count() == 4
        release.set()
    qtbot.waitUntil(lambda: window.stats_label.text().startswith("20 images"), timeout=WAIT)


def test_the_same_categories_again_leave_the_open_list_alone(qtbot, indexed_window):
    combo = indexed_window.search_bar.category_combo
    combo.showPopup()
    combo.view().setCurrentIndex(combo.model().index(2, 0))
    indexed_window.search_bar.set_categories([combo.itemData(row) for row in range(1, combo.count())])
    assert combo.view().isVisible() and combo.view().currentIndex().row() == 2
    combo.hidePopup()


def test_cancelling_an_index_run(qtbot, window, app, stubs, tmp_path):
    folder = tmp_path / "shots"
    for i in range(12):
        make_image(folder / f"{i:02}.png", "red", (4 + i, 4))
    started, release = threading.Event(), threading.Event()

    def slow_ocr(image):
        started.set()
        release.wait(5)
        return "text", 0.9

    stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": lambda self, image: slow_ocr(image)})
    panel = open_index_panel(window)
    panel.set_folder(str(folder))
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(started.is_set, timeout=WAIT)  # analysis is under way
        qtbot.mouseClick(panel.cancel_button, Qt.MouseButton.LeftButton)
        assert not panel.cancel_button.isEnabled() and panel.file_label.text() == "Cancelling…"
        release.set()
    report = done.args[0]
    assert report.cancelled and report.analysed == 0
    assert panel.summary_edit.toPlainText().startswith("Cancelled. 0 of 12 image(s)")
    assert not panel.is_running() and panel.start_button.isEnabled() and not panel.cancel_button.isEnabled()
    assert panel.progress_bar.value() < panel.progress_bar.maximum()  # not shown as complete
    assert app.stats().total == 0


def test_cancel_stays_off_once_pressed_when_the_profile_folders_arrive(qtbot, window, stubs, tmp_path):
    folder = tmp_path / "shots"
    make_image(folder / "a.png", "red")
    started, release = threading.Event(), threading.Event()

    def slow_ocr(self, image):
        started.set()
        release.wait(5)
        return "text", 0.9

    stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})
    panel = open_index_panel(window)
    panel.set_folder(str(folder))
    with qtbot.waitSignal(panel.finished, timeout=WAIT):
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(started.is_set, timeout=WAIT)
        qtbot.mouseClick(panel.cancel_button, Qt.MouseButton.LeftButton)
        panel.set_profile_folders([str(folder)])  # as an overview that arrives while the run winds down
        assert not panel.cancel_button.isEnabled() and not panel.start_button.isEnabled()
        release.set()


def test_index_failure_is_shown_not_raised(qtbot, window, tmp_path):
    panel = open_index_panel(window)
    qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert panel.summary_edit.toPlainText() == "Choose a folder first." and not panel.is_running()
    panel.set_folder(str(tmp_path / "nope"))
    with qtbot.waitSignal(panel.failed, timeout=WAIT):
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert panel.summary_edit.toPlainText() == f"Indexing failed: no such file or directory: {tmp_path / 'nope'}"
    assert panel.start_button.isEnabled()


def test_a_run_that_fails_partway_shows_what_it_wrote(qtbot, window, monkeypatch, tmp_path):
    from shotsearch.core import indexer

    folder = tmp_path / "shots"
    for i in range(20):  # two batches
        make_image(folder / f"{i:02}.png", ("red", "green", "blue")[i % 3], (4 + i, 4))
    real, calls = indexer.classify, []

    def classify(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(indexer, "classify", classify)
    panel = open_index_panel(window)
    panel.set_folder(str(folder))
    qtbot.waitUntil(lambda: window.stats_label.text().startswith("0 images"), timeout=WAIT)
    with qtbot.waitSignal(panel.failed, timeout=WAIT):
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert panel.summary_edit.toPlainText() == "Indexing failed: out of memory"
    qtbot.waitUntil(lambda: window.stats_label.text().startswith("16 images"), timeout=WAIT)  # the first batch
    assert window.search_bar.category_combo.count() == 4


# --------------------------------------------------------------------------- #
# lifecycle
# --------------------------------------------------------------------------- #

def test_close_cancels_workers_and_drains_the_pools(qtbot, window, app, stubs, tmp_path):
    folder = tmp_path / "shots"
    for i in range(40):
        make_image(folder / f"{i:02}.png", "red", (4 + i, 4))
    started = threading.Event()
    calls = []

    def slow_ocr(self, image):
        calls.append(1)
        started.set()
        time.sleep(0.02)
        return "text", 0.9

    stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})
    panel = open_index_panel(window)
    panel.set_folder(str(folder))
    reports = []
    panel.finished.connect(reports.append)
    qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(started.is_set, timeout=WAIT)
    window.search_bar.query_edit.setText("x")
    window.search_bar.request_search()

    assert window.close()
    assert all(pool.activeThreadCount() == 0 for pool in window.runner.pools)
    assert window.runner.active_count == 0
    assert len(calls) < 40  # the run was cancelled, not waited out
    done = len(calls)
    qtbot.wait(100)
    assert len(calls) == done  # and nothing is still working in the background
    assert reports == [] or reports[0].cancelled
    assert not window.runner.submit(object(), window.runner.read_pool)  # refuses work after shutdown


def test_settings_are_saved_and_restored(qtbot, app, pics, settings, tmp_path):
    first = MainWindow(app, settings)
    qtbot.addWidget(first)
    first.resize(784, 640)  # within the offscreen platform's 800x800 screen; the window's minimum width wins
    first.show()
    qtbot.waitExposed(first)
    first.splitter.setSizes([700, 300])
    first.search_bar.set_mode(SearchMode.TEXT)
    first.search_bar.limit_spin.setValue(123)
    first.search_bar.whole_words_check.setChecked(True)
    first.index_panel.set_recent_folders([str(pics), str(tmp_path)])
    first.index_action.trigger()
    sizes, size = first.splitter.sizes(), first.size()
    first.close()

    assert settings.contains("window/geometry") and settings.contains("window/splitter")
    second = MainWindow(app, QSettings(settings.fileName(), QSettings.Format.IniFormat))
    qtbot.addWidget(second)
    second.show()
    qtbot.waitExposed(second)
    assert second.size() == size and size.height() == 640
    assert second.splitter.sizes() == sizes
    assert second.search_bar.mode() is SearchMode.TEXT and second.search_bar.limit_spin.value() == 123
    assert second.search_bar.whole_words_check.isChecked()
    assert second.index_panel.recent_folders() == [str(pics), str(tmp_path)]
    assert second.index_panel.folder() == str(pics)
    assert second.index_dock.isVisible()  # the dock was open when the first window closed


def test_status_bar_shows_model_state_and_stats(qtbot, indexed_window, app):
    w = indexed_window
    assert w.model_label.text() == "Model: not loaded"
    assert w.stats_label.text() == "5 images · 5 with text"
    states = []
    w.model_bridge.changed.connect(lambda status: states.append(status.state))
    search(qtbot, w, "red", SearchMode.TEXT)
    assert w.model_label.text() == "Model: not loaded"  # text search needs no model
    search(qtbot, w, "red", SearchMode.SEMANTIC)
    qtbot.waitUntil(lambda: w.model_label.text() == "Model: ready", timeout=WAIT)
    assert states == [ModelState.LOADING, ModelState.READY]
    search(qtbot, w, "blue", SearchMode.SEMANTIC)
    assert states == [ModelState.LOADING, ModelState.READY]  # stays loaded: no second load


# --------------------------------------------------------------------------- #
# categories
# --------------------------------------------------------------------------- #

def set_rows(dialog, categories):
    dialog.set_categories(categories)


def test_categories_dialog_previews_then_applies(qtbot, indexed_window, app):
    w = indexed_window
    dialog = CategoriesDialog(app, w.runner, w)
    dialog.applied.connect(w.on_categories_applied)
    original = app.categories_path.read_text()
    assert dialog.categories() == json.loads(original)
    renamed = {"warm": "a red picture", "greenish": "a green picture", "bluish": "a blue picture"}
    set_rows(dialog, renamed)

    qtbot.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: "would change category" in dialog.preview_edit.toPlainText(), timeout=WAIT)
    text = dialog.preview_edit.toPlainText()
    assert text.startswith("Preview: nothing has been written.")
    assert "  + warm: a red picture" in text and "  - reddish: a red picture" in text
    assert "3 of 5 image(s) would change category." in text and "  reddish -> warm: 3" in text
    assert app.categories_path.read_text() == original  # the preview is a dry run
    assert {c.name for c in app.stats().categories} == {"reddish", "greenish", "bluish"}
    app.db.close()

    with qtbot.waitSignal(dialog.applied, timeout=WAIT):
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        assert not dialog.apply_button.isEnabled()  # busy while it runs
    assert "3 of 5 image(s) changed category." in dialog.preview_edit.toPlainText()
    assert dialog.apply_button.isEnabled()
    assert json.loads(app.categories_path.read_text()) == renamed
    combo = w.search_bar.category_combo
    qtbot.waitUntil(lambda: [combo.itemText(i) for i in range(combo.count())] == [
        "All categories", "bluish", "greenish", "warm"], timeout=WAIT)


def test_dialogs_can_repair_files_that_cannot_be_read(qtbot, indexed_window, app):
    """The dialogs show the defaults when the file is broken; applying must then work."""
    app.categories_path.write_text("{oops")
    dialog = CategoriesDialog(app, indexed_window.runner, indexed_window)
    assert "Showing the built-in categories instead." in dialog.preview_edit.toPlainText()
    dialog.set_categories({"warm": "a red picture", "cold": "a blue picture"})
    with qtbot.waitSignal(dialog.applied, timeout=WAIT):
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
    assert app.categories() == {"warm": "a red picture", "cold": "a blue picture"}
    assert "the old file was kept as" in dialog.preview_edit.toPlainText()

    app.settings_path.write_text("[not settings]")
    settings = settings_dialog(indexed_window, app)
    assert "Showing the defaults instead." in settings.preview_edit.toPlainText()
    settings.device_combo.setCurrentText("cpu")
    with qtbot.waitSignal(settings.applied, timeout=WAIT):
        qtbot.mouseClick(settings.apply_button, Qt.MouseButton.LeftButton)
    assert app.settings().device == "cpu" and "the old file was kept as" in settings.preview_edit.toPlainText()


def test_categories_dialog_rejects_unusable_tables(qtbot, indexed_window, app):
    dialog = CategoriesDialog(app, indexed_window.runner, indexed_window)
    original = app.categories_path.read_text()
    for rows, message in (({"a": ""}, "Row 1 needs both a name and a prompt."),
                          ({}, "At least one category is needed.")):
        set_rows(dialog, rows)
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        assert dialog.preview_edit.toPlainText() == message
    set_rows(dialog, {"a": "one"})
    qtbot.mouseClick(dialog.add_button, Qt.MouseButton.LeftButton)
    for column, text in enumerate(["a", "two"]):
        item = dialog.table.item(1, column)
        assert item is not None
        item.setText(text)
    qtbot.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    assert dialog.preview_edit.toPlainText() == "The name “a” is used twice."
    dialog.table.selectRow(1)
    qtbot.mouseClick(dialog.remove_button, Qt.MouseButton.LeftButton)
    assert dialog.categories() == {"a": "one"}
    assert app.categories_path.read_text() == original and indexed_window.runner.active_count == 0


# --------------------------------------------------------------------------- #
# settings (models)
# --------------------------------------------------------------------------- #

V2 = "stub/model-v2"


def settings_dialog(window, app):
    dialog = SettingsDialog(app, window.runner, window)
    dialog.applied.connect(window.on_settings_applied)
    dialog.set_index_model(DEFAULT_MODEL)
    return dialog


@pytest.fixture
def gated_v2(monkeypatch):
    """Embedding with the V2 stub model blocks until released, so a test can act while it runs."""
    started, release = threading.Event(), threading.Event()
    original = StubEmbedder.images

    def images(self, batch):
        if self.name == V2:
            started.set()
            release.wait(5)
        return original(self, batch)

    monkeypatch.setattr(StubEmbedder, "images", images)
    return started, release


def test_settings_dialog_form_round_trip(qtbot, indexed_window, app):
    dialog = settings_dialog(indexed_window, app)
    assert dialog.settings() == Settings()  # no config.json: the defaults
    assert dialog.ocr_version_combo.currentData() is None
    assert not dialog.ocr_size_combo.isEnabled() and not dialog.ocr_lang_combo.isEnabled()
    assert dialog.index_model_label.text() == f"The index was built with {DEFAULT_MODEL}."

    ocr = {**ocr_model_params("PP-OCRv5", "mobile", "korean"), "Global.max_side_len": 4000}
    dialog.set_settings(Settings(V2, "cpu", ocr))
    assert (dialog.model_combo.currentText(), dialog.device_combo.currentText()) == (V2, "cpu")
    assert (dialog.ocr_version_combo.currentData(), dialog.ocr_size_combo.currentData(),
            dialog.ocr_lang_combo.currentData()) == ("PP-OCRv5", "mobile", "korean")
    assert dialog.ocr_extra_edit.text() == '{"Global.max_side_len": 4000}'
    assert dialog.ocr_size_combo.isEnabled() and dialog.ocr_lang_combo.isEnabled()
    assert dialog.settings() == Settings(V2, "cpu", ocr)

    # every offered model shows as written, not just the first size in its version's list
    for choice in available_ocr_models():
        lang = choice.langs[0]
        chosen = ocr_model_params(choice.version, choice.model_type, lang)
        dialog.set_settings(Settings(V2, "cpu", chosen))
        assert (dialog.ocr_version_combo.currentData(), dialog.ocr_size_combo.currentData(),
                dialog.ocr_lang_combo.currentData()) == (choice.version, choice.model_type, lang)
        assert dialog.settings() == Settings(V2, "cpu", chosen)
    dialog.set_settings(Settings(V2, "cpu", ocr))

    # the lists follow the version: PP-OCRv6 has other sizes; a language is kept if the size has it
    dialog.ocr_version_combo.setCurrentIndex(dialog.ocr_version_combo.findData("PP-OCRv6"))
    sizes = [dialog.ocr_size_combo.itemData(i) for i in range(dialog.ocr_size_combo.count())]
    assert "small" in sizes and "mobile" not in sizes
    assert dialog.settings().ocr["Rec.ocr_version"] == "PP-OCRv6"

    odd = {"Rec.lang_type": "korean"}  # hand-written, not a full model choice: left as written
    dialog.set_settings(Settings(ocr=odd))
    assert dialog.ocr_version_combo.currentData() is None and dialog.settings().ocr == odd

    # valid version, but size or language not in the combo lists: must not be silently overwritten
    for unlisted in (
        ocr_model_params("PP-OCRv5", "nonexistent_size", "en"),
        ocr_model_params("PP-OCRv5", "mobile", "nonexistent_lang"),
    ):
        dialog.set_settings(Settings(ocr=unlisted))
        assert dialog.ocr_version_combo.currentData() is None and dialog.settings().ocr == unlisted

    dialog.ocr_extra_edit.setText("{bad")
    qtbot.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    assert dialog.preview_edit.toPlainText().startswith("The other OCR parameters are not valid JSON")
    assert indexed_window.runner.active_count == 0 and not app.settings_path.exists()


def test_settings_preview_is_a_dry_run(qtbot, indexed_window, app):
    dialog = settings_dialog(indexed_window, app)
    dialog.model_combo.setCurrentText(V2)
    dialog.device_combo.setCurrentText("cpu")
    dialog.ocr_extra_edit.setText('{"Global.max_side_len": 4000}')
    qtbot.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    assert dialog.is_busy()
    qtbot.waitUntil(lambda: not dialog.is_busy(), timeout=WAIT)
    text = dialog.preview_edit.toPlainText()
    assert text.startswith("Preview: nothing has been written.")
    assert f"  embedding_model: (not set)  ->  {V2}" in text and "  device: auto  ->  cpu" in text
    assert f"The index would switch from {DEFAULT_MODEL} to {V2}: 5 image(s) to embed again" in text
    assert "5 image(s) would have text from other OCR settings" in text
    assert not app.settings_path.exists() and app.stats().model == DEFAULT_MODEL
    assert app.models.device == "cpu" and not app.models.is_loaded(V2)  # (the fixture's device) nothing was loaded


def test_settings_apply_writes_the_file_and_reembeds(qtbot, indexed_window, app):
    w = indexed_window
    search(qtbot, w, "green", SearchMode.SEMANTIC)
    dialog = settings_dialog(w, app)
    dialog.model_combo.setCurrentText(V2)
    dialog.device_combo.setCurrentText("cuda")
    with qtbot.waitSignal(dialog.applied, timeout=WAIT) as done:
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        assert dialog.is_busy() and dialog.cancel_button.isEnabled()
    outcome = done.args[0]
    assert outcome.reembed.applied and outcome.reembed.embedded == 5
    assert (dialog.progress_bar.maximum(), dialog.progress_bar.value()) == (5, 5)
    assert f"The index now uses {V2}: embedded 5 image(s)." in dialog.preview_edit.toPlainText()
    assert dialog.index_model_label.text() == f"The index was built with {V2}."
    assert not dialog.is_busy() and not dialog.cancel_button.isEnabled()
    assert app.settings() == Settings(V2, "cuda") and app.stats().model == V2
    assert app.models.device == "cuda" and app.models.is_loaded(V2) and not app.models.is_loaded(DEFAULT_MODEL)
    # the window searched again with the new model, and nothing is pending any more
    qtbot.waitUntil(lambda: w.runner.active_count == 0, timeout=WAIT)
    assert names(w)[0] == "green.png" and "pending" not in w.stats_label.text()


def test_settings_reembed_can_be_cancelled_and_continued(qtbot, indexed_window, app, gated_v2):
    w = indexed_window
    started, release = gated_v2
    dialog = settings_dialog(w, app)
    dialog.model_combo.setCurrentText(V2)
    with qtbot.waitSignal(dialog.applied, timeout=WAIT) as done:
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(started.is_set, timeout=WAIT)
        qtbot.mouseClick(dialog.cancel_button, Qt.MouseButton.LeftButton)
        assert not dialog.cancel_button.isEnabled() and dialog.preview_edit.toPlainText() == "Cancelling…"
        release.set()
    report = done.args[0].reembed
    assert report.cancelled and not report.applied
    assert "Cancelled after 5 image(s). They are kept: Apply again to continue." in dialog.preview_edit.toPlainText()
    assert app.stats().model == DEFAULT_MODEL  # search still on the old model
    assert app.settings().embedding_model == V2  # the file was written: the change is pending
    qtbot.waitUntil(lambda: "model change pending" in w.stats_label.text(), timeout=WAIT)
    assert dialog.apply_button.isEnabled()

    with qtbot.waitSignal(dialog.applied, timeout=WAIT) as done:
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
    report = done.args[0].reembed
    assert report.applied and (report.staged, report.embedded) == (5, 0)  # nothing embedded twice
    assert f"The index now uses {V2}: embedded 5 image(s)." in dialog.preview_edit.toPlainText()
    qtbot.waitUntil(lambda: "pending" not in w.stats_label.text(), timeout=WAIT)


def test_closing_the_settings_dialog_cancels_a_running_reembed(qtbot, indexed_window, app, gated_v2):
    started, release = gated_v2
    dialog = settings_dialog(indexed_window, app)
    dialog.model_combo.setCurrentText(V2)
    with qtbot.waitSignal(dialog.applied, timeout=WAIT) as done:
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(started.is_set, timeout=WAIT)
        dialog.reject()
        release.set()
    assert done.args[0].reembed.cancelled and app.stats().model == DEFAULT_MODEL
    assert not dialog.is_busy()


def test_a_late_result_of_an_earlier_apply_leaves_the_running_one_cancellable(qtbot, indexed_window, app,
                                                                            monkeypatch):
    v3 = "stub/model-v3"
    started = {V2: threading.Event(), v3: threading.Event()}
    release = {V2: threading.Event(), v3: threading.Event()}
    original = StubEmbedder.images

    def images(self, batch):
        if self.name in started:
            started[self.name].set()
            release[self.name].wait(5)
        return original(self, batch)
    monkeypatch.setattr(StubEmbedder, "images", images)

    dialog = settings_dialog(indexed_window, app)
    dialog.model_combo.setCurrentText(V2)
    qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)  # A
    qtbot.waitUntil(started[V2].is_set, timeout=WAIT)
    dialog.reject()  # cancels A; it ends once the model call returns
    dialog.reload()  # opened again: B queues behind A on the write pool
    dialog.model_combo.setCurrentText(v3)
    qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
    with qtbot.waitSignal(dialog.applied, timeout=WAIT):  # A's result arrives while B waits
        release[V2].set()
    qtbot.waitUntil(started[v3].is_set, timeout=WAIT)
    with qtbot.waitSignal(dialog.applied, timeout=WAIT) as done:
        qtbot.mouseClick(dialog.cancel_button, Qt.MouseButton.LeftButton)
        release[v3].set()
    assert done.args[0].reembed.cancelled and app.stats().model == DEFAULT_MODEL


def test_closing_the_window_cancels_a_categories_apply_after_an_invalid_one(qtbot, indexed_window, app,
                                                                          monkeypatch):
    started, release, seen = threading.Event(), threading.Event(), []

    def apply_categories(core, categories, cancel):
        started.set()
        release.wait(5)
        seen.append(cancel.cancelled)
        raise RuntimeError("stopped")
    monkeypatch.setattr("shotsearch.gui.categories_dialog.apply_categories", apply_categories)
    dialog = CategoriesDialog(app, indexed_window.runner, indexed_window)
    qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(started.is_set, timeout=WAIT)
    dialog.reject()  # closing doesn't undo an apply: it keeps running
    dialog.reload()
    set_rows(dialog, {})
    qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)  # refused: nothing starts
    assert dialog.preview_edit.toPlainText() == "At least one category is needed."
    dialog.cancel()  # what closing the window does
    release.set()
    qtbot.waitUntil(lambda: bool(seen), timeout=WAIT)
    assert seen == [True]


def test_settings_action_opens_the_dialog(qtbot, indexed_window):
    w = indexed_window
    assert w.settings_action.shortcut() == QKeySequence("Ctrl+,")
    seen = {}

    def look_and_close():
        dialog = w._settings_dialog
        seen["visible"], seen["label"] = dialog.isVisible(), dialog.index_model_label.text()
        dialog.reject()

    QTimer.singleShot(0, look_and_close)  # runs inside the dialog's exec()
    w.settings_action.trigger()
    assert seen == {"visible": True, "label": f"The index was built with {DEFAULT_MODEL}."}


def test_stale_ocr_shows_in_the_status_bar_and_the_index_panel_redoes_it(qtbot, indexed_window, app, pics, stubs):
    w = indexed_window
    korean = {"Rec.lang_type": "korean"}
    app.write_settings(Settings(ocr=korean))
    w.refresh_overview()
    qtbot.waitUntil(lambda: "5 with text from other OCR settings" in w.stats_label.text(), timeout=WAIT)

    panel = open_index_panel(w)
    panel.set_folder(str(pics))
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:  # a normal run leaves them alone
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert done.args[0].analysed == 0
    panel.redo_ocr_check.setChecked(True)
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert done.args[0].analysed == 5 and stubs.ocr.params == korean
    qtbot.waitUntil(lambda: "OCR settings" not in w.stats_label.text(), timeout=WAIT)


# --------------------------------------------------------------------------- #
# profiles
# --------------------------------------------------------------------------- #

@pytest.fixture
def profile_window(qtbot, stubs, settings, pics, tmp_path):
    """A window on the default profile (empty index) that can switch to `work` (the five pictures).
    Both use the default profile's categories.json."""
    config = tmp_path / "xdg-config" / "shotsearch"
    config.mkdir(parents=True)
    (config / "categories.json").write_text(json.dumps(CATEGORIES))
    create_profile("work")
    earlier = ShotSearch(models=Stubs().manager(), profile=resolve_profile("work"))
    earlier.index(IndexOptions(paths=[pics]))
    earlier.close()
    opener = profile_opener(stubs.manager(), device="cpu")  # as in the real application; cpu like the stubs
    opened = []

    def open_profile(name, db=None):
        core = opener(name, db)
        opened.append(core)
        return core

    window = MainWindow(open_profile(None), settings, open_profile=open_profile)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    qtbot.waitUntil(lambda: window.stats_label.text().startswith("0 images"), timeout=WAIT)
    yield window
    window.close()
    for core in opened:
        core.close()


def profile_actions(window):
    window.on_profile_menu_about_to_show()  # as when the menu opens
    return {a.text(): a for a in window.profile_group.actions()}


def test_profile_menu_switches_the_window_to_another_index(qtbot, profile_window, pics, settings):
    w = profile_window
    actions = profile_actions(w)
    assert list(actions) == ["default", "work"] and actions["default"].isChecked() and not actions["work"].isChecked()
    assert w.new_profile_action in w.profile_menu.actions() and w.profile_menu.isEnabled()
    assert w.windowTitle() == f"shotsearch — {w.core.db_path}"

    actions["work"].trigger()
    assert w.core.profile.label == "work" and w.windowTitle() == f"shotsearch — work: {w.core.db_path}"
    assert profile_actions(w)["work"].isChecked()
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("5 images"), timeout=WAIT)
    assert w.search_bar.category_combo.count() == 4  # the default profile's categories, by fallback
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=1)
    w.results_view.setCurrentIndex(w.results_model.index(0))
    qtbot.waitUntil(lambda: w.detail_pane.text_edit.toPlainText() == "green picture", timeout=WAIT)

    assert w.switch_profile(None)  # back: nothing of the other index is left on screen
    assert w.results_model.rowCount() == 0 and w.detail_pane.current_path() is None
    assert w.detail_pane.text_edit.toPlainText() == ""
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("0 images"), timeout=WAIT)
    assert w.search_bar.category_combo.count() == 1
    search(qtbot, w, "green picture", SearchMode.TEXT, expect=0)
    assert settings.value("profile/last") == "default"

    assert not w.switch_profile("nope") and w.core.profile.label == "default"
    assert w.statusBar().currentMessage() == "no profile 'nope'; there is: default, work"


def test_an_apply_queued_behind_a_write_still_happens_after_a_profile_switch(qtbot, profile_window, tmp_path):
    """It was dropped with the reads: config.json was never written. Now it runs, but its result is
    for the profile the window left, so the window must not act on it (it reopened the new profile)."""
    from shotsearch.gui.workers import Task

    w = profile_window
    default_core = w.core
    release = threading.Event()
    w.runner.submit(Task(0, lambda: release.wait(5)), w.runner.write_pool)  # e.g. an index run finishing

    def apply_and_close():  # runs inside the window's dialog's exec()
        dialog = w._settings_dialog
        dialog.db_edit.setText(str(tmp_path / "elsewhere.db"))
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)  # queued behind it
        dialog.reject()

    QTimer.singleShot(0, apply_and_close)
    w.settings_action.trigger()
    assert w.switch_profile("work")
    work_core = w.core
    applied = []
    w._settings_dialog.applied.connect(applied.append)
    release.set()
    qtbot.waitUntil(lambda: w.runner.active_count == 0, timeout=WAIT)
    qtbot.wait(50)
    assert json.loads(default_core.settings_path.read_text())["db"] == str(tmp_path / "elsewhere.db")
    assert applied == [] and w.core is work_core  # the window stayed as it was


def test_switching_profile_cancels_running_work_without_waiting(qtbot, profile_window, stubs, tmp_path):
    w = profile_window
    folder = tmp_path / "shots"
    for i in range(40):
        make_image(folder / f"{i:02}.png", "red", (4 + i, 4))
    started, calls = threading.Event(), []

    def slow_ocr(self, image):
        calls.append(1)
        started.set()
        time.sleep(0.02)
        return "text", 0.9

    stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})
    panel = open_index_panel(w)
    panel.set_folder(str(folder))
    qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(started.is_set, timeout=WAIT)
    w.search_bar.query_edit.setText("x")
    w.search_bar.request_search()
    default_core = w.core

    assert w.switch_profile("work")
    # the index run was cancelled; it stops after the image it is on, and the switch did not wait for that
    assert not panel.is_running() and panel.start_button.isEnabled()
    qtbot.waitUntil(lambda: w.runner.write_pool.activeThreadCount() == 0, timeout=WAIT)
    assert len(calls) < 40
    assert panel.summary_edit.toPlainText() == ""  # the cancelled run of the other profile reports nothing here
    done = len(calls)
    qtbot.wait(100)
    assert len(calls) == done and w.results_model.rowCount() == 0  # the stale search did not land either
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("5 images"), timeout=WAIT)
    assert default_core.stats().total < 40  # that index kept what was committed, no more
    search(qtbot, w, "red", SearchMode.SEMANTIC, expect=5)  # and the window works on the new profile


def test_switching_profile_does_not_wait_for_a_model_load(qtbot, profile_window, monkeypatch):
    """A model load cannot be cancelled and takes seconds (minutes when it is downloaded). Switching
    profile waited for it on the GUI thread: setting the device took the load lock, and the window
    waited for every running task. Now the switch returns at once; the old index is closed after
    the load, and the result that was waiting for it is dropped."""
    w = profile_window
    assert w.switch_profile("work")  # a profile the window opened itself, so it closes it again
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("5 images"), timeout=WAIT)
    work = w.core
    closed = []
    close = work.close
    monkeypatch.setattr(work, "close", lambda: (closed.append(1), close()))

    loading, release = threading.Event(), threading.Event()
    original_init = StubEmbedder.__init__

    def slow_init(self, *args, **kwargs):
        loading.set()
        release.wait(5)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(StubEmbedder, "__init__", slow_init)
    w.search_bar.set_mode(SearchMode.SEMANTIC)
    w.search_bar.query_edit.setText("red")
    w.search_bar.request_search()  # the first description search loads the model
    qtbot.waitUntil(loading.is_set, timeout=WAIT)

    start = time.monotonic()
    assert w.switch_profile(None)
    assert time.monotonic() - start < 1
    assert w.core.profile.label == "default" and not closed  # the load still runs for the old index
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("0 images"), timeout=WAIT)  # the window carries on

    release.set()
    qtbot.waitUntil(lambda: closed == [1], timeout=WAIT)
    assert w.results_model.rowCount() == 0  # the old index's results did not land
    search(qtbot, w, "red", SearchMode.SEMANTIC, expect=0)  # the loaded model serves the new profile


def test_task_runner_retire_drops_queued_reads_and_reports_when_running_ones_end(qtbot):
    from shotsearch.gui.workers import Task, TaskRunner

    runner = TaskRunner()
    runner.read_pool.setMaxThreadCount(1)
    release, ran, done = threading.Event(), [], []

    def blocking():
        release.wait(5)
        ran.append("running")

    runner.submit(Task(1, blocking), runner.read_pool)
    runner.submit(Task(2, lambda: ran.append("queued")), runner.read_pool)  # one thread: it waits
    qtbot.waitUntil(lambda: runner.read_pool.activeThreadCount() == 1, timeout=WAIT)
    runner.retire(lambda: done.append(1))
    assert runner.active_count == 1 and not done  # the queued one is gone; the running one goes on
    release.set()
    qtbot.waitUntil(lambda: done == [1], timeout=WAIT)
    qtbot.wait(50)
    assert ran == ["running"] and runner.active_count == 0
    runner.retire(lambda: done.append(2))  # nothing running: at once
    assert done == [1, 2]
    runner.shutdown()


def test_task_runner_retire_still_runs_queued_writes_before_reporting(qtbot):
    """A write queued behind an index run (an Apply in a dialog) was dropped by a profile switch:
    categories.json or config.json was silently never written, though closing a dialog doesn't
    undo an apply. Writes the user asked for still happen; long ones are cancelled by their callers."""
    from shotsearch.gui.workers import Task, TaskRunner

    runner = TaskRunner()
    release, ran, done = threading.Event(), [], []
    runner.submit(Task(1, lambda: (release.wait(5), ran.append("running"))), runner.write_pool)
    runner.submit(Task(2, lambda: ran.append("queued")), runner.write_pool)
    qtbot.waitUntil(lambda: runner.write_pool.activeThreadCount() == 1, timeout=WAIT)
    runner.retire(lambda: done.append(1))
    assert runner.active_count == 2 and not done
    release.set()
    qtbot.waitUntil(lambda: done == [1], timeout=WAIT)
    assert ran == ["running", "queued"]
    runner.shutdown()


def test_task_runner_shutdown_still_runs_queued_writes(qtbot):
    from shotsearch.gui.workers import Task, TaskRunner

    runner = TaskRunner()
    release, ran = threading.Event(), []
    runner.submit(Task(1, lambda: (release.wait(5), ran.append("running"))), runner.write_pool)
    runner.submit(Task(2, lambda: ran.append("queued")), runner.write_pool)
    qtbot.waitUntil(lambda: runner.write_pool.activeThreadCount() == 1, timeout=WAIT)
    threading.Timer(0.1, release.set).start()
    assert runner.shutdown()
    assert ran == ["running", "queued"] and runner.active_count == 0


def test_new_profile_from_the_menu(qtbot, profile_window, monkeypatch):
    w = profile_window
    answers = iter([("bad name!", True), ("fresh", True), ("", False)])
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: next(answers))
    w.new_profile_action.trigger()
    assert w.core.profile.label == "default" and "not a usable profile name" in w.statusBar().currentMessage()
    w.new_profile_action.trigger()
    assert w.core.profile.label == "fresh" and list_profiles() == ["fresh", "work"]
    assert list(profile_actions(w)) == ["default", "fresh", "work"] and profile_actions(w)["fresh"].isChecked()
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("0 images"), timeout=WAIT)
    w.new_profile_action.trigger()  # cancelled dialog: nothing happens
    assert w.core.profile.label == "fresh"


def test_index_panel_remembers_a_folder_and_indexes_all_profile_folders(qtbot, profile_window, pics):
    w = profile_window
    panel = open_index_panel(w)
    assert not panel.all_folders_check.isEnabled() and panel.remember_check.isEnabled()
    panel.set_folder(str(pics))
    panel.remember_check.setChecked(True)
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    assert done.args[0].analysed == 5
    assert w.core.settings().folders == (str(pics),)  # written to the profile's config.json
    qtbot.waitUntil(panel.all_folders_check.isEnabled, timeout=WAIT)
    assert panel.all_folders_check.text() == "&All of this profile's folders (1)"

    panel.set_folder("")
    panel.all_folders_check.setChecked(True)
    assert not panel.folder_combo.isEnabled() and not panel.remember_check.isEnabled()
    with qtbot.waitSignal(panel.finished, timeout=WAIT) as done:
        qtbot.mouseClick(panel.start_button, Qt.MouseButton.LeftButton)
    report = done.args[0]
    assert report.plan.unchanged == 5 and [str(r) for r in report.plan.roots] == [str(pics)]
    assert w.core.settings().folders == (str(pics),)  # not added twice


def test_settings_dialog_locations_reopen_the_profile(qtbot, profile_window, pics, tmp_path):
    w = profile_window
    dialog = settings_dialog(w, w.core)
    assert dialog.db_edit.text() == "" and dialog.folders_list.count() == 0
    dialog.db_edit.setText(str(tmp_path / "moved.db"))
    dialog.add_folder(str(pics))
    dialog.add_folder(str(pics))  # twice: listed once
    assert dialog.settings().folders == (str(pics),) and dialog.settings().db == str(tmp_path / "moved.db")
    dialog.add_excluded(str(pics / "sub"))
    dialog.add_excluded(str(pics / "sub"))
    assert dialog.settings().exclude == (str(pics / "sub"),)

    qtbot.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not dialog.is_busy(), timeout=WAIT)
    assert "The profile would be reopened on that index file." in dialog.preview_edit.toPlainText()
    assert not w.core.settings_path.exists()

    with qtbot.waitSignal(dialog.applied, timeout=WAIT):
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
    assert w.core.db_path == tmp_path / "moved.db" and w.core.profile.is_default  # same profile, new index file
    assert json.loads(w.core.settings_path.read_text())["folders"] == [str(pics)]
    assert json.loads(w.core.settings_path.read_text())["exclude"] == [str(pics / "sub")]
    qtbot.waitUntil(lambda: w.index_panel.all_folders_check.isEnabled(), timeout=WAIT)
    dialog.folders_list.setCurrentRow(0)
    qtbot.mouseClick(dialog.remove_folder_button, Qt.MouseButton.LeftButton)
    assert dialog.folders_list.count() == 0
    dialog.reload()
    assert dialog.excluded_list.count() == 1
    dialog.excluded_list.setCurrentRow(0)
    qtbot.mouseClick(dialog.remove_excluded_button, Qt.MouseButton.LeftButton)
    assert dialog.excluded_list.count() == 0 and dialog.settings().exclude == ()


def test_changing_the_index_file_in_the_modal_settings_dialog(qtbot, profile_window, tmp_path):
    """Through File > Settings, i.e. inside the dialog's exec(): the window used to delete the
    dialog (to reopen the profile) while that exec() was still running."""
    w = profile_window
    seen = {}

    def apply_inside_the_dialog():
        dialog = w._settings_dialog
        seen["dialog"] = dialog
        dialog.db_edit.setText(str(tmp_path / "moved.db"))
        qtbot.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)

    def safety_net():  # if the dialog is still open after this long, the test fails rather than hangs
        dialog = w._settings_dialog
        if dialog is not None and dialog.isVisible():
            seen["stuck"] = True
            dialog.reject()

    safety = QTimer(w)  # stopped below: it must not fire later, during another test
    safety.setSingleShot(True)
    safety.timeout.connect(safety_net)
    safety.start(4000)
    QTimer.singleShot(0, apply_inside_the_dialog)
    w.settings_action.trigger()  # returns when the dialog's exec() ends
    safety.stop()
    qtbot.waitUntil(lambda: w.core.db_path == tmp_path / "moved.db", timeout=WAIT)
    assert "stuck" not in seen and seen["dialog"].isHidden()  # closed once the profile was reopened
    assert w.statusBar().currentMessage() == f"Now using {tmp_path / 'moved.db'}"
    qtbot.waitUntil(lambda: w.stats_label.text().startswith("0 images"), timeout=WAIT)

    def look_and_close():  # opened again: the same dialog, now on the reopened profile
        dialog = w._settings_dialog
        seen["db"] = dialog.db_edit.text()
        dialog.reject()

    QTimer.singleShot(0, look_and_close)
    w.settings_action.trigger()
    assert w._settings_dialog is seen["dialog"] and seen["db"] == str(tmp_path / "moved.db")


def test_switching_profile_repoints_the_dialogs(qtbot, profile_window):
    w = profile_window
    QTimer.singleShot(0, lambda: w._categories_dialog.reject())
    w.categories_action.trigger()
    QTimer.singleShot(0, lambda: w._settings_dialog.reject())
    w.settings_action.trigger()
    dialogs = (w._categories_dialog, w._settings_dialog)
    assert w.switch_profile("work")
    assert (w._categories_dialog, w._settings_dialog) == dialogs  # the same objects, alive
    assert all(d._core is w.core for d in dialogs)


def test_recent_folders_are_per_profile_and_the_last_profile_is_remembered(qtbot, profile_window, settings, tmp_path):
    w = profile_window
    w.index_panel.set_recent_folders(["/default/a", "/default/b"])
    assert w.switch_profile("work")
    assert w.index_panel.recent_folders() == []
    w.index_panel.set_recent_folders(["/work/a"])
    assert w.switch_profile(None) and w.index_panel.recent_folders() == ["/default/a", "/default/b"]
    assert w.switch_profile("work") and w.index_panel.recent_folders() == ["/work/a"]
    w.close()
    assert settings.value("profile/last") == "work"
    assert starting_profile(None, settings) == "work"       # the GUI reopens where it was
    assert starting_profile("other", settings) == "other"   # unless a profile is asked for
    resolve_profile("work").config_dir.rmdir()
    assert starting_profile(None, settings) is None         # a profile that is gone: back to the default


# --------------------------------------------------------------------------- #
# platform
# --------------------------------------------------------------------------- #

def test_platform_prefers_wayland_with_xcb_fallback():
    env = {"WAYLAND_DISPLAY": "wayland-1"}
    configure_platform(env)
    assert env["QT_QPA_PLATFORM"] == "wayland;xcb"
    env = {"WAYLAND_DISPLAY": "wayland-1", "QT_QPA_PLATFORM": "xcb"}
    configure_platform(env)
    assert env["QT_QPA_PLATFORM"] == "xcb"  # an explicit choice wins
    env = {"DISPLAY": ":0"}
    configure_platform(env)
    assert "QT_QPA_PLATFORM" not in env  # no compositor: Qt's own default


def test_the_startup_error_shows_its_message_as_plain_text(qtbot):
    """The message can quote config.json's keys or a profile name: "<b>db</b>" must show as it is."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    from shotsearch.gui.app import show_startup_error

    seen = {}

    def look_and_close():
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        seen["format"], seen["text"] = box.textFormat(), box.text()
        box.close()

    QTimer.singleShot(0, look_and_close)
    show_startup_error("unknown setting(s): <b>db</b>")
    assert seen == {"format": Qt.TextFormat.PlainText, "text": "unknown setting(s): <b>db</b>"}


def test_only_the_wayland_text_input_warnings_are_filtered():
    quiet_known_qt_noise()
    # PySide6's stub asks for bytes, but at run time only a str is accepted
    noisy = QLoggingCategory("qt.qpa.wayland.textinput")  # ty: ignore[invalid-argument-type]
    assert not noisy.isWarningEnabled() and noisy.isCriticalEnabled()
    # the rest of the platform plugin still speaks up
    assert QLoggingCategory("qt.qpa.wayland").isWarningEnabled()  # ty: ignore[invalid-argument-type]


def test_data_that_looks_like_html_is_shown_as_text(qtbot, app, pics, stubs, settings):
    """Qt renders text that merely looks like HTML as rich text: a file named "<b>x</b>.png" showed
    in bold (or its tags vanished) in labels and tool tips."""
    from shotsearch.gui.plain import plain_tooltip
    from shotsearch.gui.settings_dialog import SettingsDialog

    # Windows forbids < and > in a file name, but not an entity, which rich text would turn into "&"
    name = "<b>x</b>.png" if sys.platform != "win32" else "&amp;x.png"
    odd = make_image(pics / name, "blue", (21, 21))
    stubs.ocr.texts[(21, 21)] = "<i>italic?</i>"
    app.index(IndexOptions(paths=[pics]))
    window = MainWindow(app, settings)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    search(qtbot, window, "italic", SearchMode.TEXT, expect=1)
    tooltip = window.results_model.index(0).data(Qt.ItemDataRole.ToolTipRole)
    assert html.escape(name, quote=False) in tooltip and name not in tooltip  # escaped
    window.results_view.setCurrentIndex(window.results_model.index(0))
    qtbot.waitUntil(lambda: window.detail_pane.text_edit.toPlainText() == "<i>italic?</i>", timeout=WAIT)
    assert window.detail_pane.path_label.text() == str(odd)

    labels = [*window.detail_pane.findChildren(QLabel), window.stats_label, window.model_label,
              window.index_panel.file_label, SettingsDialog(app, window.runner, window).index_model_label]
    data_labels = [label for label in labels if label.parent() is not None and label.text() != "Folder"]
    assert data_labels and all(label.textFormat() == Qt.TextFormat.PlainText for label in data_labels)
    assert plain_tooltip("a\n<b>") == "<p style='white-space:pre-wrap'>a\n&lt;b&gt;</p>"


def test_theme_modes_and_live_switching(qtbot, qapp, app, settings, monkeypatch):
    """Users can follow the OS theme (dark when unknown, e.g. sway without a Qt theme) or pick
    Dark / Light from View > Theme; the choice is applied live and remembered in shotsearch.ini."""
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QProxyStyle

    from shotsearch.gui.theme import (
        DARK_STYLESHEET,
        LIGHT_STYLESHEET,
        SETTINGS_KEY,
        ThemeMode,
        apply_theme,
        resolve_theme,
        saved_theme_mode,
    )

    assert resolve_theme(ThemeMode.SYSTEM, Qt.ColorScheme.Light) == "light"
    assert resolve_theme(ThemeMode.SYSTEM, Qt.ColorScheme.Dark) == "dark"
    assert resolve_theme(ThemeMode.SYSTEM, Qt.ColorScheme.Unknown) == "dark"
    assert resolve_theme(ThemeMode.LIGHT, Qt.ColorScheme.Dark) == "light"
    assert resolve_theme(ThemeMode.DARK, Qt.ColorScheme.Light) == "dark"

    # Missing or invalid values fall back to Follow system
    assert saved_theme_mode(settings) is ThemeMode.SYSTEM
    settings.setValue(SETTINGS_KEY, "not-a-theme")
    assert saved_theme_mode(settings) is ThemeMode.SYSTEM
    settings.remove(SETTINGS_KEY)

    try:
        # Explicit dark and light modes both use our Fusion proxy style with readable contrast
        assert apply_theme(qapp, ThemeMode.DARK) == "dark"
        assert qapp.styleSheet() == DARK_STYLESHEET
        assert qapp.palette().color(QPalette.ColorRole.Window).lightness() < 50
        assert qapp.palette().color(QPalette.ColorRole.WindowText).lightness() > 200

        assert apply_theme(qapp, ThemeMode.LIGHT) == "light"
        assert qapp.styleSheet() == LIGHT_STYLESHEET
        assert qapp.palette().color(QPalette.ColorRole.Window).lightness() > 220
        assert qapp.palette().color(QPalette.ColorRole.WindowText).lightness() < 50

        qapp.setStyleSheet("")
        try:
            style = qapp.style()
            assert isinstance(style, QProxyStyle)
            assert style.baseStyle().name().lower() == "fusion"
        finally:
            assert apply_theme(qapp, ThemeMode.LIGHT) == "light"

        # Switching from View > Theme updates the live app and persists across restarts
        first = MainWindow(app, settings)
        qtbot.addWidget(first)
        assert first.theme_actions[ThemeMode.SYSTEM].isChecked()

        first.theme_actions[ThemeMode.LIGHT].trigger()
        assert qapp.styleSheet() == LIGHT_STYLESHEET
        assert saved_theme_mode(settings) is ThemeMode.LIGHT
        first.close()

        second = MainWindow(app, settings)
        qtbot.addWidget(second)
        assert second.theme_actions[ThemeMode.LIGHT].isChecked()
        assert qapp.styleSheet() == LIGHT_STYLESHEET

        second.theme_actions[ThemeMode.DARK].trigger()
        assert qapp.styleSheet() == DARK_STYLESHEET
        assert saved_theme_mode(settings) is ThemeMode.DARK

        # Live OS color-scheme changes are ignored in explicit Dark/Light modes, and followed in System mode
        os_scheme = [Qt.ColorScheme.Light]
        monkeypatch.setattr(qapp.styleHints(), "colorScheme", lambda: os_scheme[0])
        qapp.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
        assert qapp.styleSheet() == DARK_STYLESHEET

        second.theme_actions[ThemeMode.SYSTEM].trigger()
        assert saved_theme_mode(settings) is ThemeMode.SYSTEM
        assert qapp.styleSheet() == LIGHT_STYLESHEET

        os_scheme[0] = Qt.ColorScheme.Dark
        qapp.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Dark)
        assert qapp.styleSheet() == DARK_STYLESHEET

        # Closing disconnects the window from further OS theme changes
        second.close()
        os_scheme[0] = Qt.ColorScheme.Light
        qapp.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
        assert qapp.styleSheet() == DARK_STYLESHEET
    finally:
        monkeypatch.undo()
        apply_theme(qapp, ThemeMode.SYSTEM)

