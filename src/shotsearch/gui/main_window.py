"""The main window: search bar and results on the left, details on the right, indexing in a dock."""
from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QByteArray, QModelIndex, QSettings, QSize, Qt, Slot
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QInputDialog,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from shotsearch.common.actions import CategoriesOutcome, SettingsOutcome
from shotsearch.common.overview import Overview, OverviewPacer, load_overview
from shotsearch.common.text import model_status_text, stats_text
from shotsearch.core import (
    DEFAULT_PROFILE,
    EmptyQueryError,
    IndexReport,
    ModelStatus,
    ProgressEvent,
    SearchMode,
    SearchQuery,
    SearchResult,
    ShotSearch,
    ShotsearchError,
    create_profile,
    list_profiles,
)
from shotsearch.gui.categories_dialog import CategoriesDialog
from shotsearch.gui.detail_pane import DetailPane
from shotsearch.gui.index_panel import IndexPanel
from shotsearch.gui.opener import open_local
from shotsearch.gui.plain import plain_label, plain_tooltip
from shotsearch.gui.results import ResultsModel, ResultsView
from shotsearch.gui.search_bar import SearchBar
from shotsearch.gui.settings_dialog import SettingsDialog
from shotsearch.gui.theme import SETTINGS_KEY as THEME_SETTINGS_KEY
from shotsearch.gui.theme import ThemeMode, apply_theme, saved_theme_mode
from shotsearch.gui.thumbnails import ThumbnailLoader
from shotsearch.gui.workers import ModelStatusBridge, Task, TaskRunner

THUMBNAIL_SIZE = QSize(176, 176)  # logical pixels


def window_title(core: ShotSearch) -> str:
    profile = "" if core.profile.is_default else f"{core.profile.label}: "
    return f"shotsearch — {profile}{core.db_path}"


OpenProfile = Callable[[str | None], ShotSearch]


class MainWindow(QMainWindow):
    """Owns the widgets, the thread pools and the settings. The `ShotSearch` it is given is the
    caller's; the ones it opens itself when switching profile (through `open_profile`) it closes."""

    def __init__(self, core: ShotSearch, settings: QSettings | None = None, parent: QWidget | None = None, *,
                 open_profile: OpenProfile | None = None):
        super().__init__(parent)
        self._core = core
        self._open_profile = open_profile
        self._opened: list[ShotSearch] = []  # cores this window opened, to close
        self._retired: list[ShotSearch] = []  # left by a profile switch; closed once their tasks are done
        self._settings = settings if settings is not None else QSettings()
        self._search_request = 0    # newest search; results of older ones are dropped
        self._overview_request = 0
        self.overview_pacer = OverviewPacer()
        self._categories_dialog: CategoriesDialog | None = None
        self._settings_dialog: SettingsDialog | None = None
        self._index_model: str | None = None  # from the last overview
        self._theme_mode = ThemeMode.SYSTEM
        self._applying_theme = False
        self.setWindowTitle(window_title(core))
        self.resize(1200, 760)

        self.runner = TaskRunner(self)
        self.thumbnails = ThumbnailLoader(self.runner, THUMBNAIL_SIZE, self)
        self.results_model = ResultsModel(self.thumbnails, self)

        # -- central area: [search bar over results] | details -------------------
        self.search_bar = SearchBar(self)
        self.results_view = ResultsView(self.results_model, self.thumbnails, self)
        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 4, 4, 4)
        left_layout.setSpacing(6)
        left_layout.addWidget(self.search_bar)
        left_layout.addWidget(self.results_view, 1)
        self.detail_pane = DetailPane(core, self.runner, self)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.addWidget(left)
        self.splitter.addWidget(self.detail_pane)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)

        # -- indexing, in a dock that Ctrl+I brings up ----------------------------
        self.index_panel = IndexPanel(core, self.runner, self)
        self.index_dock = QDockWidget("Index", self)
        self.index_dock.setObjectName("indexDock")  # saveState() identifies docks by name
        self.index_dock.setWidget(self.index_panel)
        self.index_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.index_dock)
        self.index_dock.hide()

        # -- status bar: transient messages left, model state and index stats right
        self.model_label = plain_label(self)
        self.stats_label = plain_label(self)
        self.statusBar().addPermanentWidget(self.stats_label)
        self.statusBar().addPermanentWidget(self.model_label)

        self._create_actions()
        self._create_menus()

        self.search_bar.search_requested.connect(self.on_search_requested)
        self.results_view.selectionModel().currentChanged.connect(self.on_current_result_changed)
        self.results_view.activated.connect(self.on_result_activated)
        self.results_model.modelReset.connect(self.on_results_reset)
        self.detail_pane.message.connect(self.on_status_message)
        self.index_panel.finished.connect(self.on_index_finished)
        self.index_panel.failed.connect(self.on_index_failed)
        self.index_panel.progress_reported.connect(self.on_index_progress)

        self.model_bridge = ModelStatusBridge(core.models, self)
        self.model_bridge.changed.connect(self.on_model_status_changed)
        self.on_model_status_changed(self.model_bridge.current())

        self._restore_settings()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.styleHints().colorSchemeChanged.connect(self.on_system_color_scheme_changed)
        self.refresh_overview()
        self.search_bar.focus_query()

    # -- construction --------------------------------------------------------- #

    def _create_actions(self):
        self.find_action = QAction("&Find", self)
        self.find_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Find))  # Ctrl+F
        self.find_action.triggered.connect(self.on_find_triggered)

        self.index_action = QAction("&Index a folder…", self)
        self.index_action.setShortcut(QKeySequence("Ctrl+I"))
        self.index_action.triggered.connect(self.on_index_triggered)

        self.categories_action = QAction("Edit &categories…", self)
        self.categories_action.triggered.connect(self.on_categories_triggered)

        self.settings_action = QAction("&Settings…", self)
        self.settings_action.setShortcut(QKeySequence("Ctrl+,"))
        self.settings_action.triggered.connect(self.on_settings_triggered)

        self.quit_action = QAction("&Quit", self)
        self.quit_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Quit))
        self.quit_action.triggered.connect(self.on_quit_triggered)

        # Ctrl+C copies the path only while the results have the focus, so it still
        # copies selected text in the OCR text box and the search field.
        self.copy_path_action = QAction("&Copy path", self.results_view)
        self.copy_path_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        self.copy_path_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.copy_path_action.triggered.connect(self.on_copy_path_triggered)

        self.open_folder_action = QAction("Open in file &manager", self.results_view)
        self.open_folder_action.triggered.connect(self.on_open_folder_triggered)

        # also the grid's context menu (ActionsContextMenu)
        self.results_view.addAction(self.copy_path_action)
        self.results_view.addAction(self.open_folder_action)
        self.addAction(self.find_action)
        self.addAction(self.index_action)

    def _create_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.index_action)
        file_menu.addAction(self.categories_action)
        file_menu.addAction(self.settings_action)
        file_menu.addSeparator()
        file_menu.addAction(self.quit_action)
        edit_menu = self.menuBar().addMenu("&Edit")
        edit_menu.addAction(self.find_action)
        edit_menu.addAction(self.copy_path_action)
        edit_menu.addAction(self.open_folder_action)
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.index_dock.toggleViewAction())
        view_menu.addSeparator()
        self.theme_menu = view_menu.addMenu("&Theme")
        self.theme_group = QActionGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_actions: dict[ThemeMode, QAction] = {}
        for mode, label in (
            (ThemeMode.SYSTEM, "Follow &system"),
            (ThemeMode.DARK, "&Dark"),
            (ThemeMode.LIGHT, "&Light"),
        ):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setData(mode.value)
            self.theme_group.addAction(action)
            self.theme_menu.addAction(action)
            self.theme_actions[mode] = action
        self.theme_group.triggered.connect(self.on_theme_chosen)
        # filled each time it opens: profiles can be created outside the window too
        self.profile_menu = self.menuBar().addMenu("&Profile")
        self.profile_group = QActionGroup(self)
        self.profile_group.setExclusive(True)
        self.new_profile_action = QAction("&New profile…", self)
        self.new_profile_action.triggered.connect(self.on_new_profile_triggered)
        self.profile_menu.aboutToShow.connect(self.on_profile_menu_about_to_show)
        self.profile_group.triggered.connect(self.on_profile_chosen)
        self.profile_menu.setEnabled(self._open_profile is not None)
        self.on_profile_menu_about_to_show()

    # -- settings ------------------------------------------------------------- #

    def _restore_settings(self):
        s = self._settings
        self._theme_mode = saved_theme_mode(s)
        self.theme_actions[self._theme_mode].setChecked(True)
        self._apply_current_theme()
        for key, restore in (("window/geometry", self.restoreGeometry), ("window/state", self.restoreState),
                             ("window/splitter", self.splitter.restoreState),
                             ("window/detailSplitter", self.detail_pane.splitter.restoreState)):
            value = s.value(key)
            if isinstance(value, QByteArray) and not value.isEmpty():
                restore(value)
        self._restore_recent_folders()
        try:
            self.search_bar.set_mode(SearchMode(s.value("search/mode", SearchMode.HYBRID.value)))
            self.search_bar.limit_spin.setValue(int(str(s.value("search/limit", self.search_bar.limit_spin.value()))))
            self.search_bar.whole_words_check.setChecked(str(s.value("search/wholeWords", "false")).lower() == "true")
        except (TypeError, ValueError):
            pass  # a settings file from somewhere else: keep the defaults

    def _folders_key(self) -> str:
        """Recent folders are kept per profile; the default profile keeps the key it always had."""
        profile = self._core.profile
        return "index/folders" if profile.is_default else f"profiles/{profile.label}/folders"

    def _restore_recent_folders(self):
        folders = self._settings.value(self._folders_key(), [])
        if isinstance(folders, str):  # QSettings returns a one-element list as a plain string
            folders = [folders]
        elif not isinstance(folders, list):  # nothing saved, or a settings file from somewhere else
            folders = []
        self.index_panel.set_recent_folders([f for f in folders if isinstance(f, str) and f])

    def _save_settings(self):
        s = self._settings
        s.setValue("window/geometry", self.saveGeometry())
        s.setValue("window/state", self.saveState())
        s.setValue("window/splitter", self.splitter.saveState())
        s.setValue("window/detailSplitter", self.detail_pane.splitter.saveState())
        s.setValue(self._folders_key(), self.index_panel.recent_folders())
        s.setValue("profile/last", self._core.profile.label)
        s.setValue("search/mode", self.search_bar.mode().value)
        s.setValue("search/limit", self.search_bar.limit_spin.value())
        s.setValue("search/wholeWords", self.search_bar.whole_words_check.isChecked())
        s.setValue(THEME_SETTINGS_KEY, self._theme_mode.value)
        s.sync()

    # -- profiles ------------------------------------------------------------- #

    @property
    def core(self) -> ShotSearch:
        """The index the window is on right now."""
        return self._core

    def switch_profile(self, name: str | None) -> bool:
        """Put the window on another profile (or reopen the current one, after its index file
        was changed). Running work is cancelled but not waited for: a model load cannot be cancelled
        and takes seconds (minutes when downloaded). Its results are dropped by request id, and the old
        index is closed once its tasks are done. False if the profile cannot be opened."""
        if self._open_profile is None:
            return False
        try:
            core = self._open_profile(name)
        except ShotsearchError as e:
            self.statusBar().showMessage(str(e))
            return False
        self._settings.setValue(self._folders_key(), self.index_panel.recent_folders())
        # stop everything that still uses the old index; results that arrive later are stale
        self._search_request += 1
        self._overview_request += 1
        self.index_panel.cancel()

        old, self._core = self._core, core
        self._opened.append(core)
        if old in self._opened:
            self._opened.remove(old)
            self._retired.append(old)
            self.runner.retire(functools.partial(self._close_retired, old))
        else:
            self.runner.retire()  # the caller opened it and closes it
        self.detail_pane.set_core(core)
        self.index_panel.set_core(core)
        for dialog in (self._categories_dialog, self._settings_dialog):  # re-pointed, never deleted: one of
            if dialog is not None:                                       # them may be the caller, in exec()
                dialog.set_core(core)
        self.results_model.set_results([])
        self.thumbnails.invalidate()
        self.search_bar.set_categories([])
        self._index_model = None
        self.stats_label.clear()
        self.setWindowTitle(window_title(core))
        self._restore_recent_folders()
        self._settings.setValue("profile/last", core.profile.label)
        self.statusBar().showMessage(f"Profile: {core.profile.label}", 3000)
        self.refresh_overview()
        return True

    def _close_retired(self, core: ShotSearch):
        if core in self._retired:
            self._retired.remove(core)
            core.close()

    @Slot()
    def on_profile_menu_about_to_show(self):
        for action in self.profile_group.actions():
            self.profile_group.removeAction(action)
            action.deleteLater()
        self.profile_menu.clear()
        for name in (DEFAULT_PROFILE, *list_profiles()):
            action = QAction(name, self.profile_group)
            action.setCheckable(True)
            action.setChecked(name == self._core.profile.label)
            self.profile_menu.addAction(action)
        self.profile_menu.addSeparator()
        self.profile_menu.addAction(self.new_profile_action)

    @Slot(QAction)
    def on_profile_chosen(self, action: QAction):
        if action.text() != self._core.profile.label:
            self.switch_profile(action.text())
        self.on_profile_menu_about_to_show()  # the check mark follows what is actually open

    @Slot()
    def on_new_profile_triggered(self):
        name, ok = QInputDialog.getText(self, "New profile", "Name (letters, digits, '.', '_' and '-'):")
        if not ok or not name.strip():
            return
        try:
            create_profile(name.strip())
        except ShotsearchError as e:
            self.statusBar().showMessage(str(e))
            return
        self.switch_profile(name.strip())
        self.on_profile_menu_about_to_show()

    # -- background requests -------------------------------------------------- #

    def refresh_overview(self):
        """Reload the index stats and the category list (start-up, after indexing or recategorizing)."""
        self._overview_request += 1
        task = Task(self._overview_request, functools.partial(load_overview, self._core))
        task.signals.finished.connect(self.on_overview_loaded)
        task.signals.failed.connect(self.on_overview_failed)
        self.runner.submit(task, self.runner.read_pool)

    def search(self, query: SearchQuery):
        self._search_request += 1
        self.statusBar().showMessage("Searching…")
        task = Task(self._search_request, functools.partial(self._core.search, query))
        task.signals.finished.connect(self.on_search_finished)
        task.signals.failed.connect(self.on_search_failed)
        self.runner.submit(task, self.runner.read_pool)

    # -- slots: search and results --------------------------------------------- #

    @Slot(object)
    def on_search_requested(self, query: SearchQuery):
        self.search(query)

    @Slot(int, object)
    def on_search_finished(self, request: int, results: list[SearchResult]):
        if request != self._search_request:
            return  # a newer search was started while this one ran
        self.results_model.set_results(results)
        self.statusBar().showMessage(f"{len(results)} result(s)" if results else "No matches")

    @Slot(int, object)
    def on_search_failed(self, request: int, error: Exception):
        if request != self._search_request:
            return
        if isinstance(error, EmptyQueryError):
            self.statusBar().showMessage("Type a query or choose a category")
        elif isinstance(error, ShotsearchError):
            self.statusBar().showMessage(str(error))
        else:
            self.statusBar().showMessage(f"Search failed: {type(error).__name__}: {error}")

    @Slot()
    def on_results_reset(self):
        self.detail_pane.show_result(None)

    @Slot(QModelIndex, QModelIndex)
    def on_current_result_changed(self, current: QModelIndex, _previous: QModelIndex):
        self.detail_pane.show_result(self.results_model.result_at(current))

    @Slot(QModelIndex)
    def on_result_activated(self, index: QModelIndex):
        result = self.results_model.result_at(index)  # double click or Enter: open the image itself
        if result and not open_local(result.path):
            self.statusBar().showMessage(f"Could not open {result.path}")

    @Slot()
    def on_copy_path_triggered(self):
        result = self.results_view.current_result()
        if result:
            QGuiApplication.clipboard().setText(result.path)
            self.statusBar().showMessage("Copied path", 3000)

    @Slot()
    def on_open_folder_triggered(self):
        result = self.results_view.current_result()
        if result:
            folder = Path(result.path).parent
            if not open_local(str(folder)):
                self.statusBar().showMessage(f"Could not open {folder}")

    # -- slots: actions --------------------------------------------------------- #

    @Slot()
    def on_find_triggered(self):
        self.search_bar.focus_query()

    @Slot()
    def on_index_triggered(self):
        self.index_dock.show()
        self.index_dock.raise_()
        self.index_panel.focus_folder()

    @Slot()
    def on_categories_triggered(self):
        if self._categories_dialog is None:
            self._categories_dialog = CategoriesDialog(self._core, self.runner, self)
            self._categories_dialog.applied.connect(self.on_categories_applied)
        self._categories_dialog.reload()
        self._categories_dialog.exec()

    @Slot()
    def on_settings_triggered(self):
        if self._settings_dialog is None:
            self._settings_dialog = SettingsDialog(self._core, self.runner, self)
            self._settings_dialog.applied.connect(self.on_settings_applied)
        self._settings_dialog.reload()
        self._settings_dialog.set_index_model(self._index_model)
        self._settings_dialog.exec()

    @Slot()
    def on_quit_triggered(self):
        self.close()

    # -- slots: things that change the index ------------------------------------ #

    @Slot(object)
    def on_index_finished(self, report: IndexReport):
        if report.dry_run:
            return
        self.thumbnails.invalidate()  # files may have changed under the same path
        self.results_view.viewport().update()
        self.refresh_overview()
        if self.search_bar.has_query():
            self.search_bar.request_search()  # show the results as the index now has them

    @Slot(object)
    def on_index_failed(self, _error: Exception):
        self.refresh_overview()  # the batches written before the failure are in the index

    @Slot(object)
    def on_index_progress(self, event: ProgressEvent):
        if self.overview_pacer.due(event):
            self.refresh_overview()  # what the run has written so far

    @Slot(object)
    def on_categories_applied(self, _outcome: CategoriesOutcome):
        self.refresh_overview()
        if self.search_bar.has_query():
            self.search_bar.request_search()

    @Slot(object)
    def on_settings_applied(self, outcome: SettingsOutcome):
        if "db" in outcome.diff.changed and not outcome.diff.dry_run and self._open_profile is not None:
            # the index file changed: close the dialog (it showed the old index), reopen on the new one
            if self._settings_dialog is not None and self._settings_dialog.isVisible():
                self._settings_dialog.done(QDialog.DialogCode.Accepted)
            if self.switch_profile(self._core.profile.name):
                self.statusBar().showMessage(f"Now using {self._core.db_path}", 5000)
            return
        self.refresh_overview()
        if outcome.reembed is not None and outcome.reembed.applied and self.search_bar.has_query():
            self.search_bar.request_search()  # the results as the new model ranks them

    @Slot(int, object)
    def on_overview_loaded(self, request: int, overview: Overview):
        if request != self._overview_request:
            return
        st = overview.stats
        pending = overview.pending
        self._index_model = pending.index_model if pending else st.model
        self.stats_label.setText(stats_text(overview))
        self.stats_label.setToolTip(plain_tooltip(overview.problem or f"{st.db_path}\nmodel: {st.model or '-'}"))
        self.search_bar.set_categories(overview.categories)
        self.index_panel.set_profile_folders(overview.folders)

    @Slot(int, object)
    def on_overview_failed(self, request: int, error: Exception):
        if request == self._overview_request:
            self.stats_label.setText("index unreadable")
            self.stats_label.setToolTip(plain_tooltip(str(error)))

    @Slot(object)
    def on_model_status_changed(self, status: ModelStatus):
        self.model_label.setText(model_status_text(status))
        self.model_label.setToolTip(plain_tooltip(status.message or (status.model or "")))

    @Slot(str)
    def on_status_message(self, text: str):
        self.statusBar().showMessage(text, 3000)

    def _apply_current_theme(self):
        if self._applying_theme:
            return
        app = QApplication.instance()
        if not isinstance(app, QApplication):
            return
        self._applying_theme = True
        try:
            apply_theme(app, self._theme_mode)
        finally:
            self._applying_theme = False
        self.results_view.viewport().update()
        self.detail_pane.preview.update()

    @Slot(QAction)
    def on_theme_chosen(self, action: QAction):
        try:
            mode = ThemeMode(str(action.data()))
        except ValueError:
            return
        if mode is self._theme_mode:
            return
        self._theme_mode = mode
        self._settings.setValue(THEME_SETTINGS_KEY, mode.value)
        self._apply_current_theme()

    @Slot(object)
    def on_system_color_scheme_changed(self, _scheme: object):
        if self._theme_mode is ThemeMode.SYSTEM:
            self._apply_current_theme()

    # -- shutdown --------------------------------------------------------------- #

    def closeEvent(self, event: QCloseEvent):
        """Save the layout, stop the workers and wait for them, so that no thread is still
        inside the core (or about to emit into deleted widgets) when the window goes away."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            try:
                app.styleHints().colorSchemeChanged.disconnect(self.on_system_color_scheme_changed)
            except (RuntimeError, TypeError):
                pass
        self._save_settings()
        self._search_request += 1      # whatever still arrives is stale
        self._overview_request += 1
        self.index_panel.cancel()
        for dialog in (self._categories_dialog, self._settings_dialog):
            if dialog is not None:
                dialog.cancel()
        self.hide()  # the wait below can take a moment (an OCR batch, a model load): don't look hung
        self.runner.shutdown()
        self.model_bridge.stop()
        for core in (*self._opened, *self._retired):
            core.close()
        self._opened.clear()
        self._retired.clear()
        event.accept()
        super().closeEvent(event)
