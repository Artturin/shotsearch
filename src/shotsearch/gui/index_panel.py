"""The index panel: pick a folder, optionally as a dry run, watch progress, cancel, read the summary."""
from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from shotsearch.core import CancelToken, IndexOptions, IndexReport, ProgressEvent, ShotSearch, Stage
from shotsearch.gui.workers import Task, TaskRunner

MAX_RECENT_FOLDERS = 10


def run_index(core: ShotSearch, opts: IndexOptions, *, dry_run: bool, remember: bool, cancel: CancelToken,
              progress=None) -> IndexReport:
    """Index, then (if asked, and the run was a real one) add the folder to the profile's "folders".
    Runs on the writer thread."""
    report = core.index(opts, dry_run=dry_run, progress=progress, cancel=cancel)
    if remember and not dry_run and report.plan is not None and opts.paths:
        settings = core.settings()
        new = [str(p) for p in opts.paths if str(p) not in settings.folders]
        if new:
            core.write_settings(replace(settings, folders=(*settings.folders, *new)))
    return report


def summarize(report: IndexReport, keep_missing: bool) -> str:
    """The outcome of an index run in words, for the summary box."""
    plan = report.plan
    if plan is None:
        return "Cancelled while scanning. Nothing was changed."
    missing = "kept" if keep_missing else "removed from the index"
    lines = [
        f"{len(plan.analyse):6} to analyse (new or changed)",
        f"{len(plan.moved):6} moved or renamed (analysis reused)",
        f"{plan.duplicates:6} duplicates (analysis copied)",
        f"{len(plan.touched):6} touched (same content, new date)",
        f"{len(plan.missing):6} missing from disk ({missing})",
        f"{plan.unchanged:6} unchanged",
    ]
    if report.dry_run:
        head = "Dry run: this is what indexing would do. Nothing was written."
        if plan.analyse:
            lines.append(f"Would load OCR and {plan.model} to analyse {len(plan.analyse)} image(s).")
    elif report.cancelled:
        head = (f"Cancelled. {report.analysed} of {len(plan.analyse)} image(s) were analysed and are kept; "
                "run it again to continue.")
    else:
        head = f"Done. Analysed {report.analysed} image(s)."
    if report.errors:
        lines.append(f"{report.errors} image(s) failed; tick “Retry failed” to try them again.")
    lines += plan.warnings
    return "\n".join([head, *lines])


class IndexPanel(QWidget):
    """Runs `ShotSearch.index` on the writer thread and shows its progress."""

    finished = Signal(object)           # IndexReport, after every run (also dry runs and cancelled ones)
    failed = Signal(object)             # the exception, if the run could not be carried out
    progress_reported = Signal(object)  # each ProgressEvent, re-emitted on the GUI thread

    def __init__(self, core: ShotSearch, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self._core = core
        self._runner = runner
        self._run = 0  # id of the newest run: progress and results of older ones are ignored
        self._cancel: CancelToken | None = None
        self._keep_missing = False
        self._current_file = ""

        self.folder_combo = QComboBox(self)
        self.folder_combo.setEditable(True)
        self.folder_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.folder_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.folder_combo.lineEdit().setPlaceholderText("Folder with screenshots or memes")
        self.browse_button = QPushButton("&Browse…", self)

        self.dry_run_check = QCheckBox("&Dry run (show what would change, write nothing)", self)
        self.keep_missing_check = QCheckBox("&Keep entries for deleted files", self)
        self.retry_errors_check = QCheckBox("&Retry failed", self)
        self.retry_errors_check.setToolTip("Analyse images again that failed in an earlier run")
        self.redo_ocr_check = QCheckBox("Redo &text with the current OCR settings", self)
        self.redo_ocr_check.setToolTip("Analyse images again whose text came from other OCR settings")
        self.all_folders_check = QCheckBox("&All of this profile's folders", self)
        self.all_folders_check.setToolTip("Index every folder listed for this profile (Settings > Locations)")
        self.all_folders_check.setEnabled(False)
        self.remember_check = QCheckBox("Re&member this folder in the profile", self)
        self.remember_check.setToolTip("Add the folder to this profile's folders after indexing it")
        self._profile_folders: list[str] = []

        self.start_button = QPushButton("&Start", self)
        self.cancel_button = QPushButton("&Cancel", self)
        self.cancel_button.setEnabled(False)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.file_label = QLabel(self)  # the file being worked on
        self.file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)  # elide, don't widen
        self.summary_edit = QPlainTextEdit(self)
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setPlaceholderText("The result of the run appears here")
        self.summary_edit.setMinimumHeight(QFontMetrics(self.summary_edit.font()).lineSpacing() * 4)

        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Folder", self))
        folder_row.addWidget(self.folder_combo, 1)
        folder_row.addWidget(self.browse_button)
        options_row = QGridLayout()  # options in two columns, so the panel stays narrow enough to tile
        options_row.addWidget(self.dry_run_check, 0, 0)
        options_row.addWidget(self.keep_missing_check, 1, 0)
        options_row.addWidget(self.retry_errors_check, 0, 1)
        options_row.addWidget(self.redo_ocr_check, 1, 1)
        options_row.addWidget(self.all_folders_check, 2, 0)
        options_row.addWidget(self.remember_check, 2, 1)
        options_row.setColumnStretch(2, 1)
        options_row.addWidget(self.start_button, 0, 3)
        options_row.addWidget(self.cancel_button, 0, 4)

        layout = QGridLayout(self)
        layout.addLayout(folder_row, 0, 0)
        layout.addLayout(options_row, 1, 0)
        layout.addWidget(self.progress_bar, 2, 0)
        layout.addWidget(self.file_label, 3, 0)
        layout.addWidget(self.summary_edit, 4, 0)
        layout.setRowStretch(4, 1)

        self.browse_button.clicked.connect(self.on_browse_clicked)
        self.start_button.clicked.connect(self.on_start_clicked)
        self.cancel_button.clicked.connect(self.on_cancel_clicked)
        self.folder_combo.lineEdit().returnPressed.connect(self.on_start_clicked)
        self.all_folders_check.toggled.connect(self.on_all_folders_toggled)

    # -- state ---------------------------------------------------------------- #

    def is_running(self) -> bool:
        return self._cancel is not None

    def set_core(self, core: ShotSearch):
        """Index into another profile from now on. A run still in flight is cancelled and its
        result ignored; the caller waits for the workers."""
        self.cancel()
        self._core = core
        self._run += 1
        self._cancel = None
        self._set_running(False)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self._show_file("")
        self.summary_edit.clear()
        self.set_profile_folders([])

    def set_profile_folders(self, folders: list[str]):
        """The folders the profile lists in its config.json (the window passes them on from its overview)."""
        self._profile_folders = list(folders)
        self.all_folders_check.setText(f"&All of this profile's folders ({len(folders)})" if folders
                                       else "&All of this profile's folders")
        if not folders:
            self.all_folders_check.setChecked(False)
        self._set_running(self.is_running())  # refresh what is enabled

    def folder(self) -> str:
        return self.folder_combo.currentText().strip()

    def set_folder(self, folder: str):
        self.folder_combo.setEditText(folder)

    def recent_folders(self) -> list[str]:
        return [self.folder_combo.itemText(i) for i in range(self.folder_combo.count())]

    def set_recent_folders(self, folders: list[str]):
        self.folder_combo.clear()
        self.folder_combo.addItems(folders[:MAX_RECENT_FOLDERS])
        self.folder_combo.setCurrentIndex(0 if folders else -1)

    def _remember_folder(self, folder: str):
        folders = [folder, *(f for f in self.recent_folders() if f != folder)]
        self.set_recent_folders(folders)

    def focus_folder(self):
        self.folder_combo.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def cancel(self):
        """Ask the running index, if any, to stop after the image it is working on."""
        if self._cancel is not None:
            self._cancel.cancel()

    def _set_running(self, running: bool):
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        for widget in (self.dry_run_check, self.keep_missing_check, self.retry_errors_check, self.redo_ocr_check):
            widget.setEnabled(not running)
        all_folders = self.all_folders_check.isChecked()
        self.all_folders_check.setEnabled(not running and bool(self._profile_folders))
        for widget in (self.folder_combo, self.browse_button, self.remember_check):
            widget.setEnabled(not running and not all_folders)

    def _show_file(self, text: str):
        self._current_file = text
        metrics = QFontMetrics(self.file_label.font())
        self.file_label.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, max(self.file_label.width(), 80)))
        self.file_label.setToolTip(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._show_file(self._current_file)  # re-elide for the new width

    # -- slots ---------------------------------------------------------------- #

    @Slot()
    def on_browse_clicked(self):
        start = self.folder() or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Folder to index", start)
        if folder:
            self.set_folder(folder)

    @Slot()
    def on_start_clicked(self):
        if self.is_running():
            return
        all_folders = self.all_folders_check.isChecked() and bool(self._profile_folders)
        folder = self.folder()
        if not folder and not all_folders:
            self.summary_edit.setPlainText("Choose a folder first.")
            return
        self._keep_missing = self.keep_missing_check.isChecked()
        # no paths: the core goes through the profile's own folders
        opts = IndexOptions(paths=[] if all_folders else [folder], keep_missing=self._keep_missing,
                            retry_errors=self.retry_errors_check.isChecked(),
                            redo_ocr=self.redo_ocr_check.isChecked())
        self._run += 1
        self._cancel = CancelToken()
        self._set_running(True)
        self.summary_edit.clear()
        self.progress_bar.setRange(0, 0)  # busy until the first progress event says how much there is
        self._show_file("Scanning…")
        task = Task(self._run, functools.partial(
            run_index, self._core, opts, dry_run=self.dry_run_check.isChecked(),
            remember=self.remember_check.isChecked() and not all_folders, cancel=self._cancel), with_progress=True)
        task.signals.progress.connect(self.on_progress)
        task.signals.finished.connect(self.on_finished)
        task.signals.failed.connect(self.on_failed)
        if not self._runner.submit(task, self._runner.write_pool):  # the window is closing
            self._cancel = None
            self._set_running(False)

    @Slot(bool)
    def on_all_folders_toggled(self, _checked: bool):
        self._set_running(self.is_running())

    @Slot()
    def on_cancel_clicked(self):
        if self.is_running():
            self.cancel()
            self.cancel_button.setEnabled(False)
            self._show_file("Cancelling…")

    @Slot(int, object)
    def on_progress(self, run: int, event: ProgressEvent):
        if run != self._run or not self.is_running():
            return
        if event.stage is Stage.SCAN:
            self.progress_bar.setRange(0, 0)
            self._show_file(f"Scanning… {event.current} files  {event.path}")
        elif event.stage is Stage.MODELS:
            self.progress_bar.setRange(0, 0)
            self._show_file("Loading models…")
        elif event.stage is Stage.ANALYSE:
            self.progress_bar.setRange(0, max(event.total, 1))
            self.progress_bar.setValue(event.current)
            if event.path and not self._cancel.cancelled:
                self._show_file(f"{event.current}/{event.total}  {event.path}")
        self.progress_reported.emit(event)

    def _finish(self, text: str, complete: bool):
        self._cancel = None
        self._set_running(False)
        self.progress_bar.setRange(0, max(self.progress_bar.maximum(), 1))  # leave the busy state
        if complete:
            self.progress_bar.setValue(self.progress_bar.maximum())
        self._show_file("")
        self.summary_edit.setPlainText(text)

    @Slot(int, object)
    def on_finished(self, run: int, report: IndexReport):
        if run != self._run:
            return
        self._finish(summarize(report, self._keep_missing), complete=not report.cancelled)
        if report.plan is not None and not report.dry_run and self.folder() and not self.all_folders_check.isChecked():
            self._remember_folder(self.folder())
        self.finished.emit(report)

    @Slot(int, object)
    def on_failed(self, run: int, error: Exception):
        if run != self._run:
            return
        self._finish(f"Indexing failed: {error}", complete=False)
        self.failed.emit(error)
