"""Edit the profile's config.json: embedding model, device, OCR model, and where the index and the
picture folders are. Preview is a dry run; Apply writes the file and, if the embedding model
changed, re-embeds the index."""
from __future__ import annotations

import functools
import json

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from shotsearch.common.actions import SettingsOutcome, apply_settings, preview_settings
from shotsearch.common.text import describe_settings
from shotsearch.core import (
    KNOWN_MODELS,
    CancelToken,
    OcrModelChoice,
    ProgressEvent,
    Settings,
    ShotSearch,
    ShotsearchError,
    Stage,
    available_ocr_models,
    ocr_model_params,
)
from shotsearch.gui.plain import plain_label
from shotsearch.gui.workers import Task, TaskRunner

DEVICES = ("auto", "cpu", "cuda")


class SettingsDialog(QDialog):
    """Which models to use. Closing the dialog cancels a re-embed that is still running."""

    applied = Signal(object)  # SettingsOutcome, whenever config.json was written

    def __init__(self, core: ShotSearch, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self._core = core
        self._runner = runner
        self._request = 0  # newest preview/apply; results of older ones are dropped
        # The applies still running, by request: a late result of an earlier one must not drop the
        # token of the one running now, and closing the window cancels them all.
        self._cancels: dict[int, CancelToken] = {}
        self._apply_cores: dict[int, ShotSearch] = {}  # the index each running apply is for
        self._ocr_choices: list[OcrModelChoice] = available_ocr_models()
        self.setWindowTitle("Settings")
        self.resize(720, 660)

        # -- embedding model and device -------------------------------------------
        self.model_combo = QComboBox(self)
        self.model_combo.setEditable(True)
        self.model_combo.addItems(KNOWN_MODELS)
        line_edit = self.model_combo.lineEdit()
        assert line_edit is not None  # an editable combo box has one
        line_edit.setPlaceholderText("Not set: keep the model the index was built with")
        self.model_combo.setToolTip("A SigLIP model from Hugging Face. Larger ones search better and are slower.")
        self.index_model_label = plain_label(self)
        self.device_combo = QComboBox(self)
        self.device_combo.setEditable(True)
        self.device_combo.addItems(DEVICES)
        self.device_combo.setToolTip("Where the embedding model runs")
        models_box = QGroupBox("Search by description", self)
        models_form = QFormLayout(models_box)
        models_form.addRow("Embedding &model", self.model_combo)
        models_form.addRow("", self.index_model_label)
        models_form.addRow("&Device", self.device_combo)

        # -- OCR ------------------------------------------------------------------
        self.ocr_version_combo = QComboBox(self)
        self.ocr_size_combo = QComboBox(self)
        self.ocr_lang_combo = QComboBox(self)
        self.ocr_extra_edit = QLineEdit(self)
        self.ocr_extra_edit.setPlaceholderText('More RapidOCR parameters as JSON, e.g. {"Global.max_side_len": 4000}')
        ocr_box = QGroupBox("Text recognition (OCR)", self)
        ocr_form = QFormLayout(ocr_box)
        ocr_form.addRow("&Version", self.ocr_version_combo)
        ocr_form.addRow("&Size", self.ocr_size_combo)
        ocr_form.addRow("&Language", self.ocr_lang_combo)
        ocr_form.addRow("&Other", self.ocr_extra_edit)
        self.ocr_version_combo.addItem("RapidOCR's default (PP-OCRv6 small, bundled)", None)
        for version in dict.fromkeys(choice.version for choice in self._ocr_choices):
            self.ocr_version_combo.addItem(version, version)

        # -- locations ------------------------------------------------------------
        self.db_edit = QLineEdit(self)
        self.db_edit.setPlaceholderText("Not set: the profile's standard location")
        self.db_edit.setToolTip("Where this profile's index file is. Changing it reopens the profile on that file; "
                                "the old file is left where it is.")
        self.db_browse_button = QPushButton("&Browse…", self)
        db_row = QHBoxLayout()
        db_row.addWidget(self.db_edit, 1)
        db_row.addWidget(self.db_browse_button)
        self.folders_list = QListWidget(self)
        self.folders_list.setToolTip("The picture folders that “All of this profile's folders” indexes")
        self.add_folder_button = QPushButton("&Add folder…", self)
        self.remove_folder_button = QPushButton("&Remove", self)
        folder_buttons = QHBoxLayout()
        folder_buttons.addWidget(self.add_folder_button)
        folder_buttons.addWidget(self.remove_folder_button)
        folder_buttons.addStretch(1)
        self.excluded_list = QListWidget(self)
        self.excluded_list.setToolTip("Folders inside the picture folders that indexing skips, with everything "
                                      "below them; images already indexed there are removed from the index")
        self.add_excluded_button = QPushButton("A&dd excluded…", self)
        self.remove_excluded_button = QPushButton("Remo&ve", self)
        excluded_buttons = QHBoxLayout()
        excluded_buttons.addWidget(self.add_excluded_button)
        excluded_buttons.addWidget(self.remove_excluded_button)
        excluded_buttons.addStretch(1)
        locations = QWidget(self)
        locations_form = QFormLayout(locations)
        locations_form.addRow("&Index file", db_row)
        locations_form.addRow("&Folders", self.folders_list)
        locations_form.addRow("", folder_buttons)
        locations_form.addRow("E&xcluded folders", self.excluded_list)
        locations_form.addRow("", excluded_buttons)

        models_page = QWidget(self)
        models_layout = QVBoxLayout(models_page)
        models_layout.addWidget(models_box)
        models_layout.addWidget(ocr_box)
        models_layout.addStretch(1)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(models_page, "&Models")
        self.tabs.addTab(locations, "&Locations")

        # -- result and buttons ---------------------------------------------------
        self.preview_edit = QPlainTextEdit(self)
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setPlaceholderText("Preview shows what would change before anything is written")
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.cancel_button = QPushButton("&Cancel re-embedding", self)
        self.cancel_button.setEnabled(False)
        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Close,
                                           self)
        self.preview_button = self.button_box.addButton("&Preview", QDialogButtonBox.ButtonRole.ActionRole)
        self.apply_button = self.button_box.button(QDialogButtonBox.StandardButton.Apply)
        self.button_box.addButton(self.cancel_button, QDialogButtonBox.ButtonRole.ActionRole)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(self.preview_edit, 1)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.button_box)

        self.ocr_version_combo.currentIndexChanged.connect(self.on_ocr_version_changed)
        self.ocr_size_combo.currentIndexChanged.connect(self.on_ocr_size_changed)
        self.preview_button.clicked.connect(self.on_preview_clicked)
        self.apply_button.clicked.connect(self.on_apply_clicked)
        self.cancel_button.clicked.connect(self.on_cancel_clicked)
        self.db_browse_button.clicked.connect(self.on_db_browse_clicked)
        self.add_folder_button.clicked.connect(self.on_add_folder_clicked)
        self.remove_folder_button.clicked.connect(self.on_remove_folder_clicked)
        self.add_excluded_button.clicked.connect(self.on_add_excluded_clicked)
        self.remove_excluded_button.clicked.connect(self.on_remove_excluded_clicked)
        self.button_box.rejected.connect(self.reject)
        self.finished.connect(self.on_dialog_finished)
        self.set_index_model(None)
        self.reload()

    # -- the form ------------------------------------------------------------- #

    def reload(self):
        """Fill the form from config.json (or the defaults) and clear the preview."""
        self.preview_edit.clear()
        try:
            settings = self._core.settings()
        except ShotsearchError as e:  # an unusable config.json: start from the defaults
            settings = Settings()
            self.preview_edit.setPlainText(f"{e}\nShowing the defaults instead.")
        self.set_settings(settings)

    def set_index_model(self, model: str | None):
        """Tell the dialog which model the index uses (the window knows it from its overview)."""
        self.index_model_label.setText(f"The index was built with {model}." if model
                                       else "The index has no embeddings yet.")

    def set_settings(self, settings: Settings):
        self.model_combo.setCurrentText(settings.embedding_model or "")
        self.device_combo.setCurrentText(settings.device)
        self.db_edit.setText(settings.db or "")
        self.folders_list.clear()
        self.folders_list.addItems(list(settings.folders))
        self.excluded_list.clear()
        self.excluded_list.addItems(list(settings.exclude))
        ocr = dict(settings.ocr)
        version, size, lang = (ocr.get(f"Rec.{key}") for key in ("ocr_version", "model_type", "lang_type"))
        chosen = ocr_model_params(version, size, lang) if version and size and lang else None
        row = self.ocr_version_combo.findData(version)
        listed = any(c.version == version and c.model_type == size and lang in c.langs for c in self._ocr_choices)
        matched = bool(chosen) and listed and all(ocr.get(k) == v for k, v in chosen.items()) and row >= 0
        # nothing chosen, or a combination the lists do not offer: no model, keep it all as written
        self.ocr_version_combo.setCurrentIndex(row if matched else 0)
        # Refill the size and language lists even if the version row didn't change (no signal then),
        # before picking from them: refilling afterwards would reset the size to the first one.
        self.on_ocr_version_changed(self.ocr_version_combo.currentIndex())
        if matched:
            self.ocr_size_combo.setCurrentIndex(max(self.ocr_size_combo.findData(size), 0))
            self.ocr_lang_combo.setCurrentIndex(max(self.ocr_lang_combo.findData(lang), 0))
            ocr = {k: v for k, v in ocr.items() if k not in chosen}
        self.ocr_extra_edit.setText(json.dumps(ocr, ensure_ascii=False) if ocr else "")

    def settings(self) -> Settings:
        """The form's contents. Raises ValueError with a message for the user if they are unusable."""
        ocr: dict = {}
        version = self.ocr_version_combo.currentData()
        if version:
            ocr.update(ocr_model_params(version, self.ocr_size_combo.currentData(), self.ocr_lang_combo.currentData()))
        extra = self.ocr_extra_edit.text().strip()
        if extra:
            try:
                data = json.loads(extra)
            except json.JSONDecodeError as e:
                raise ValueError(f"The other OCR parameters are not valid JSON: {e}") from None
            if not isinstance(data, dict):
                raise ValueError('The other OCR parameters must be a JSON object, e.g. {"Global.max_side_len": 4000}.')
            ocr.update(data)
        device = self.device_combo.currentText().strip()
        if not device:
            raise ValueError("Choose a device (auto picks a GPU if there is one).")
        folders = tuple(self.folders_list.item(row).text() for row in range(self.folders_list.count()))
        exclude = tuple(self.excluded_list.item(row).text() for row in range(self.excluded_list.count()))
        return Settings(embedding_model=self.model_combo.currentText().strip() or None, device=device, ocr=ocr,
                        db=self.db_edit.text().strip() or None, folders=folders, exclude=exclude)

    def is_busy(self) -> bool:
        return not self.apply_button.isEnabled()

    def _set_busy(self, busy: bool, cancellable: bool = False):
        for widget in (self.model_combo, self.device_combo, self.ocr_version_combo, self.ocr_extra_edit,
                       self.db_edit, self.db_browse_button, self.folders_list, self.add_folder_button,
                       self.remove_folder_button, self.excluded_list, self.add_excluded_button,
                       self.remove_excluded_button, self.preview_button, self.apply_button):
            widget.setEnabled(not busy)
        chosen = self.ocr_version_combo.currentData() is not None
        self.ocr_size_combo.setEnabled(not busy and chosen)
        self.ocr_lang_combo.setEnabled(not busy and chosen)
        self.cancel_button.setEnabled(busy and cancellable)
        if not busy:
            self.progress_bar.setRange(0, max(self.progress_bar.maximum(), 1))  # leave the busy state

    def _start(self, fn, pool, slot, message: str, *, with_progress: bool = False) -> bool:
        try:
            settings = self.settings()
        except ValueError as e:
            self.preview_edit.setPlainText(str(e))
            return False
        self._request += 1
        self._set_busy(True, cancellable=with_progress)
        self.preview_edit.setPlainText(message)
        self.progress_bar.setRange(0, 0)
        task = Task(self._request, functools.partial(fn, self._core, settings), with_progress=with_progress)
        task.signals.finished.connect(slot)
        task.signals.failed.connect(self.on_task_failed)
        task.signals.progress.connect(self.on_progress)
        if not self._runner.submit(task, pool):
            self._set_busy(False)
            return False
        return True

    # -- slots ---------------------------------------------------------------- #

    @Slot(int)
    def on_ocr_version_changed(self, _row: int):
        version = self.ocr_version_combo.currentData()
        self.ocr_size_combo.blockSignals(True)
        self.ocr_size_combo.clear()
        for choice in self._ocr_choices:
            if choice.version == version:
                self.ocr_size_combo.addItem(choice.model_type, choice.model_type)
        self.ocr_size_combo.blockSignals(False)
        self.ocr_size_combo.setEnabled(version is not None)
        self.on_ocr_size_changed(self.ocr_size_combo.currentIndex())

    @Slot(int)
    def on_ocr_size_changed(self, _row: int):
        version, size = self.ocr_version_combo.currentData(), self.ocr_size_combo.currentData()
        previous = self.ocr_lang_combo.currentData()
        self.ocr_lang_combo.clear()
        for choice in self._ocr_choices:
            if (choice.version, choice.model_type) == (version, size):
                for lang in choice.langs:
                    self.ocr_lang_combo.addItem(lang, lang)
        for wanted in (previous, "en", "ch"):  # keep the language if this size has it
            row = self.ocr_lang_combo.findData(wanted)
            if row >= 0:
                self.ocr_lang_combo.setCurrentIndex(row)
                break
        self.ocr_lang_combo.setEnabled(version is not None)

    @Slot()
    def on_db_browse_clicked(self):
        start = self.db_edit.text().strip() or str(self._core.db_path)
        path, _ = QFileDialog.getSaveFileName(self, "Index file", start, "",
                                              options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            self.db_edit.setText(path)

    @Slot()
    def on_add_folder_clicked(self):
        folder = QFileDialog.getExistingDirectory(self, "Picture folder")
        if folder:
            self.add_folder(folder)

    def add_folder(self, folder: str):
        if folder and not self.folders_list.findItems(folder, Qt.MatchFlag.MatchExactly):
            self.folders_list.addItem(folder)

    @Slot()
    def on_remove_folder_clicked(self):
        _remove_selected(self.folders_list)

    @Slot()
    def on_add_excluded_clicked(self):
        folder = QFileDialog.getExistingDirectory(self, "Excluded folder")
        if folder:
            self.add_excluded(folder)

    def add_excluded(self, folder: str):
        if folder and not self.excluded_list.findItems(folder, Qt.MatchFlag.MatchExactly):
            self.excluded_list.addItem(folder)

    @Slot()
    def on_remove_excluded_clicked(self):
        _remove_selected(self.excluded_list)

    @Slot()
    def on_preview_clicked(self):
        self._start(preview_settings, self._runner.read_pool, self.on_preview_ready, "Working out what would change…")

    @Slot()
    def on_apply_clicked(self):
        cancel = CancelToken()
        if self._start(functools.partial(apply_settings, cancel=cancel), self._runner.write_pool, self.on_applied,
                       "Saving the settings…", with_progress=True):
            self._cancels[self._request] = cancel
            self._apply_cores[self._request] = self._core

    @Slot()
    def on_cancel_clicked(self):
        cancel = self._cancels.get(self._request)
        if cancel is not None:
            cancel.cancel()
            self.cancel_button.setEnabled(False)
            self.preview_edit.setPlainText("Cancelling…")

    @Slot(int, object)
    def on_progress(self, request: int, event: ProgressEvent):
        if request != self._request:
            return
        if event.stage is Stage.MODELS:
            self.progress_bar.setRange(0, 0)
            self.preview_edit.setPlainText("Loading the new embedding model (downloading it if needed)…")
        elif event.stage is Stage.REEMBED:
            self.progress_bar.setRange(0, max(event.total, 1))
            self.progress_bar.setValue(event.current)
            cancel = self._cancels.get(request)
            if cancel is not None and not cancel.cancelled:
                self.preview_edit.setPlainText(f"Embedding images with the new model: {event.current} of {event.total}")

    @Slot(int, object)
    def on_preview_ready(self, request: int, outcome: SettingsOutcome):
        if request != self._request:
            return
        self._set_busy(False)
        self.progress_bar.setValue(0)
        self.preview_edit.setPlainText(describe_settings(outcome))

    @Slot(int, object)
    def on_applied(self, request: int, outcome: SettingsOutcome):
        self._cancels.pop(request, None)
        # the file was written, whether or not this dialog is still open; but an apply queued behind another write can end after the window
        # switched profile: then it is for an index the window no longer shows, and must not act on it
        if self._apply_cores.pop(request, None) is self._core:
            self.applied.emit(outcome)
        if request != self._request:
            return
        self._set_busy(False)
        done = outcome.reembed is None or not outcome.reembed.cancelled
        self.progress_bar.setValue(self.progress_bar.maximum() if done else self.progress_bar.value())
        self.preview_edit.setPlainText(describe_settings(outcome))
        self.set_index_model(outcome.pending.index_model)

    @Slot(int, object)
    def on_task_failed(self, request: int, error: Exception):
        self._cancels.pop(request, None)
        self._apply_cores.pop(request, None)
        if request != self._request:
            return
        self._set_busy(False)
        self.progress_bar.setValue(0)
        self.preview_edit.setPlainText(f"That did not work: {error}")

    @Slot(int)
    def on_dialog_finished(self, _result: int):
        self.cancel()  # a re-embed keeps what it has done; applying again continues it
        self._request += 1
        self._set_busy(False)

    def cancel(self):
        """Stop the re-embeds that are still running (the dialog or the window is closing)."""
        for cancel in self._cancels.values():
            cancel.cancel()

    def set_core(self, core: ShotSearch):
        """Work on another index from now on (the window switched profile). What is still running for
        the old one is cancelled and its result ignored; the form is filled again when the dialog opens."""
        self.cancel()
        self._core = core
        self._request += 1
        self._set_busy(False)
        self.preview_edit.clear()
        self.set_index_model(None)


def _remove_selected(widget: QListWidget):
    """Remove the selected rows of a folder list, or the current one if none is selected."""
    for item in widget.selectedItems() or [widget.currentItem()]:
        if item is not None:
            widget.takeItem(widget.row(item))
