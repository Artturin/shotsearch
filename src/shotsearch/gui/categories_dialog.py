"""Edit categories.json: change the list, preview what recategorizing would do, then apply."""
from __future__ import annotations

import functools

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shotsearch.common.actions import CategoriesOutcome, apply_categories, preview_categories
from shotsearch.common.categories import categories_from_rows
from shotsearch.common.text import describe_categories
from shotsearch.core import (
    DEFAULT_CATEGORIES,
    CancelToken,
    ShotSearch,
    ShotsearchError,
)
from shotsearch.gui.workers import Task, TaskRunner


class CategoriesDialog(QDialog):
    """A table of name/prompt rows. Preview is a dry run; Apply writes the file and recategorizes."""

    applied = Signal(object)  # CategoriesOutcome, once the file is written and images are re-labelled

    def __init__(self, core: ShotSearch, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self._core = core
        self._runner = runner
        self._request = 0  # newest preview/apply; results of older ones are dropped
        # The applies still running, by request: a late result of an earlier one must not drop the
        # token of the one running now, and closing the window cancels them all.
        self._cancels: dict[int, CancelToken] = {}
        self._apply_cores: dict[int, ShotSearch] = {}  # the index each running apply is for
        self.setWindowTitle("Categories")
        self.resize(720, 560)

        self.intro_label = QLabel(
            "Each image gets the category whose prompt describes it best. Prompts work best as "
            "short descriptions of what the image looks like.", self)
        self.intro_label.setWordWrap(True)

        self.table = QTableWidget(0, 2, self)
        self.table.setHorizontalHeaderLabels(["Name", "Prompt"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)

        self.add_button = QPushButton("&Add", self)
        self.remove_button = QPushButton("&Remove", self)
        self.defaults_button = QPushButton("Load &defaults", self)
        self.defaults_button.setToolTip("Replace the table with the built-in categories")
        row_buttons = QHBoxLayout()
        row_buttons.addWidget(self.add_button)
        row_buttons.addWidget(self.remove_button)
        row_buttons.addWidget(self.defaults_button)
        row_buttons.addStretch(1)

        self.preview_edit = QPlainTextEdit(self)
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setPlaceholderText("Preview shows what would change before anything is written")

        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Close,
                                           self)
        self.preview_button = self.button_box.addButton("&Preview", QDialogButtonBox.ButtonRole.ActionRole)
        self.apply_button = self.button_box.button(QDialogButtonBox.StandardButton.Apply)

        layout = QVBoxLayout(self)
        layout.addWidget(self.intro_label)
        layout.addWidget(self.table, 3)
        layout.addLayout(row_buttons)
        layout.addWidget(self.preview_edit, 2)
        layout.addWidget(self.button_box)

        self.add_button.clicked.connect(self.on_add_clicked)
        self.remove_button.clicked.connect(self.on_remove_clicked)
        self.defaults_button.clicked.connect(self.on_defaults_clicked)
        self.preview_button.clicked.connect(self.on_preview_clicked)
        self.apply_button.clicked.connect(self.on_apply_clicked)
        self.button_box.rejected.connect(self.reject)
        self.finished.connect(self.on_dialog_finished)

        self.reload()

    # -- the table ------------------------------------------------------------ #

    def reload(self):
        """Fill the table from categories.json (or the built-in defaults) and clear the preview."""
        self.preview_edit.clear()
        try:
            self.set_categories(self._core.categories())
        except ShotsearchError as e:  # an unusable categories.json: start from the defaults
            self.set_categories(dict(DEFAULT_CATEGORIES))
            self.preview_edit.setPlainText(f"{e}\nShowing the built-in categories instead.")

    def set_categories(self, categories: dict[str, str]):
        self.table.setRowCount(0)
        for name, prompt in categories.items():
            self._append_row(name, prompt)

    def _append_row(self, name: str = "", prompt: str = "") -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(name))
        self.table.setItem(row, 1, QTableWidgetItem(prompt))
        return row

    def categories(self) -> dict[str, str]:
        """The table's contents. Raises ValueError with a message for the user if they are unusable."""
        def cell(row: int, column: int) -> str:
            item = self.table.item(row, column)
            return item.text() if item else ""
        return categories_from_rows([(cell(row, 0), cell(row, 1)) for row in range(self.table.rowCount())])

    def _set_busy(self, busy: bool):
        for widget in (self.table, self.add_button, self.remove_button, self.defaults_button, self.preview_button,
                       self.apply_button):
            widget.setEnabled(not busy)

    def _start(self, fn, pool, slot, message: str) -> bool:
        try:
            categories = self.categories()
        except ValueError as e:
            self.preview_edit.setPlainText(str(e))
            return False
        self._request += 1
        self._set_busy(True)
        self.preview_edit.setPlainText(message)
        task = Task(self._request, functools.partial(fn, self._core, categories))
        task.signals.finished.connect(slot)
        task.signals.failed.connect(self.on_task_failed)
        if not self._runner.submit(task, pool):
            self._set_busy(False)
            return False
        return True

    # -- slots ---------------------------------------------------------------- #

    @Slot()
    def on_add_clicked(self):
        row = self._append_row()
        self.table.setCurrentCell(row, 0)
        item = self.table.item(row, 0)
        if item is not None:  # _append_row filled the row
            self.table.editItem(item)

    @Slot()
    def on_remove_clicked(self):
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for row in rows or ([self.table.currentRow()] if self.table.currentRow() >= 0 else []):
            self.table.removeRow(row)

    @Slot()
    def on_defaults_clicked(self):
        self.set_categories(dict(DEFAULT_CATEGORIES))

    @Slot()
    def on_preview_clicked(self):
        self._start(preview_categories, self._runner.read_pool, self.on_preview_ready, "Working out what would change…")

    @Slot()
    def on_apply_clicked(self):
        cancel = CancelToken()
        if self._start(functools.partial(apply_categories, cancel=cancel), self._runner.write_pool,
                       self.on_applied, "Writing categories and re-labelling images…"):
            self._cancels[self._request] = cancel
            self._apply_cores[self._request] = self._core

    @Slot(int, object)
    def on_preview_ready(self, request: int, outcome: CategoriesOutcome):
        if request != self._request:
            return
        self._set_busy(False)
        self.preview_edit.setPlainText(describe_categories(outcome))

    @Slot(int, object)
    def on_applied(self, request: int, outcome: CategoriesOutcome):
        self._cancels.pop(request, None)
        # the file and index did change, whether or not this dialog still cares; but an apply queued behind another write can end after the window
        # switched profile: then it is for an index the window no longer shows, and must not act on it
        if self._apply_cores.pop(request, None) is self._core:
            self.applied.emit(outcome)
        if request != self._request:
            return
        self._set_busy(False)
        self.preview_edit.setPlainText(describe_categories(outcome))

    @Slot(int, object)
    def on_task_failed(self, request: int, error: Exception):
        self._cancels.pop(request, None)
        self._apply_cores.pop(request, None)
        if request != self._request:
            return
        self._set_busy(False)
        self.preview_edit.setPlainText(f"That did not work: {error}")

    @Slot(int)
    def on_dialog_finished(self, _result: int):
        self._request += 1  # closed: whatever is still running no longer updates the dialog
        self._set_busy(False)

    def cancel(self):
        """Stop the applies that are still running (the window is closing)."""
        for cancel in self._cancels.values():
            cancel.cancel()

    def set_core(self, core: ShotSearch):
        """Work on another index from now on (the window switched profile). What is still running for
        the old one is cancelled and its result ignored; the table is filled again when the dialog opens."""
        self.cancel()
        self._core = core
        self._request += 1
        self._set_busy(False)
        self.preview_edit.clear()

    def keyPressEvent(self, event):
        # Enter confirms the cell being edited; it must not also trigger a dialog button.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
