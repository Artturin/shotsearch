"""Edit categories.json: change the list, preview what recategorizing would do, then apply."""
from __future__ import annotations

import functools
from dataclasses import dataclass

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

from shotsearch.core import (
    DEFAULT_CATEGORIES,
    CancelToken,
    CategoriesDiff,
    NoEmbeddingsError,
    RecategorizePlan,
    ShotSearch,
    ShotsearchError,
)
from shotsearch.gui.workers import Task, TaskRunner


@dataclass
class CategoriesOutcome:
    """A dry run or an applied change: the file's diff and the images' re-labelling."""
    diff: CategoriesDiff
    plan: RecategorizePlan | None  # None: nothing is indexed yet, so there is nothing to re-label


def preview_categories(core: ShotSearch, categories: dict[str, str]) -> CategoriesOutcome:
    """Dry run of both steps; writes nothing. Runs on a reader thread."""
    diff = core.write_categories(categories, dry_run=True)
    try:
        plan = core.recategorize(dry_run=True, categories=categories)
    except NoEmbeddingsError:
        plan = None
    return CategoriesOutcome(diff, plan)


def apply_categories(core: ShotSearch, categories: dict[str, str], cancel: CancelToken) -> CategoriesOutcome:
    """Write categories.json, then re-label every image. Runs on the writer thread."""
    diff = core.write_categories(categories)
    try:
        plan = core.recategorize(cancel=cancel)
    except NoEmbeddingsError:
        plan = None
    return CategoriesOutcome(diff, plan)


def describe(outcome: CategoriesOutcome) -> str:
    diff, plan = outcome.diff, outcome.plan
    would = "would be " if diff.dry_run else ""
    lines = ["Preview: nothing has been written." if diff.dry_run else f"Wrote {diff.path}."]
    if not diff.existed:
        lines.append(f"{diff.path} {would}created.")
    for name, prompt in diff.added.items():
        lines.append(f"  + {name}: {prompt}")
    for name, prompt in diff.removed.items():
        lines.append(f"  - {name}: {prompt}")
    for name, (old, new) in diff.changed.items():
        lines.append(f"  ~ {name}: {old}  ->  {new}")
    if not (diff.added or diff.removed or diff.changed):
        lines.append("The category list itself is unchanged.")
    if plan is None:
        lines.append("No images are indexed yet, so there is nothing to re-label.")
    elif plan.cancelled:
        lines.append("Cancelled before the images were re-labelled.")
    else:
        verb = "would change" if plan.dry_run else "changed"
        lines.append(f"{plan.changed} of {plan.total} image(s) {verb} category.")
        lines += [f"  {c.old or '-'} -> {c.new}: {c.count}" for c in plan.changes]
    return "\n".join(lines)


class CategoriesDialog(QDialog):
    """A table of name/prompt rows. Preview is a dry run; Apply writes the file and recategorizes."""

    applied = Signal(object)  # CategoriesOutcome, once the file is written and images are re-labelled

    def __init__(self, core: ShotSearch, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self._core = core
        self._runner = runner
        self._request = 0  # newest preview/apply; results of older ones are dropped
        self._cancel: CancelToken | None = None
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
        categories: dict[str, str] = {}
        for row in range(self.table.rowCount()):
            name = (self.table.item(row, 0).text() if self.table.item(row, 0) else "").strip()
            prompt = (self.table.item(row, 1).text() if self.table.item(row, 1) else "").strip()
            if not name and not prompt:
                continue  # an empty row is just ignored
            if not name or not prompt:
                raise ValueError(f"Row {row + 1} needs both a name and a prompt.")
            if name in categories:
                raise ValueError(f"The name “{name}” is used twice.")
            categories[name] = prompt
        if not categories:
            raise ValueError("At least one category is needed.")
        return categories

    def _set_busy(self, busy: bool):
        for widget in (self.table, self.add_button, self.remove_button, self.defaults_button, self.preview_button,
                       self.apply_button):
            widget.setEnabled(not busy)

    def _start(self, fn, pool, slot, message: str):
        try:
            categories = self.categories()
        except ValueError as e:
            self.preview_edit.setPlainText(str(e))
            return
        self._request += 1
        self._set_busy(True)
        self.preview_edit.setPlainText(message)
        task = Task(self._request, functools.partial(fn, self._core, categories))
        task.signals.finished.connect(slot)
        task.signals.failed.connect(self.on_task_failed)
        if not self._runner.submit(task, pool):
            self._set_busy(False)

    # -- slots ---------------------------------------------------------------- #

    @Slot()
    def on_add_clicked(self):
        row = self._append_row()
        self.table.setCurrentCell(row, 0)
        self.table.editItem(self.table.item(row, 0))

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
        self._cancel = CancelToken()
        self._start(functools.partial(apply_categories, cancel=self._cancel), self._runner.write_pool,
                    self.on_applied, "Writing categories and re-labelling images…")

    @Slot(int, object)
    def on_preview_ready(self, request: int, outcome: CategoriesOutcome):
        if request != self._request:
            return
        self._set_busy(False)
        self.preview_edit.setPlainText(describe(outcome))

    @Slot(int, object)
    def on_applied(self, request: int, outcome: CategoriesOutcome):
        self._cancel = None
        self.applied.emit(outcome)  # the file and index did change, whether or not this dialog still cares
        if request != self._request:
            return
        self._set_busy(False)
        self.preview_edit.setPlainText(describe(outcome))

    @Slot(int, object)
    def on_task_failed(self, request: int, error: Exception):
        self._cancel = None
        if request != self._request:
            return
        self._set_busy(False)
        self.preview_edit.setPlainText(f"That did not work: {error}")

    @Slot(int)
    def on_dialog_finished(self, _result: int):
        self._request += 1  # closed: whatever is still running no longer updates the dialog
        self._set_busy(False)

    def cancel(self):
        """Stop an apply that is still running (the window is closing)."""
        if self._cancel is not None:
            self._cancel.cancel()

    def keyPressEvent(self, event):
        # Enter confirms the cell being edited; it must not also trigger a dialog button.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
