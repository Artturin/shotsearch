"""The search controls: query field, mode, whole words, category filter, result limit."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from shotsearch.common.text import DEFAULT_LIMIT, MODES
from shotsearch.core import SearchMode, SearchQuery


class SearchBar(QWidget):
    """Emits `search_requested(SearchQuery)` on Enter, on the button, and when a filter changes."""

    search_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.query_edit = QLineEdit(self)
        self.query_edit.setPlaceholderText("Search text in images, or describe what they show")
        self.query_edit.setClearButtonEnabled(True)

        self.mode_combo = QComboBox(self)
        for row, (label, mode, tip) in enumerate(MODES):
            self.mode_combo.addItem(label, mode)
            self.mode_combo.setItemData(row, tip, Qt.ItemDataRole.ToolTipRole)
        self.mode_combo.setToolTip("Search mode")

        self.whole_words_check = QCheckBox("&Whole words", self)
        self.whole_words_check.setToolTip("Match text only where each word of the query is a whole word. "
                                          "Otherwise Text also finds parts of words, Hybrid the starts of words.")

        self.category_combo = QComboBox(self)
        self.category_combo.setToolTip("Only show this category")
        self.category_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.set_categories([])

        self.limit_spin = QSpinBox(self)
        self.limit_spin.setRange(1, 10_000)
        self.limit_spin.setValue(DEFAULT_LIMIT)
        self.limit_spin.setToolTip("Maximum number of results")
        limit_label = QLabel("&Limit", self)
        limit_label.setBuddy(self.limit_spin)

        self.search_button = QPushButton("&Search", self)
        self.search_button.setObjectName("primaryButton")
        self.search_button.setDefault(True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.query_edit, 1)  # the field takes the spare width
        layout.addWidget(self.mode_combo)
        layout.addWidget(self.whole_words_check)
        layout.addWidget(self.category_combo)
        layout.addWidget(limit_label)
        layout.addWidget(self.limit_spin)
        layout.addWidget(self.search_button)

        self.query_edit.returnPressed.connect(self.on_return_pressed)
        self.search_button.clicked.connect(self.on_search_clicked)
        self.mode_combo.activated.connect(self.on_filter_activated)
        self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)
        self.whole_words_check.clicked.connect(self.on_whole_words_clicked)
        self.category_combo.activated.connect(self.on_filter_activated)
        self.limit_spin.editingFinished.connect(self.on_limit_edited)
        self._last_limit = self.limit_spin.value()

    # -- state ---------------------------------------------------------------- #

    def query(self) -> SearchQuery:
        return SearchQuery(text=self.query_edit.text().strip(), mode=self.mode(),
                           category=self.category(), limit=self.limit_spin.value(),
                           whole_words=self.whole_words_check.isChecked())

    def has_query(self) -> bool:
        return bool(self.query_edit.text().strip() or self.category())

    def mode(self) -> SearchMode:
        return self.mode_combo.currentData()

    def set_mode(self, mode: SearchMode):
        row = self.mode_combo.findData(mode)
        if row >= 0:
            self.mode_combo.setCurrentIndex(row)

    def category(self) -> str | None:
        return self.category_combo.currentData()

    def set_categories(self, categories: list[str]):
        """Refill the filter (after indexing or recategorizing), keeping the selection if it still exists.

        The same list is left alone: an index run reloads it every few seconds, and refilling an
        open list moves its highlight back to the top."""
        combo = self.category_combo
        if combo.count() and categories == [combo.itemData(row) for row in range(1, combo.count())]:
            return
        current = self.category()
        self.category_combo.blockSignals(True)
        self.category_combo.clear()
        self.category_combo.addItem("All categories", None)
        for name in categories:
            self.category_combo.addItem(name, name)
        row = self.category_combo.findData(current) if current else 0
        self.category_combo.setCurrentIndex(max(row, 0))
        self.category_combo.blockSignals(False)

    def focus_query(self):
        self.query_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.query_edit.selectAll()

    def request_search(self):
        self.search_requested.emit(self.query())

    # -- slots ---------------------------------------------------------------- #

    @Slot()
    def on_return_pressed(self):
        self.request_search()

    @Slot()
    def on_search_clicked(self):
        self.request_search()

    @Slot(int)
    def on_filter_activated(self, _row: int):
        if self.has_query():  # the user picked another mode or category: show its results
            self.request_search()

    @Slot(int)
    def on_mode_changed(self, _row: int):
        self.whole_words_check.setEnabled(self.mode() is not SearchMode.SEMANTIC)  # it has no text to match

    @Slot(bool)
    def on_whole_words_clicked(self, _checked: bool):
        if self.has_query():
            self.request_search()

    @Slot()
    def on_limit_edited(self):
        if self.limit_spin.value() != self._last_limit:
            self._last_limit = self.limit_spin.value()
            if self.has_query():
                self.request_search()
