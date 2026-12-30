"""The detail pane: a larger preview, what is stored for the image, and the copy/open buttons."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from shotsearch.common.overview import lookup
from shotsearch.common.text import category_label, match_label
from shotsearch.core import ImageRecord, SearchResult, ShotSearch
from shotsearch.gui.images import decode_scaled
from shotsearch.gui.opener import open_local
from shotsearch.gui.plain import plain_label
from shotsearch.gui.workers import Task, TaskRunner

PREVIEW_MAX = 2048  # device pixels on the longer side; enough for a pane on a 4K output


@dataclass
class Detail:
    """What the pane shows for one image; assembled on a worker thread."""
    path: str
    record: ImageRecord | None  # None: no longer in the index
    image: QImage               # null: the file is gone or unreadable


def load_detail(core: ShotSearch, path: str) -> Detail:
    return Detail(path, lookup(core, path), decode_scaled(path, PREVIEW_MAX, PREVIEW_MAX))


class ImagePreview(QWidget):
    """Shows a pixmap scaled to fit, keeping its aspect ratio and never enlarging it."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._message = ""
        self.setMinimumSize(120, 108)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(360, 320)

    def pixmap(self) -> QPixmap:
        return self._pixmap

    def set_pixmap(self, pixmap: QPixmap, message: str = ""):
        self._pixmap, self._message = pixmap, message
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setBrush(self.palette().color(QPalette.ColorRole.Base))
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Mid), 1.0))
        painter.drawRoundedRect(frame, 6, 6)

        inner = self.rect().adjusted(8, 8, -8, -8)
        if self._pixmap.isNull():
            painter.setPen(self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))
            painter.drawText(inner, Qt.AlignmentFlag.AlignCenter, self._message)
            return
        # Shown at most at its own size in logical pixels; a larger image is scaled down straight
        # from its full resolution to device pixels, so it stays sharp on scaled outputs.
        dpr = self.devicePixelRatioF() or 1.0
        natural = self._pixmap.size().toSizeF()
        avail_w = max(1, inner.width())
        avail_h = max(1, inner.height())
        scale = min(1.0, avail_w / natural.width(), avail_h / natural.height())
        target = natural * scale
        x = round((inner.x() + (avail_w - target.width()) / 2) * dpr) / dpr
        y = round((inner.y() + (avail_h - target.height()) / 2) * dpr) / dpr
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(QRectF(x, y, target.width(), target.height()), self._pixmap, QRectF(self._pixmap.rect()))


class DetailPane(QWidget):
    """Shows the selected result. The index lookup and the preview decode run on a worker."""

    message = Signal(str)  # short feedback for the status bar ("Copied path")

    def __init__(self, core: ShotSearch, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self._core = core
        self._runner = runner
        self._path: str | None = None
        self._request = 0  # the newest detail request; results of older ones are dropped

        self.preview = ImagePreview(self)
        self.path_label = plain_label(self)
        self.path_label.setObjectName("detailPath")
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path_label.setWordWrap(True)
        self.category_label = plain_label(self)
        self.category_label.setObjectName("detailMeta")
        self.info_label = plain_label(self)
        self.info_label.setObjectName("detailMeta")
        self.info_label.setWordWrap(True)
        self.text_edit = QPlainTextEdit(self)
        self.text_edit.setReadOnly(True)  # still selectable and copyable
        self.text_edit.setPlaceholderText("Text found in the image")

        self.copy_path_button = QPushButton("Copy &path", self)
        self.copy_text_button = QPushButton("Copy &text", self)
        self.open_folder_button = QPushButton("Open in file &manager", self)
        buttons = QHBoxLayout()
        buttons.addWidget(self.copy_path_button)
        buttons.addWidget(self.copy_text_button)
        buttons.addWidget(self.open_folder_button)
        buttons.addStretch(1)

        lower = QWidget(self)
        lower_layout = QVBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.setSpacing(4)
        lower_layout.addWidget(self.path_label)
        lower_layout.addWidget(self.category_label)
        lower_layout.addWidget(self.info_label)
        lower_layout.addWidget(self.text_edit, 1)
        lower_layout.addLayout(buttons)

        self.splitter = QSplitter(Qt.Orientation.Vertical, self)  # preview above, text below
        self.splitter.addWidget(self.preview)
        self.splitter.addWidget(lower)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 8, 4)
        layout.addWidget(self.splitter)

        self.copy_path_button.clicked.connect(self.on_copy_path_clicked)
        self.copy_text_button.clicked.connect(self.on_copy_text_clicked)
        self.open_folder_button.clicked.connect(self.on_open_folder_clicked)
        self.show_result(None)

    def current_path(self) -> str | None:
        return self._path

    def set_core(self, core: ShotSearch):
        """Look things up in another index from now on (the window switched profile)."""
        self._core = core
        self.show_result(None)

    def show_result(self, result: SearchResult | None):
        """Show what the result already says at once; the stored text and the preview follow."""
        self._request += 1
        self._path = result.path if result else None
        for button in (self.copy_path_button, self.copy_text_button, self.open_folder_button):
            button.setEnabled(result is not None)
        self.text_edit.clear()
        if result is None:
            self.path_label.clear()
            self.category_label.clear()
            self.info_label.clear()
            self.preview.set_pixmap(QPixmap(), "Select a result to see it here")
            return
        self.path_label.setText(result.path)
        self.category_label.setText(f"Category: {category_label(result)}")
        self.info_label.setText(match_label(result))
        self.preview.set_pixmap(QPixmap(), "Loading…")
        task = Task(self._request, functools.partial(load_detail, self._core, result.path))
        task.signals.finished.connect(self.on_detail_loaded)
        task.signals.failed.connect(self.on_detail_failed)
        self._runner.submit(task, self._runner.read_pool)

    @Slot(int, object)
    def on_detail_loaded(self, request: int, detail: Detail):
        if request != self._request:
            return  # another result was selected meanwhile
        if detail.image.isNull():
            self.preview.set_pixmap(QPixmap(), "The file is missing or cannot be read")
        else:
            self.preview.set_pixmap(QPixmap.fromImage(detail.image))
        record = detail.record
        if record is None:
            self.info_label.setText("No longer in the index")
            return
        self.text_edit.setPlainText(record.ocr_text)
        self.category_label.setText(f"Category: {record.category or '?'} {record.category_score or 0:.2f}")
        info = [self.info_label.text()] if self.info_label.text() else []
        if record.width and record.height:
            info.append(f"{record.width}×{record.height}")
        if record.ocr_conf is not None:
            info.append(f"OCR confidence {record.ocr_conf:.2f}")
        if record.error:
            info.append(f"error: {record.error}")
        self.info_label.setText(" · ".join(info))

    @Slot(int, object)
    def on_detail_failed(self, request: int, error: Exception):
        if request == self._request:
            self.preview.set_pixmap(QPixmap(), str(error))

    @Slot()
    def on_copy_path_clicked(self):
        if self._path:
            QGuiApplication.clipboard().setText(self._path)
            self.message.emit("Copied path")

    @Slot()
    def on_copy_text_clicked(self):
        if self._path:
            QGuiApplication.clipboard().setText(self.text_edit.toPlainText())
            self.message.emit("Copied text")

    @Slot()
    def on_open_folder_clicked(self):
        if self._path:
            folder = Path(self._path).parent
            if not open_local(str(folder)):
                self.message.emit(f"Could not open {folder}")
