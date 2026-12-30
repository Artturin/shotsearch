"""The results grid: a list model, a delegate that paints each cell, and the icon-mode view."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QPersistentModelIndex,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    Slot,
)
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from shotsearch.common.text import category_label, match_label
from shotsearch.core import SearchResult
from shotsearch.gui.plain import plain_tooltip
from shotsearch.gui.thumbnails import ThumbnailLoader

ModelIndex = QModelIndex | QPersistentModelIndex


class ResultsModel(QAbstractListModel):
    """Search results as rows. DecorationRole is the thumbnail (None until it has loaded)."""

    ResultRole = Qt.ItemDataRole.UserRole + 1

    def __init__(self, thumbnails: ThumbnailLoader, parent=None):
        super().__init__(parent)
        self._thumbnails = thumbnails
        self._results: list[SearchResult] = []
        self._rows_by_path: dict[str, list[int]] = {}
        thumbnails.loaded.connect(self.on_thumbnail_loaded)

    def rowCount(self, parent: ModelIndex = QModelIndex()) -> int:  # noqa: B008 - Qt's signature
        return 0 if parent.isValid() else len(self._results)

    def data(self, index: ModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._results):
            return None
        result = self._results[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return Path(result.path).name
        if role == Qt.ItemDataRole.DecorationRole:
            return self._thumbnails.pixmap(result.path)  # queues the decode on first use
        if role == Qt.ItemDataRole.ToolTipRole:
            lines = [result.path, category_label(result), match_label(result), result.snippet_plain]
            return plain_tooltip("\n".join(line for line in lines if line))
        if role == ResultsModel.ResultRole:
            return result
        return None

    def set_results(self, results: list[SearchResult]):
        self.beginResetModel()
        self._results = list(results)
        self._rows_by_path = {}
        for row, result in enumerate(self._results):
            self._rows_by_path.setdefault(result.path, []).append(row)
        self.endResetModel()

    def results(self) -> list[SearchResult]:
        return list(self._results)

    def result_at(self, index: ModelIndex) -> SearchResult | None:
        return self._results[index.row()] if index.isValid() and index.row() < len(self._results) else None

    @Slot(str)
    def on_thumbnail_loaded(self, path: str):
        for row in self._rows_by_path.get(path, ()):
            index = self.index(row)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])


class ResultDelegate(QStyledItemDelegate):
    """Paints one cell: the thumbnail, then "category score", then the file name."""

    PADDING = 8
    TEXT_GAP = 6
    CARD_RADIUS = 8

    def __init__(self, thumb_size: QSize, parent=None):
        super().__init__(parent)
        self._thumb = QSize(thumb_size)

    def _line_height(self, option: QStyleOptionViewItem) -> int:
        return QFontMetrics(option.font).height()

    def sizeHint(self, option: QStyleOptionViewItem, index: ModelIndex) -> QSize:
        # the same for every row and independent of the data, so layout never loads a thumbnail
        return QSize(self._thumb.width() + 2 * self.PADDING,
                     self._thumb.height() + 2 * self.PADDING + self.TEXT_GAP + 2 * self._line_height(option))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: ModelIndex):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        name = opt.text

        result: SearchResult | None = index.data(ResultsModel.ResultRole)
        pixmap: QPixmap | None = index.data(Qt.ItemDataRole.DecorationRole)
        box = QRect(opt.rect.x() + self.PADDING, opt.rect.y() + self.PADDING, self._thumb.width(), self._thumb.height())
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        hovered = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        group = QPalette.ColorGroup.Active if opt.state & QStyle.StateFlag.State_Active else QPalette.ColorGroup.Inactive
        text_colour = opt.palette.color(group, QPalette.ColorRole.Text)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        card = QRectF(opt.rect).adjusted(1.5, 1.5, -1.5, -1.5)
        if selected:
            accent = opt.palette.color(group, QPalette.ColorRole.Highlight)
            fill = QColor(accent)
            fill.setAlpha(48 if group == QPalette.ColorGroup.Active else 32)
            painter.setBrush(fill)
            painter.setPen(QPen(accent, 1.5))
            painter.drawRoundedRect(card, self.CARD_RADIUS, self.CARD_RADIUS)
        elif hovered:
            painter.setBrush(opt.palette.color(group, QPalette.ColorRole.AlternateBase))
            painter.setPen(QPen(opt.palette.color(group, QPalette.ColorRole.Mid), 1.0))
            painter.drawRoundedRect(card, self.CARD_RADIUS, self.CARD_RADIUS)

        if pixmap is not None and not pixmap.isNull():
            self._draw_thumbnail(painter, box, pixmap)
        else:
            painter.setBrush(opt.palette.color(group, QPalette.ColorRole.AlternateBase))
            painter.setPen(QPen(opt.palette.color(group, QPalette.ColorRole.Mid), 1.0))
            painter.drawRoundedRect(QRectF(box).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
            painter.setPen(opt.palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))
            # None: still decoding. A null pixmap: the file is gone or unreadable.
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, "…" if pixmap is None else "no preview")

        line = self._line_height(opt)
        metrics = QFontMetrics(opt.font)
        painter.setFont(opt.font)
        top = box.bottom() + 1 + self.TEXT_GAP
        if result is not None:
            faded = opt.palette.color(group, QPalette.ColorRole.PlaceholderText)
            painter.setPen(faded)
            painter.drawText(QRect(box.x(), top, box.width(), line), Qt.AlignmentFlag.AlignCenter,
                             metrics.elidedText(category_label(result), Qt.TextElideMode.ElideRight, box.width()))
        painter.setPen(text_colour)
        painter.drawText(QRect(box.x(), top + line, box.width(), line), Qt.AlignmentFlag.AlignCenter,
                         metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, box.width()))
        painter.restore()

    @staticmethod
    def _draw_thumbnail(painter: QPainter, box: QRect, pixmap: QPixmap):
        """Centred in `box`, 1:1 in device pixels.

        The pixmap was rendered for the output's scale factor, so its logical size
        times that factor is its pixel size. With a fractional factor the centred
        position can fall between device pixels, which would resample (blur) it:
        snap the origin to the device pixel grid.
        """
        size = pixmap.deviceIndependentSize()
        dpr = painter.device().devicePixelRatioF() or 1.0
        x = box.x() + (box.width() - size.width()) / 2
        y = box.y() + (box.height() - size.height()) / 2
        origin = QPointF(round(x * dpr) / dpr, round(y * dpr) / dpr)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(QRectF(origin, size), pixmap, QRectF(pixmap.rect()))


class ResultsView(QListView):
    """The grid of results. Only the rows it paints ask the model for a thumbnail."""

    def __init__(self, model: ResultsModel, thumbnails: ThumbnailLoader, parent: QWidget | None = None):
        super().__init__(parent)
        self._thumbnails = thumbnails
        self.setModel(model)
        self.setItemDelegate(ResultDelegate(thumbnails.size, self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)        # re-flow when the window is resized
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)                         # one size hint serves every row
        self.setLayoutMode(QListView.LayoutMode.Batched)       # lay out thousands of rows in slices
        self.setBatchSize(500)
        self.setSpacing(6)
        self.setMouseTracking(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self._sync_device_pixel_ratio()

    def current_result(self) -> SearchResult | None:
        model = self.model()
        return model.result_at(self.currentIndex()) if isinstance(model, ResultsModel) else None

    def _sync_device_pixel_ratio(self):
        before = self._thumbnails.generation
        self._thumbnails.set_device_pixel_ratio(self.devicePixelRatioF())
        if self._thumbnails.generation != before:
            self.viewport().update()  # repaint: visible rows request thumbnails at the new scale

    def event(self, event: QEvent) -> bool:
        # the window moved to an output with another scale, or the output's scale was changed
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self._sync_device_pixel_ratio()
        return super().event(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_device_pixel_ratio()
