"""Thumbnails for the results grid: decoded on demand off the GUI thread, kept in an LRU cache."""
from __future__ import annotations

import functools
import itertools
from collections import OrderedDict

from PySide6.QtCore import QObject, QSize, Signal, Slot
from PySide6.QtGui import QGuiApplication, QImage, QPixmap

from shotsearch.gui.images import decode_thumbnail
from shotsearch.gui.workers import Task, TaskRunner

DEFAULT_CACHE_BYTES = 128 * 1024 * 1024  # several hundred thumbnails even at 2x scale


class LruCache:
    """Least-recently-used cache with a budget in bytes (each entry states its cost)."""

    def __init__(self, max_cost: int):
        self.max_cost = max_cost
        self.cost = 0
        self._items: OrderedDict[str, tuple[object, int]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def get(self, key: str):
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[0]

    def put(self, key: str, value, cost: int):
        if key in self._items:
            self.cost -= self._items.pop(key)[1]
        self._items[key] = (value, cost)
        self.cost += cost
        while self.cost > self.max_cost and len(self._items) > 1:
            _, (_, old_cost) = self._items.popitem(last=False)
            self.cost -= old_cost

    def clear(self):
        self._items.clear()
        self.cost = 0


class ThumbnailLoader(QObject):
    """Hands out thumbnails as QPixmap, loading the missing ones in the background.

    `pixmap(path)` returns at once: the cached pixmap, or None after queueing a
    decode; `loaded(path)` is emitted when it is ready. Views call it only for
    the rows they paint, so only visible rows are ever decoded.
    """
    loaded = Signal(str)

    def __init__(self, runner: TaskRunner, size: QSize, parent: QObject | None = None,
                 max_bytes: int = DEFAULT_CACHE_BYTES):
        super().__init__(parent)
        self._runner = runner
        self._size = QSize(size)
        screen = QGuiApplication.primaryScreen()
        self._dpr = screen.devicePixelRatio() if screen else 1.0
        self._cache = LruCache(max_bytes)
        self._pending: set[str] = set()
        # Bumped whenever cached and in-flight thumbnails become invalid (other scale factor,
        # files re-indexed). Results that carry an older generation are dropped.
        self._generation = 0
        self._order = itertools.count(1)

    @property
    def size(self) -> QSize:
        """The box, in logical pixels, that thumbnails are scaled to fit."""
        return QSize(self._size)

    @property
    def device_pixel_ratio(self) -> float:
        return self._dpr

    @property
    def generation(self) -> int:
        return self._generation

    def __len__(self) -> int:
        return len(self._cache)

    def is_cached(self, path: str) -> bool:
        return path in self._cache

    def set_device_pixel_ratio(self, dpr: float):
        """Thumbnails are rendered for one scale factor; a new one (the window moved to another
        output, the scale was changed) invalidates them."""
        if dpr > 0 and abs(dpr - self._dpr) > 1e-6:
            self._dpr = dpr
            self.invalidate()

    def invalidate(self):
        self._generation += 1
        self._cache.clear()
        self._pending.clear()

    def pixmap(self, path: str) -> QPixmap | None:
        """The thumbnail if cached (a null QPixmap if the file cannot be read), else None."""
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        if path not in self._pending:
            task = Task(self._generation, functools.partial(
                decode_thumbnail, path, self._size.width(), self._size.height(), self._dpr))
            task.signals.finished.connect(self.on_decoded)
            # later requests first: what was asked for last is what is on screen now
            if self._runner.submit(task, self._runner.thumb_pool, priority=next(self._order)):
                self._pending.add(path)
        return None

    @Slot(int, object)
    def on_decoded(self, generation: int, payload: tuple[str, QImage]):
        if generation != self._generation:
            return  # decoded for a scale factor or index state that is no longer current
        path, image = payload
        self._pending.discard(path)
        pixmap = QPixmap.fromImage(image)  # GUI thread: the only place pixmaps are created
        self._cache.put(path, pixmap, max(1, pixmap.width() * pixmap.height() * 4))  # pixmaps hold 32 bits/pixel
        self.loaded.emit(path)
