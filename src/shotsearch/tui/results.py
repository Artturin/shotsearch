"""The results list: thousands of results as data, a screenful of row widgets on top."""
from __future__ import annotations

import functools
from pathlib import Path
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.events import MouseScrollDown, MouseScrollUp, Resize
from textual.message import Message
from textual.widget import Widget

from shotsearch.common.cache import LruCache
from shotsearch.common.text import category_label, match_label
from shotsearch.core import SearchResult
from shotsearch.tui.images import RENDERERS, decode_boxed
from shotsearch.tui.plain import PlainStatic
from shotsearch.tui.workers import TaskFinished, Tasks

ROW_HEIGHT = 5              # terminal rows per result
THUMB_CELLS = (12, ROW_HEIGHT)
CACHE_BYTES = 48 * 1024 * 1024
UNREADABLE = object()       # cached for a file that cannot be decoded, so it is not retried on every scroll


class ResultRow(Horizontal):
    """One pooled row: a thumbnail and two lines of text. Re-pointed at other results while scrolling."""

    def __init__(self, renderer: str):
        super().__init__()
        self._image = RENDERERS[renderer]()
        self._text = PlainStatic("")
        self.path: str | None = None

    def compose(self) -> ComposeResult:
        yield self._image
        yield self._text

    def show(self, result: SearchResult | None, selected: bool, thumbnail):
        self.path = result.path if result else None
        self.set_class(selected and result is not None, "-selected")
        self.display = result is not None
        if result is None:
            self._image.image = None
            return
        if self._image.image is not thumbnail:  # assigning re-renders the image: only when it changed
            self._image.image = thumbnail
        self._text.update(f"{category_label(result)}  {match_label(result)}\n{Path(result.path).name}\n"
                          f"{' '.join(result.snippet_plain.split())[:200]}")


class ResultsList(Tasks, Widget, can_focus=True):
    """Shows `results` through a pool of rows that just fills the widget.

    Only the rows on screen exist as widgets, hold an image or ask for a thumbnail,
    so scrolling stays fast however many results there are.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up,k", "move(-1)", "Up", show=False),
        Binding("down,j", "move(1)", "Down", show=False),
        Binding("pageup", "page(-1)", "Page up", show=False),
        Binding("pagedown", "page(1)", "Page down", show=False),
        Binding("home", "move(-1000000)", "First", show=False),
        Binding("end", "move(1000000)", "Last", show=False),
        Binding("enter", "activate", "Details"),
    ]

    class Highlighted(Message):
        """The cursor is on another result (or on none)."""

        def __init__(self, result: SearchResult | None):
            super().__init__()
            self.result = result

    class Activated(Message):
        def __init__(self, result: SearchResult):
            super().__init__()
            self.result = result

    def __init__(self, renderer: str = "auto", **kwargs):
        super().__init__(**kwargs)
        self._renderer = renderer
        self.results: list[SearchResult] = []
        self.cursor = 0
        self.top = 0  # index of the result in the first row
        self._rows: list[ResultRow] = []
        self._cache = LruCache(CACHE_BYTES)
        self._pending: set[str] = set()
        self._generation = 0  # bumped when cached thumbnails stop being valid (files re-indexed)
        self.thumbnail_requests = 0

    # -- data ----------------------------------------------------------------- #

    def set_results(self, results: list[SearchResult]):
        self.results = list(results)
        self.cursor = self.top = 0
        self._show()
        self.post_message(self.Highlighted(self.current))

    @property
    def current(self) -> SearchResult | None:
        return self.results[self.cursor] if 0 <= self.cursor < len(self.results) else None

    @property
    def visible_rows(self) -> int:
        return len(self._rows)

    def invalidate_thumbnails(self):
        self._generation += 1
        self._cache.clear()
        self._pending.clear()
        self._show()

    # -- rows ----------------------------------------------------------------- #

    async def on_resize(self, event: Resize):
        """Keep exactly as many row widgets as fit."""
        wanted = max(1, event.size.height // ROW_HEIGHT)
        while len(self._rows) > wanted:
            await self._rows.pop().remove()
        new = [ResultRow(self._renderer) for _ in range(wanted - len(self._rows))]
        if new:
            self._rows += new
            await self.mount(*new)
        self._scroll_to_cursor()
        self._show()

    def _scroll_to_cursor(self):
        rows = max(1, len(self._rows))
        if self.cursor < self.top:
            self.top = self.cursor
        elif self.cursor >= self.top + rows:
            self.top = self.cursor - rows + 1
        self.top = max(0, min(self.top, max(0, len(self.results) - rows)))

    def _show(self):
        for offset, row in enumerate(self._rows):
            index = self.top + offset
            result = self.results[index] if index < len(self.results) else None
            row.show(result, index == self.cursor, self._thumbnail(result.path) if result else None)

    def _thumbnail(self, path: str):
        """The cached thumbnail, or None after queueing its decode (also None for an unreadable file)."""
        cached = self._cache.get(path)
        if cached is not None:
            return None if cached is UNREADABLE else cached
        if path not in self._pending:
            self._pending.add(path)
            self.thumbnail_requests += 1
            self.run_task("thumbnail", self._generation, functools.partial(self._decode, path))
        return None

    @staticmethod
    def _decode(path: str):
        return path, decode_boxed(path, THUMB_CELLS)

    def on_task_finished(self, message: TaskFinished):
        if message.kind != "thumbnail":
            return
        message.stop()
        if message.request != self._generation:
            return  # decoded for an index state that is no longer current
        path, image = message.result
        self._pending.discard(path)
        if image is None:
            self._cache.put(path, UNREADABLE, 1)
        else:
            self._cache.put(path, image, image.width * image.height * 3)
        if any(row.path == path for row in self._rows):
            self._show()

    # -- keys and mouse ------------------------------------------------------- #

    def _move_to(self, index: int):
        if not self.results:
            return
        index = max(0, min(index, len(self.results) - 1))
        if index != self.cursor:
            self.cursor = index
            self._scroll_to_cursor()
            self._show()
            self.post_message(self.Highlighted(self.current))

    def action_move(self, delta: int):
        self._move_to(self.cursor + delta)

    def action_page(self, direction: int):
        self._move_to(self.cursor + direction * max(1, len(self._rows) - 1))

    def action_activate(self):
        if self.current is not None:
            self.post_message(self.Activated(self.current))

    def on_mouse_scroll_down(self, event: MouseScrollDown):
        self._move_to(self.cursor + 1)

    def on_mouse_scroll_up(self, event: MouseScrollUp):
        self._move_to(self.cursor - 1)
