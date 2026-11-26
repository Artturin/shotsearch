"""What a status line and a category filter show about an index; gathered on a worker thread."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from shotsearch.core import (
    ImageRecord,
    NotIndexedError,
    Pending,
    ProgressEvent,
    ShotSearch,
    ShotsearchError,
    Stage,
    Stats,
)

REFRESH_WHILE_INDEXING_S = 5.0


@dataclass
class Overview:
    """What the status bar and the category filter show; gathered on a worker thread."""
    stats: Stats
    categories: list[str]
    stale: bool                     # categories.json changed since the images were labelled
    pending: Pending | None = None  # what lags behind config.json; None if that could not be read
    folders: list[str] = field(default_factory=list)  # the profile's "folders"
    problem: str = ""               # e.g. an unreadable categories.json or config.json


def load_overview(core: ShotSearch) -> Overview:
    overview = Overview(core.stats(), core.indexed_categories(), stale=False)
    problems = []
    try:
        overview.stale = core.categories_stale()
    except ShotsearchError as e:
        problems.append(str(e))
    try:
        overview.pending = core.pending()
        overview.folders = [str(f) for f in core.folders()]
    except ShotsearchError as e:
        problems.append(str(e))
    overview.problem = "\n".join(problems)
    return overview


class OverviewPacer:
    """Says when to reload the overview while an index run goes on. The run writes each batch of
    analysed images as it goes, and a first index can take hours: the status line and the category
    filter show what is written so far, at most once every `seconds`."""

    def __init__(self, seconds: float = REFRESH_WHILE_INDEXING_S):
        self.seconds = seconds
        self._last: float | None = None

    def due(self, event: ProgressEvent) -> bool:
        if event.stage is not Stage.ANALYSE:  # scanning, loading models, a dry run: nothing written yet
            return False
        now = time.monotonic()
        if self._last is not None and now - self._last < self.seconds:
            return False
        self._last = now
        return True


def lookup(core: ShotSearch, path: str) -> ImageRecord | None:
    """What the index holds for `path`; None if it is not (or no longer) indexed."""
    try:
        return core.get_image(path)
    except NotIndexedError:
        return None
