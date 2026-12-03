"""Plain data the core hands to frontends: results, plans, progress events, the cancel token."""
from __future__ import annotations

import enum
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from shotsearch.core.config import default_jobs
from shotsearch.core.errors import OperationCancelled

# Search snippets mark the matched text with these two control characters.
HL_START, HL_END = "\x02", "\x03"


# --------------------------------------------------------------------------- #
# cancellation and progress
# --------------------------------------------------------------------------- #

class CancelToken:
    """Set from any thread to ask a long operation to stop; it is checked between images."""

    def __init__(self):
        self._event = threading.Event()

    def cancel(self):
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self):
        if self._event.is_set():
            raise OperationCancelled


class Stage(enum.Enum):
    SCAN = "scan"                  # walking folders and hashing new files
    MODELS = "models"              # loading OCR / the embedding model
    ANALYSE = "analyse"            # OCR + embedding, one event per image
    RECATEGORIZE = "recategorize"
    REEMBED = "reembed"            # embedding with another model, one event per image


@dataclass(frozen=True)
class ProgressEvent:
    stage: Stage
    current: int = 0
    total: int = 0     # 0: not known (yet)
    path: str = ""     # the file this step was about, if any
    message: str = ""


# Called on the thread that runs the operation. Must not raise.
ProgressCallback = Callable[[ProgressEvent], None]


class ModelState(enum.Enum):
    NOT_LOADED = "not loaded"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelStatus:
    state: ModelState = ModelState.NOT_LOADED
    model: str | None = None      # embedding model that is loaded / being loaded
    message: str = ""             # what is happening, or why it failed
    downloading: bool = False     # the model is not cached and is being fetched


# --------------------------------------------------------------------------- #
# search and lookups
# --------------------------------------------------------------------------- #

class SearchMode(enum.Enum):
    HYBRID = "hybrid"       # OCR text and embeddings, fused by reciprocal rank
    TEXT = "text"           # OCR text only: no model needed
    SEMANTIC = "semantic"   # embeddings only: search by description


@dataclass(frozen=True)
class SearchQuery:
    text: str = ""
    mode: SearchMode = SearchMode.HYBRID
    category: str | None = None
    limit: int = 20
    min_sim: float | None = None   # drop embedding matches below this cosine similarity
    whole_words: bool = False      # text matches only where every term is a whole word


@dataclass(frozen=True)
class SearchResult:
    id: int
    path: str
    category: str | None
    category_score: float | None
    score: float                 # fused rank score; 0.0 for a category listing
    similarity: float | None     # cosine similarity, when the embedding retriever found it
    snippet: str                 # may contain HL_START / HL_END around matches

    @property
    def snippet_plain(self) -> str:
        return self.snippet.replace(HL_START, "").replace(HL_END, "")


@dataclass(frozen=True)
class ImageRecord:
    id: int
    path: str
    size: int | None
    mtime: float | None
    hash: str | None
    width: int | None
    height: int | None
    ocr_text: str
    ocr_conf: float | None
    description: str
    category: str | None
    category_score: float | None
    error: str | None
    indexed_at: float | None


@dataclass(frozen=True)
class CategoryCount:
    name: str | None      # None: images without a category (failed ones)
    count: int
    avg_score: float | None


@dataclass(frozen=True)
class Stats:
    db_path: Path
    model: str | None
    total: int
    with_text: int
    errors: int
    categories: list[CategoryCount]
    error_files: list[tuple[str, str]] = field(default_factory=list)  # (path, error); only on request


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #

@dataclass
class IndexOptions:
    paths: list[str | Path] = field(default_factory=list)  # empty: the profile's "folders"
    exclude: list[str | Path] = field(default_factory=list)  # folders to skip, on top of the profile's "exclude"
    keep_missing: bool = False     # don't drop index entries for deleted files
    retry_errors: bool = False     # re-analyse images that failed before
    force: bool = False            # re-analyse every image under the paths
    redo_ocr: bool = False         # re-analyse images whose text came from other OCR settings
    remove_unreachable: bool = False  # drop entries even when their folder looks unavailable (see HeldBack)
    no_ocr: bool = False           # embeddings/categories only
    ocr_params: dict | None = None  # RapidOCR params for this run, on top of the settings' `ocr`
    model: str | None = None       # None: the index's model, else the settings', else the default
    batch_size: int = 16
    jobs: int = field(default_factory=default_jobs)


@dataclass
class Item:
    path: Path
    hash: str
    size: int
    mtime: float
    row_id: int | None = None


@dataclass
class HeldBack:
    """Index entries whose files are gone but which are kept: the nearest folder above them that
    still exists is empty, as an unmounted drive or a not yet synced folder is. Deleting them would
    mean analysing every image again once the files are back."""
    folder: str                    # the empty folder
    entries: list[tuple[int, str]]  # (row_id, path)


@dataclass
class IndexPlan:
    """What an index run will do. Building one reads the index and the disk but writes nothing."""
    model: str = ""
    ocr_params: dict = field(default_factory=dict)  # the settings' OCR params merged with the run's
    roots: list[Path] = field(default_factory=list)
    unchanged: int = 0
    touched: list = field(default_factory=list)   # (row_id, size, mtime): same content, new mtime
    moved: list = field(default_factory=list)     # (row_id, old_path, Item)
    copies: list = field(default_factory=list)    # (source_row_id, Item): duplicate content
    analyse: list = field(default_factory=list)   # Item: new or changed content
    copies_after: list = field(default_factory=list)  # (source_path, Item): duplicates of new items
    missing: list = field(default_factory=list)   # (row_id, path): gone from disk
    excluded: list = field(default_factory=list)  # (row_id, path): in an excluded folder, to be removed
    excluded_dirs: list[str] = field(default_factory=list)  # excluded folders the walk came across and skipped
    held_back: list[HeldBack] = field(default_factory=list)  # gone, but kept: their folder is unavailable
    warnings: list[str] = field(default_factory=list)  # files that could not be read while planning

    @property
    def duplicates(self) -> int:
        return len(self.copies) + len(self.copies_after)

    @property
    def has_changes(self) -> bool:
        return bool(self.touched or self.moved or self.copies or self.analyse or self.copies_after
                    or self.missing or self.excluded)


@dataclass
class IndexReport:
    plan: IndexPlan | None         # None only if cancelled while still scanning
    dry_run: bool = False
    analysed: int = 0              # images whose analysis was committed
    errors: int = 0                # of those, how many failed (stored with their error)
    kept: int = 0                  # re-analysed but failed, same content: the stored analysis is kept
    cancelled: bool = False


@dataclass
class PrunePlan:
    missing: list[tuple[int, str]]  # (row_id, path) of entries whose file is gone
    dry_run: bool = False
    held_back: list[HeldBack] = field(default_factory=list)  # gone, but kept: their folder is unavailable


@dataclass
class ReembedReport:
    """Switching the index to another embedding model. A dry run fills in the counts only."""
    model_from: str | None
    model_to: str
    to_embed: int = 0          # distinct images still to embed with the new model
    staged: int = 0            # already embedded by an earlier, interrupted run
    missing: list[str] = field(default_factory=list)  # not found: these lose their embedding, recorded as failed
    embedded: int = 0          # embedded by this run
    errors: int = 0            # of those, how many could not be read or embedded
    applied: bool = False      # the index now uses model_to
    cancelled: bool = False    # stopped early; what was embedded is kept for the next run
    caught_up: int = 0         # of `embedded`, images that were indexed while the run was going on
    unsettled: bool = False    # images kept arriving: not switched yet; staged work is kept for the next run
    dry_run: bool = False

    @property
    def needed(self) -> bool:
        """False when the index already uses the model (or has no embeddings to replace)."""
        return self.model_from is not None and self.model_from != self.model_to


@dataclass(frozen=True)
class Pending:
    """Ways in which the index lags behind the current settings."""
    index_model: str | None        # the model the stored embeddings came from, if there are any
    wanted_model: str | None       # the settings' embedding model, if set
    stale_ocr: int = 0             # images whose text came from other OCR settings

    @property
    def model_change(self) -> bool:
        return bool(self.index_model and self.wanted_model and self.index_model != self.wanted_model)

    def __bool__(self) -> bool:
        return self.model_change or self.stale_ocr > 0


@dataclass(frozen=True)
class OcrModelChoice:
    """A recognition model RapidOCR offers, and the parameters that select it."""
    version: str               # e.g. "PP-OCRv5"
    model_type: str            # size: tiny, small, mobile, server, ...
    langs: tuple[str, ...]     # recognition languages this size exists for


@dataclass(frozen=True)
class CategoryChange:
    old: str | None
    new: str
    count: int


@dataclass
class RecategorizePlan:
    total: int                         # images with an embedding
    changes: list[CategoryChange]      # most frequent first
    dry_run: bool = False
    cancelled: bool = False

    @property
    def changed(self) -> int:
        return sum(c.count for c in self.changes)


@dataclass
class CategoriesDiff:
    """The effect of writing a category mapping to categories.json."""
    path: Path
    existed: bool
    added: dict[str, str] = field(default_factory=dict)
    removed: dict[str, str] = field(default_factory=dict)
    changed: dict[str, tuple[str, str]] = field(default_factory=dict)  # name -> (old prompt, new prompt)
    dry_run: bool = False
    broken: str | None = None      # the file being replaced could not be read: why
    backup: Path | None = None     # where that file was copied before it was replaced

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.changed or not self.existed or self.broken)
