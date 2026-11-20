"""Typed errors raised by the core. Frontends decide how to word and show them."""
from __future__ import annotations

from pathlib import Path


class ShotsearchError(Exception):
    """Base class for everything the core raises on purpose."""


class OperationCancelled(ShotsearchError):
    """A long operation saw its cancel token set and stopped."""

    def __init__(self):
        super().__init__("cancelled")


class SQLiteTooOldError(ShotsearchError):
    def __init__(self, version: str):
        self.version = version
        super().__init__(f"SQLite {version} is too old; the FTS5 trigram tokenizer needs 3.34+")


class PathNotFoundError(ShotsearchError):
    def __init__(self, path: str):
        self.path = path
        super().__init__(f"no such file or directory: {path}")


class ModelMismatchError(ShotsearchError):
    """The index holds embeddings from another model; mixing them breaks search."""

    def __init__(self, stored: str, requested: str):
        self.stored, self.requested = stored, requested
        super().__init__(f"index was built with {stored}, not {requested}; mixing embedding models breaks "
                         "search. Re-embed the index to switch models")


class IndexModelChangedError(ShotsearchError):
    """The index switched embedding model (a re-embed, maybe in another process) after this index
    run was planned. Its images would get the old model's vectors: index again instead."""

    def __init__(self, planned: str, stored: str):
        self.planned, self.stored = planned, stored
        super().__init__(f"the index switched to {stored} while this run was preparing {planned}; "
                         "the images analysed so far are kept, index again for the rest")


class UnknownCategoryError(ShotsearchError):
    def __init__(self, category: str, known: list[str]):
        self.category, self.known = category, known
        super().__init__(f"no images in category {category!r}; "
                         f"the index has: {', '.join(known) or '(nothing yet)'}")


class EmptyQueryError(ShotsearchError):
    def __init__(self):
        super().__init__("a search needs a query, a category, or both")


class NotIndexedError(ShotsearchError):
    def __init__(self, path: str):
        self.path = path
        super().__init__(f"not in index: {path}")


class NoEmbeddingsError(ShotsearchError):
    def __init__(self):
        super().__init__("the index has no embeddings yet; index some images first")


class CategoriesError(ShotsearchError):
    """categories.json (or a category mapping handed to the core) is unusable."""

    def __init__(self, reason: str, path: Path | None = None):
        self.reason, self.path = reason, path
        super().__init__(f"{path}: {reason}" if path else reason)


class CategoriesExistError(ShotsearchError):
    def __init__(self, path: Path):
        self.path = path
        super().__init__(f"{path} already exists")


class SettingsError(ShotsearchError):
    """config.json (or settings handed to the core) is unusable."""

    def __init__(self, reason: str, path: Path | None = None):
        self.reason, self.path = reason, path
        super().__init__(f"{path}: {reason}" if path else reason)


class SettingsExistError(ShotsearchError):
    def __init__(self, path: Path):
        self.path = path
        super().__init__(f"{path} already exists")


class MissingDependencyError(ShotsearchError):
    """An optional or broken install: `component` is "ocr" or "embeddings"."""

    def __init__(self, component: str, detail: str):
        self.component, self.detail = component, detail
        super().__init__(detail)


class ProfileError(ShotsearchError):
    """An unusable profile name, or a profile that does not exist (or already does)."""

    def __init__(self, reason: str, name: str | None = None):
        self.reason, self.name = reason, name
        super().__init__(reason)


class NoFoldersError(ShotsearchError):
    """An index run was given no paths and the profile has no folders configured."""

    def __init__(self, settings_path: Path):
        self.settings_path = settings_path
        super().__init__(f'nothing to index: no paths given and no "folders" in {settings_path}')
