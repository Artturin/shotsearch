"""shotsearch core: indexing, search and categories, with no user interface.

Nothing in this package prints, parses arguments, exits the process or imports
a UI library. Operations return dataclasses and raise `ShotsearchError`
subclasses; long ones report through a progress callback and stop when their
`CancelToken` is set. Frontends (shotsearch.cli, shotsearch.gui) hold a
`ShotSearch` and render what it returns.
"""
from shotsearch.core.config import (
    DEFAULT_CATEGORIES,
    DEFAULT_MODEL,
    IMAGE_EXTS,
    KNOWN_MODELS,
    PROG,
    categories_file,
    config_file,
    default_db,
    default_jobs,
)
from shotsearch.core.errors import (
    CategoriesError,
    CategoriesExistError,
    EmptyQueryError,
    MissingDependencyError,
    ModelMismatchError,
    NoEmbeddingsError,
    NotIndexedError,
    OperationCancelled,
    PathNotFoundError,
    SettingsError,
    SettingsExistError,
    ShotsearchError,
    SQLiteTooOldError,
    UnknownCategoryError,
)
from shotsearch.core.images import load_image, load_thumbnail, supported_extensions
from shotsearch.core.models import EmbedderLike, ModelManager, available_ocr_models, ocr_model_params
from shotsearch.core.service import ShotSearch
from shotsearch.core.settings import Settings, SettingsDiff, ocr_fingerprint
from shotsearch.core.types import (
    HL_END,
    HL_START,
    CancelToken,
    CategoriesDiff,
    CategoryChange,
    CategoryCount,
    ImageRecord,
    IndexOptions,
    IndexPlan,
    IndexReport,
    Item,
    ModelState,
    ModelStatus,
    OcrModelChoice,
    Pending,
    ProgressCallback,
    ProgressEvent,
    PrunePlan,
    RecategorizePlan,
    ReembedReport,
    SearchMode,
    SearchQuery,
    SearchResult,
    Stage,
    Stats,
)

__all__ = [
    "DEFAULT_CATEGORIES", "DEFAULT_MODEL", "HL_END", "HL_START", "IMAGE_EXTS", "KNOWN_MODELS", "PROG",
    "CancelToken", "CategoriesDiff", "CategoriesError", "CategoriesExistError", "CategoryChange",
    "CategoryCount", "EmbedderLike", "EmptyQueryError", "ImageRecord", "IndexOptions", "IndexPlan",
    "IndexReport", "Item", "MissingDependencyError", "ModelManager", "ModelMismatchError", "ModelState",
    "ModelStatus", "NoEmbeddingsError", "NotIndexedError", "OcrModelChoice", "OperationCancelled",
    "PathNotFoundError", "Pending", "ProgressCallback", "ProgressEvent", "PrunePlan", "RecategorizePlan",
    "ReembedReport", "SQLiteTooOldError", "SearchMode", "SearchQuery", "SearchResult", "Settings",
    "SettingsDiff", "SettingsError", "SettingsExistError", "ShotSearch", "ShotsearchError", "Stage",
    "Stats", "UnknownCategoryError", "available_ocr_models", "categories_file", "config_file", "default_db",
    "default_jobs", "load_image", "load_thumbnail", "ocr_fingerprint", "ocr_model_params",
    "supported_extensions",
]
