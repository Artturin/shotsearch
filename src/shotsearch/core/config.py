"""Constants and the locations of the index and the categories file."""
from __future__ import annotations

import os
from pathlib import Path

PROG = "shotsearch"
DEFAULT_MODEL = "google/siglip2-base-patch16-224"
# Offered by frontends when choosing an embedding model; any Hugging Face SigLIP id works.
KNOWN_MODELS = (
    "google/siglip2-base-patch16-224",
    "google/siglip2-base-patch16-256",
    "google/siglip2-base-patch16-384",
    "google/siglip2-large-patch16-256",
    "google/siglip2-large-patch16-384",
    "google/siglip2-so400m-patch14-384",
)
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
SEARCH_POOL = 50  # candidates taken from each retriever before fusion
RRF_K = 60
# Bump when classify() or the way prompts are embedded changes: labels stored
# under an older value are reported as stale until a recategorize is run.
CATEGORY_SCORING = 2
BUSY_TIMEOUT_MS = 5000

# Edit these, or put your own in $XDG_CONFIG_HOME/shotsearch/categories.json
# ({"name": "prompt", ...}) and recategorize.
DEFAULT_CATEGORIES = {
    "screenshot": "a screenshot of a computer or phone screen",
    "anime": "an anime or manga style illustration",
    "meme": "a meme with caption text",
    "photo": "a photo taken with a camera",
    "document": "a scanned document, receipt or page of text",
    "diagram": "a chart, graph or diagram",
    "digital_art": "a digital painting or 3D render",
    "cartoon": "a western cartoon or comic",
}


def xdg(var: str, fallback: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / fallback) / PROG


def config_dir() -> Path:
    """Where the default profile's categories.json and config.json live; named profiles are below it."""
    return xdg("XDG_CONFIG_HOME", ".config")


def data_dir() -> Path:
    return xdg("XDG_DATA_HOME", ".local/share")


def default_db() -> Path:
    """The default profile's index, unless its config.json names another."""
    return Path(os.environ.get("SHOTSEARCH_DB") or data_dir() / "index.db")


def categories_file() -> Path:
    return config_dir() / "categories.json"


def config_file() -> Path:
    return config_dir() / "config.json"


def default_jobs() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def backup_broken(path: Path) -> Path:
    """Copy a file that cannot be read aside before it is replaced: `<name>.broken-<time>`."""
    import shutil
    import time
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = path.with_name(f"{path.name}.broken-{stamp}")
    n = 1
    while target.exists():
        n += 1
        target = path.with_name(f"{path.name}.broken-{stamp}-{n}")
    shutil.copy2(path, target)
    return target
