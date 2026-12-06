"""Constants and the locations of the index and the categories file."""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

PROG = "shotsearch"
# For a new index. Large at 256 px: in the SigLIP 2 paper it scores 82.5 on ImageNet zero-shot and 54.7
# on COCO text-to-image recall, against 78.2 and 52.1 for base at 224 px, most of the way to so400m at
# 384 px (84.1, 55.8), and on a CPU it embeds an image in under a quarter of so400m's time (about 0.2 s
# against 0.9 s; OCR takes about 1.3 s). An index keeps the model it was built with: changing this only
# changes what new indexes use. Details: docs/ai/reference.md, Configuration.
DEFAULT_MODEL = "google/siglip2-large-patch16-256"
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
# Indexed by one frame each (core/video.py). Not .ts: that is far more often TypeScript than MPEG-TS.
VIDEO_EXTS = frozenset({".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".asf", ".flv", ".mpg",
                        ".mpeg", ".m2ts", ".mts", ".3gp", ".3g2", ".ogv"})
SEARCH_POOL = 50  # candidates taken from each retriever before fusion
RRF_K = 60
# Bump when classify() or the way prompts are embedded changes: labels stored
# under an older value are reported as stale until a recategorize is run.
CATEGORY_SCORING = 2
BUSY_TIMEOUT_MS = 5000

# Edit these, or put your own in categories.json in config_dir() ({"name": "prompt", ...})
# and recategorize.
DEFAULT_CATEGORIES = {
    # Kinds of screenshot rather than one catch-all "screenshot", which took nearly every image.
    "chat": "a screenshot of a chat conversation in a messaging app",
    "web_page": "a screenshot of a web page in a browser",
    "social_media": "a screenshot of a social media post",
    "terminal": "a screenshot of a terminal window with text",
    "code": "a screenshot of source code in a code editor",
    "video_game": "a screenshot of a video game",
    # Not "a still frame from a video": that took photos from "photo".
    "video": "a screenshot of a video player playing a video",
    "map": "a screenshot of a map",
    "app": "a screenshot of an application window with buttons and menus",
    "anime": "an anime or manga style illustration",
    "meme": "a meme with caption text",
    "photo": "a photo taken with a camera",
    "document": "a scanned document, receipt or page of text",
    "diagram": "a chart, graph or diagram",
    "digital_art": "a digital painting or 3D render",
    "cartoon": "a western cartoon or comic",
}


def app_dir(xdg_var: str, xdg_fallback: str, windows_var: str, windows_fallback: str,
            environ: Mapping[str, str], platform: str) -> Path:
    """`$<xdg_var>/shotsearch` when that is set, on every platform. Otherwise Windows' own place
    (`%<windows_var>%`, else `~/<windows_fallback>`), or `~/<xdg_fallback>` elsewhere."""
    if environ.get(xdg_var):
        return Path(environ[xdg_var]) / PROG
    if platform == "win32":
        return Path(environ.get(windows_var) or Path.home() / windows_fallback) / PROG
    return Path.home() / xdg_fallback / PROG


def config_dir(environ: Mapping[str, str] = os.environ, platform: str = sys.platform) -> Path:
    """Where the default profile's categories.json and config.json live; named profiles are below it.
    On Windows %APPDATA%: settings roam with the user."""
    return app_dir("XDG_CONFIG_HOME", ".config", "APPDATA", "AppData/Roaming", environ, platform)


def data_dir(environ: Mapping[str, str] = os.environ, platform: str = sys.platform) -> Path:
    """Where the default profile's index lives. On Windows %LOCALAPPDATA%: the index is large and
    lists this machine's files, so it must not roam."""
    return app_dir("XDG_DATA_HOME", ".local/share", "LOCALAPPDATA", "AppData/Local", environ, platform)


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


REPLACE_PATIENCE = 1.0  # seconds Windows keeps trying to replace a file another program holds


def replace_file(src: Path, dst: Path, platform: str = sys.platform, replace=None, sleep=None):
    """`os.replace(src, dst)`. Windows cannot replace a file that another program has open (an
    editor, a virus scanner, the search indexer) until it lets go, so there PermissionError is
    retried for REPLACE_PATIENCE seconds. Elsewhere it is final."""
    import time
    replace, sleep = replace or os.replace, sleep or time.sleep
    if platform == "win32":
        step = 0.05
        for _ in range(round(REPLACE_PATIENCE / step)):
            try:
                return replace(src, dst)
            except PermissionError:
                sleep(step)
    return replace(src, dst)


def write_text_atomic(path: Path, text: str):
    """Replace `path` with `text` all at once: a crash or a full disk leaves the old file, never a
    truncated one. The file keeps its permissions; a new one gets the usual ones (umask). A symlink
    stays one: the file it points to is replaced (config linked from a dotfiles folder), else the
    link would be swapped for a file and stop following it."""
    import stat
    import uuid
    if path.is_symlink():
        path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    # 0o666 & ~umask, as open() does. O_BINARY (Windows only): else the C runtime turns each \n,
    # already \r\n from the text layer below, into \r\r\n
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        replace_file(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:  # make the rename itself durable; not every filesystem lets a directory be fsynced
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
