"""The category list: built-in defaults or the user's categories.json."""
from __future__ import annotations

import json
from pathlib import Path

from shotsearch.core.config import CATEGORY_SCORING, DEFAULT_CATEGORIES, backup_broken
from shotsearch.core.db import get_meta
from shotsearch.core.errors import CategoriesError, CategoriesExistError
from shotsearch.core.types import CategoriesDiff


def validate_categories(data, path: Path | None = None) -> dict[str, str]:
    if not isinstance(data, dict) or not data or not all(
        isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in data.items()
    ):
        raise CategoriesError('expected a JSON object like {"name": "prompt", ...}', path)
    return data


def load_categories(path: Path) -> dict[str, str]:
    """The categories in `path`, or the built-in defaults if it does not exist."""
    if not path.exists():
        return dict(DEFAULT_CATEGORIES)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CategoriesError(str(e), path) from e
    return validate_categories(data, path)


def diff_categories(old: dict[str, str], new: dict[str, str], path: Path, existed: bool,
                    dry_run: bool) -> CategoriesDiff:
    return CategoriesDiff(
        path=path, existed=existed, dry_run=dry_run,
        added={k: v for k, v in new.items() if k not in old},
        removed={k: v for k, v in old.items() if k not in new},
        changed={k: (old[k], v) for k, v in new.items() if k in old and old[k] != v},
    )


def write_categories(path: Path, categories: dict[str, str], *, dry_run: bool = False,
                     overwrite: bool = True, current: dict[str, str] | None = None) -> CategoriesDiff:
    """Write categories.json. Returns what changes against the current list; a dry run only does that.

    `current` is the list in effect when it does not come from `path` (a profile using the default
    one's, or `path` cannot be read). A file that cannot be read is replaced, copied aside first
    (see `CategoriesDiff.backup`), so that it can be repaired from a frontend.
    """
    validate_categories(categories)
    existed = path.exists()
    if existed and not overwrite:
        raise CategoriesExistError(path)
    broken = None
    try:
        own = load_categories(path)
    except CategoriesError as e:
        own, broken = dict(DEFAULT_CATEGORIES), e.reason
    diff = diff_categories(own if current is None else current, categories, path, existed, dry_run)
    diff.broken = broken
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        if broken:
            diff.backup = backup_broken(path)
        path.write_text(json.dumps(categories, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return diff


def categories_fingerprint(cats: dict[str, str]) -> str:
    """What stored category labels were computed from."""
    return json.dumps({"scoring": CATEGORY_SCORING, "categories": cats}, sort_keys=True)


def categories_stale(con, cats: dict[str, str]) -> bool:
    """True if images were labelled with other categories (or older scoring) than the current ones."""
    if not con.execute("SELECT 1 FROM files WHERE category IS NOT NULL LIMIT 1").fetchone():
        return False
    return get_meta(con, "categories") != categories_fingerprint(cats)
