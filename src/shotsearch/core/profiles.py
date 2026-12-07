"""Profiles: separate indexes, each with its own (or the default profile's) categories and settings.

    ~/.config/shotsearch/                      the default profile's files
        config.json  categories.json
        profiles/<name>/config.json            a named profile's own files, both optional
        profiles/<name>/categories.json
    ~/.local/share/shotsearch/
        index.db                               the default profile's index
        profiles/<name>/index.db               a named profile's, unless its config.json sets "db"

Those are the Linux places ($XDG_CONFIG_HOME and $XDG_DATA_HOME move them). On Windows they are
%APPDATA%\\shotsearch and %LOCALAPPDATA%\\shotsearch, unless the XDG variables are set.

A named profile without a categories.json uses the default profile's. Its
config.json is merged key by key over the default profile's, except "db",
"folders" and "exclude", which are always its own.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from shotsearch.core.config import config_dir, data_dir
from shotsearch.core.errors import ProfileError

DEFAULT_PROFILE = "default"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Device names Windows reserves, with any extension, and names it would cut the final dot off
_WINDOWS_RESERVED = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?|.*\.", re.IGNORECASE)


@dataclass(frozen=True)
class Profile:
    name: str | None   # None: the default profile
    config_dir: Path
    data_dir: Path

    @property
    def is_default(self) -> bool:
        return self.name is None

    @property
    def label(self) -> str:
        return self.name or DEFAULT_PROFILE

    @property
    def settings_path(self) -> Path:
        return self.config_dir / "config.json"

    @property
    def categories_path(self) -> Path:
        return self.config_dir / "categories.json"

    @property
    def standard_db(self) -> Path:
        """Where the index is unless config.json says otherwise."""
        return self.data_dir / "index.db"


def default_profile() -> Profile:
    return Profile(None, config_dir(), data_dir())


def selected_profile_name() -> str | None:
    """The profile chosen through the environment (SHOTSEARCH_PROFILE), if any."""
    return os.environ.get("SHOTSEARCH_PROFILE") or None


def _named(name: str) -> Profile:
    if not _NAME.fullmatch(name):
        raise ProfileError(f"not a usable profile name: {name!r} (letters, digits, '.', '_' and '-')", name)
    return Profile(name, config_dir() / "profiles" / name, data_dir() / "profiles" / name)


def list_profiles() -> list[str]:
    """The named profiles, sorted. The default profile always exists and is not listed."""
    root = config_dir() / "profiles"
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and _NAME.fullmatch(p.name)
                  and p.name != DEFAULT_PROFILE)


def resolve_profile(name: str | None) -> Profile:
    """The profile called `name`; None or "default" is the default one. Raises ProfileError
    for a name that does not exist, so a typo cannot quietly start an empty index."""
    if name is None or name == DEFAULT_PROFILE:
        return default_profile()
    profile = _named(name)
    if not profile.config_dir.is_dir():
        known = ", ".join([DEFAULT_PROFILE, *list_profiles()])
        raise ProfileError(f"no profile {name!r}; there is: {known}", name)
    return profile


def create_profile(name: str, *, dry_run: bool = False) -> Profile:
    """Make a new, empty profile (it then uses the default profile's categories and models)."""
    if name == DEFAULT_PROFILE:
        raise ProfileError(f"{DEFAULT_PROFILE!r} is the name of the profile that always exists", name)
    profile = _named(name)
    # Refused on every system, so that profiles can move between them. Only here: a profile made
    # under such a name before (on Linux) is still listed and opened.
    if _WINDOWS_RESERVED.fullmatch(name):
        raise ProfileError(f"{name!r} cannot be a folder name on Windows; choose another profile name", name)
    if profile.config_dir.exists():
        raise ProfileError(f"profile {name!r} already exists ({profile.config_dir})", name)
    if not dry_run:
        profile.config_dir.mkdir(parents=True)
    return profile
