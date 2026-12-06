"""User settings: which models to use. Built-in defaults, or the user's config.json.

    {
      "embedding_model": "google/siglip2-large-patch16-256",
      "device": "auto",
      "ocr": {"Rec.lang_type": "korean", "Rec.ocr_version": "PP-OCRv5", "Rec.model_type": "mobile"}
    }

Every key is optional. `ocr` holds RapidOCR parameters as they are. Three more keys say where
things are: "db" (the index file), "folders" (the picture folders `index` goes through when
it is given none) and "exclude" (folders inside those that `index` skips, with everything below
them). A relative path is relative to the config file.

A named profile's config.json is laid over the default profile's: it inherits the model keys
it does not set itself. "db", "folders" and "exclude" are never inherited.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from shotsearch.core.config import backup_broken, write_text_atomic
from shotsearch.core.errors import SettingsError, SettingsExistError

DEFAULT_DEVICE = "auto"
# OCR parameters that change speed or logging but not the text that comes out
_NOT_IN_FINGERPRINT = ("EngineConfig.", "Global.log_level")


MODEL_KEYS = ("embedding_model", "device", "ocr")  # inherited from the default profile, key by key
LOCATION_KEYS = ("db", "folders", "exclude")        # a profile's own, never inherited


@dataclass(frozen=True)
class Settings:
    embedding_model: str | None = None        # None: keep the index's model; the default for a new index
    device: str = DEFAULT_DEVICE              # torch device for the embedding model: auto, cpu, cuda, ...
    ocr: dict = field(default_factory=dict)   # RapidOCR params, e.g. {"Rec.lang_type": "korean"}
    db: str | None = None                     # index file; None: the profile's standard location
    folders: tuple[str, ...] = ()             # picture folders to index when no paths are given
    exclude: tuple[str, ...] = ()             # folders that indexing skips, with everything below them

    def to_dict(self) -> dict:
        """Every key, as compared and shown."""
        return {"embedding_model": self.embedding_model, "device": self.device, "ocr": dict(self.ocr),
                "db": self.db, "folders": list(self.folders), "exclude": list(self.exclude)}

    def to_file(self, inherited: Settings | None = None) -> dict:
        """What goes into config.json: locations only when set and, with `inherited`,
        only the model keys that differ from it (the rest keep following the default profile)."""
        full = self.to_dict()
        base = inherited.to_dict() if inherited is not None else None
        out = {k: full[k] for k in MODEL_KEYS if base is None or full[k] != base[k]}
        out.update({k: full[k] for k in LOCATION_KEYS if full[k]})
        return out


@dataclass
class SettingsDiff:
    """The effect of writing settings to config.json."""
    path: Path
    existed: bool
    changed: dict[str, tuple[object, object]] = field(default_factory=dict)  # key -> (old, new)
    dry_run: bool = False
    broken: str | None = None      # the file being replaced could not be read: why
    backup: Path | None = None     # where that file was copied before it was replaced

    @property
    def has_changes(self) -> bool:
        return bool(self.changed or not self.existed or self.broken)


def parse_settings(data, path: Path | None = None) -> Settings:
    if not isinstance(data, dict):
        raise SettingsError('expected a JSON object like {"embedding_model": "...", "device": "auto", "ocr": {}}', path)
    unknown = sorted(set(data) - {*MODEL_KEYS, *LOCATION_KEYS})
    if unknown:
        raise SettingsError(f"unknown setting(s): {', '.join(map(str, unknown))}", path)
    model = data.get("embedding_model")
    if model is not None and not (isinstance(model, str) and model.strip()):
        raise SettingsError("embedding_model must be a model name or null", path)
    device = data.get("device", DEFAULT_DEVICE)
    if not (isinstance(device, str) and device.strip()):
        raise SettingsError("device must be a name such as auto, cpu or cuda", path)
    ocr = data.get("ocr")
    ocr = {} if ocr is None else ocr
    if not isinstance(ocr, dict) or not all(isinstance(k, str) for k in ocr):
        raise SettingsError('ocr must be an object of RapidOCR parameters, e.g. {"Rec.lang_type": "korean"}', path)
    db = data.get("db")
    if db is not None and not (isinstance(db, str) and db.strip()):
        raise SettingsError("db must be the path of the index file, or null", path)
    folders = data.get("folders")
    folders = [] if folders is None else folders
    if not isinstance(folders, list) or not all(isinstance(f, str) and f.strip() for f in folders):
        raise SettingsError('folders must be a list of paths, e.g. ["~/Pictures/Screenshots"]', path)
    exclude = data.get("exclude")
    exclude = [] if exclude is None else exclude
    if not isinstance(exclude, list) or not all(isinstance(f, str) and f.strip() for f in exclude):
        raise SettingsError('exclude must be a list of paths, e.g. ["~/Pictures/Screenshots/raw"]', path)
    return Settings(embedding_model=model.strip() if model else None, device=device.strip(), ocr=dict(ocr),
                    db=db.strip() if db else None, folders=tuple(f.strip() for f in folders),
                    exclude=tuple(f.strip() for f in exclude))


def _read(path: Path) -> dict:
    """The JSON object in `path` ({} if there is no file), checked to be usable settings."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SettingsError(str(e), path) from e
    parse_settings(data, path)
    return data


def load_settings(path: Path, inherit: Path | None = None) -> Settings:
    """The settings in `path`, or the built-in defaults if it does not exist.

    With `inherit` (the default profile's config.json), model keys missing from `path` come from there.
    """
    own = _read(path)
    base = _read(inherit) if inherit is not None else {}
    return parse_settings({**{k: base[k] for k in MODEL_KEYS if k in base}, **own}, path)


def _read_or_nothing(path: Path | None) -> tuple[dict, SettingsError | None]:
    if path is None:
        return {}, None
    try:
        return _read(path), None
    except SettingsError as e:
        return {}, e


def write_settings(path: Path, settings: Settings, *, dry_run: bool = False, overwrite: bool = True,
                   inherit: Path | None = None) -> SettingsDiff:
    """Write config.json. Returns what changes against the current settings; a dry run only does that.

    A config.json that cannot be read is replaced (copied aside first, see `SettingsDiff.backup`),
    so that it can be repaired from a frontend; the diff is then against what would be in effect
    without it. An inherited file that cannot be read counts as the built-in defaults.
    """
    new = parse_settings(settings.to_dict())
    existed = path.exists()
    if existed and not overwrite:
        raise SettingsExistError(path)
    own, broken = _read_or_nothing(path)
    base, _ = _read_or_nothing(inherit)
    inherited = {k: base[k] for k in MODEL_KEYS if k in base}
    old = parse_settings({**inherited, **own}, path).to_dict()
    diff = SettingsDiff(path=path, existed=existed, dry_run=dry_run,
                        changed={k: (old[k], v) for k, v in new.to_dict().items() if old[k] != v},
                        broken=broken.reason if broken else None)
    if not dry_run:
        content = new.to_file(parse_settings(inherited) if inherit is not None else None)
        if broken:
            diff.backup = backup_broken(path)
        write_text_atomic(path, json.dumps(content, indent=2, ensure_ascii=False) + "\n")
    return diff


def resolve_path(text: str, relative_to: Path) -> Path:
    """A path from a config file: `~` expanded, a relative one taken from the file's directory."""
    path = Path(text).expanduser()
    return path if path.is_absolute() else relative_to / path


def ocr_fingerprint(params: dict | None) -> str:
    """Identifies the OCR settings that produced an image's stored text. "{}" is RapidOCR as shipped."""
    relevant = {k: v for k, v in (params or {}).items() if not k.startswith(_NOT_IN_FINGERPRINT)}
    return json.dumps(relevant, sort_keys=True, ensure_ascii=False)
