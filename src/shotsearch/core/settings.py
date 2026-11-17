"""User settings: which models to use. Built-in defaults, or the user's config.json.

    {
      "embedding_model": "google/siglip2-base-patch16-224",
      "device": "auto",
      "ocr": {"Rec.lang_type": "korean", "Rec.ocr_version": "PP-OCRv5", "Rec.model_type": "mobile"}
    }

Every key is optional. `ocr` holds RapidOCR parameters as they are.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from shotsearch.core.errors import SettingsError, SettingsExistError

DEFAULT_DEVICE = "auto"
# OCR parameters that change speed or logging but not the text that comes out
_NOT_IN_FINGERPRINT = ("EngineConfig.", "Global.log_level")


@dataclass(frozen=True)
class Settings:
    embedding_model: str | None = None        # None: keep the index's model; the default for a new index
    device: str = DEFAULT_DEVICE              # torch device for the embedding model: auto, cpu, cuda, ...
    ocr: dict = field(default_factory=dict)   # RapidOCR params, e.g. {"Rec.lang_type": "korean"}

    def to_dict(self) -> dict:
        return {"embedding_model": self.embedding_model, "device": self.device, "ocr": dict(self.ocr)}


@dataclass
class SettingsDiff:
    """The effect of writing settings to config.json."""
    path: Path
    existed: bool
    changed: dict[str, tuple[object, object]] = field(default_factory=dict)  # key -> (old, new)
    dry_run: bool = False

    @property
    def has_changes(self) -> bool:
        return bool(self.changed or not self.existed)


def parse_settings(data, path: Path | None = None) -> Settings:
    if not isinstance(data, dict):
        raise SettingsError('expected a JSON object like {"embedding_model": "...", "device": "auto", "ocr": {}}', path)
    unknown = sorted(set(data) - {"embedding_model", "device", "ocr"})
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
    return Settings(embedding_model=model.strip() if model else None, device=device.strip(), ocr=dict(ocr))


def load_settings(path: Path) -> Settings:
    """The settings in `path`, or the built-in defaults if it does not exist."""
    if not path.exists():
        return Settings()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SettingsError(str(e), path) from e
    return parse_settings(data, path)


def write_settings(path: Path, settings: Settings, *, dry_run: bool = False,
                   overwrite: bool = True) -> SettingsDiff:
    """Write config.json. Returns what changes against the current settings; a dry run only does that."""
    new = parse_settings(settings.to_dict())
    existed = path.exists()
    if existed and not overwrite:
        raise SettingsExistError(path)
    old = load_settings(path).to_dict()
    diff = SettingsDiff(path=path, existed=existed, dry_run=dry_run,
                        changed={k: (old[k], v) for k, v in new.to_dict().items() if old[k] != v})
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(new.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return diff


def ocr_fingerprint(params: dict | None) -> str:
    """Identifies the OCR settings that produced an image's stored text. "{}" is RapidOCR as shipped."""
    relevant = {k: v for k, v in (params or {}).items() if not k.startswith(_NOT_IN_FINGERPRINT)}
    return json.dumps(relevant, sort_keys=True, ensure_ascii=False)
