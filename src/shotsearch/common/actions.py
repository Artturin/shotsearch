"""Small workflows over the core that every frontend offers the same way: a dry-run
preview, then the real thing. They run on a worker thread and return plain data."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from shotsearch.core import (
    CancelToken,
    CategoriesDiff,
    IndexOptions,
    IndexReport,
    NoEmbeddingsError,
    Pending,
    RecategorizePlan,
    ReembedReport,
    Settings,
    SettingsDiff,
    ShotSearch,
    default_jobs,
)


def run_index(core: ShotSearch, opts: IndexOptions, *, dry_run: bool, remember: bool, cancel: CancelToken,
              progress=None) -> IndexReport:
    """Index, then (if asked, and the run was a real one) add the folder to the profile's "folders".
    Runs on the writer thread."""
    report = core.index(opts, dry_run=dry_run, progress=progress, cancel=cancel)
    if remember and not dry_run and report.plan is not None and opts.paths:
        # compared and stored as the folder the run walked (the index resolves its roots the same way):
        # ~/x, /home/u/x and /home/u/x/ are one folder
        settings = core.settings()
        known = {folder.resolve() for folder in core.folders()}
        new = []
        for path in (Path(p).expanduser().resolve() for p in opts.paths):
            if path not in known:
                known.add(path)
                new.append(str(path))
        if new:
            core.write_settings(replace(settings, folders=(*settings.folders, *new)))
    return report


@dataclass
class CategoriesOutcome:
    """A dry run or an applied change: the file's diff and the images' re-labelling."""
    diff: CategoriesDiff
    plan: RecategorizePlan | None  # None: nothing is indexed yet, so there is nothing to re-label


def preview_categories(core: ShotSearch, categories: dict[str, str]) -> CategoriesOutcome:
    """Dry run of both steps; writes nothing. Runs on a reader thread."""
    diff = core.write_categories(categories, dry_run=True)
    try:
        plan = core.recategorize(dry_run=True, categories=categories)
    except NoEmbeddingsError:
        plan = None
    return CategoriesOutcome(diff, plan)


def apply_categories(core: ShotSearch, categories: dict[str, str], cancel: CancelToken) -> CategoriesOutcome:
    """Write categories.json, then re-label every image. Runs on the writer thread."""
    diff = core.write_categories(categories)
    try:
        plan = core.recategorize(cancel=cancel)
    except NoEmbeddingsError:
        plan = None
    return CategoriesOutcome(diff, plan)


@dataclass
class SettingsOutcome:
    """A dry run or an applied change: the file's diff and what it means for the index."""
    diff: SettingsDiff
    reembed: ReembedReport | None  # None: no embedding model is set, the index keeps its own
    pending: Pending               # what in the index lags behind these settings


def _settings_index(core: ShotSearch, settings: Settings, diff: SettingsDiff) -> ShotSearch:
    """The index these settings are for. When they change "db", that is the file the frontend reopens
    the profile on afterwards, not the one open now: a model change applies there. Close it if new."""
    return core.on_index(core.configured_db(settings)) if "db" in diff.changed else core


def preview_settings(core: ShotSearch, settings: Settings) -> SettingsOutcome:
    """Dry run of everything Apply would do; writes nothing. Runs on a reader thread."""
    diff = core.write_settings(settings, dry_run=True)
    target = _settings_index(core, settings, diff)
    try:
        reembed = target.reembed(settings.embedding_model, dry_run=True) if settings.embedding_model else None
        return SettingsOutcome(diff, reembed, target.pending(settings=settings))
    finally:
        if target is not core:
            target.close()


def apply_settings(core: ShotSearch, settings: Settings, cancel: CancelToken, progress=None) -> SettingsOutcome:
    """Write config.json, switch the device, and re-embed if the model changed (in the index file the
    settings name). Runs on the writer thread."""
    diff = core.write_settings(settings)
    core.models.set_device(settings.device)
    target = _settings_index(core, settings, diff)
    try:
        reembed = None
        if settings.embedding_model:
            reembed = target.reembed(settings.embedding_model, jobs=default_jobs(), progress=progress, cancel=cancel)
        return SettingsOutcome(diff, reembed, target.pending())
    finally:
        if target is not core:
            target.close()
