"""`ShotSearch`: the one object a frontend holds. Everything a UI can do goes through it."""
from __future__ import annotations

from pathlib import Path

from shotsearch.core import categories as _categories
from shotsearch.core import indexer, search
from shotsearch.core import reembed as _reembed
from shotsearch.core import settings as _settings
from shotsearch.core.config import DEFAULT_CATEGORIES, DEFAULT_MODEL, categories_file, config_file, default_db
from shotsearch.core.db import Database, has_embeddings, ocr_settings_column, set_meta, stored_model
from shotsearch.core.errors import (
    ModelMismatchError,
    NoEmbeddingsError,
    NotIndexedError,
    OperationCancelled,
    PathNotFoundError,
)
from shotsearch.core.images import supported_extensions
from shotsearch.core.models import ModelManager, classify
from shotsearch.core.settings import Settings, SettingsDiff
from shotsearch.core.types import (
    CancelToken,
    CategoriesDiff,
    CategoryChange,
    CategoryCount,
    ImageRecord,
    IndexOptions,
    IndexPlan,
    IndexReport,
    Pending,
    ProgressCallback,
    ProgressEvent,
    PrunePlan,
    RecategorizePlan,
    ReembedReport,
    SearchQuery,
    SearchResult,
    Stage,
    Stats,
)


class ShotSearch:
    """An index plus the models that work on it.

    Thread use: any thread may call the read methods (search, get_image, stats,
    dry runs); each gets its own read-only SQLite connection. Run the writing
    methods (index, prune, recategorize) from one worker at a time. Call
    `close()` once no thread is using the object any more.

    Every mutating method takes `dry_run`: it then goes through a read-only
    connection, returns the same plan object, and writes nothing.
    """

    def __init__(self, db_path: Path | None = None, *, models: ModelManager | None = None,
                 categories_path: Path | None = None, settings_path: Path | None = None):
        self.db = Database(Path(db_path) if db_path else default_db())
        self.models = models or ModelManager()
        self._categories_path = categories_path
        self._settings_path = settings_path

    @property
    def db_path(self) -> Path:
        return self.db.path

    @property
    def categories_path(self) -> Path:
        return self._categories_path or categories_file()

    @property
    def settings_path(self) -> Path:
        return self._settings_path or config_file()

    def close(self):
        self.db.close_all()

    # -- settings ------------------------------------------------------------- #

    def settings(self) -> Settings:
        """Which models to use: config.json, or the built-in defaults. Raises SettingsError."""
        return _settings.load_settings(self.settings_path)

    def write_settings(self, settings: Settings, *, dry_run: bool = False) -> SettingsDiff:
        """Write config.json. Changes nothing in the index: see `pending()` for what then lags behind."""
        return _settings.write_settings(self.settings_path, settings, dry_run=dry_run)

    def init_settings(self, *, dry_run: bool = False) -> SettingsDiff:
        """Write a config.json to edit, describing what is in use now. Raises SettingsExistError."""
        con = self.db.reader()
        model = (stored_model(con) if has_embeddings(con) else None) or DEFAULT_MODEL
        return _settings.write_settings(self.settings_path, Settings(embedding_model=model),
                                        dry_run=dry_run, overwrite=False)

    def ocr_params(self, extra: dict | None = None) -> dict:
        """The RapidOCR parameters in effect: the settings' `ocr`, overridden by `extra`."""
        return {**self.settings().ocr, **(extra or {})}

    def pending(self, ocr_params: dict | None = None, settings: Settings | None = None) -> Pending:
        """How the index lags behind the settings (or behind `settings`, to preview a change):
        an embedding model waiting for `reembed`, text from other OCR settings."""
        con = self.db.reader()
        settings = settings or self.settings()
        current = _settings.ocr_fingerprint({**settings.ocr, **(ocr_params or {})})
        column = ocr_settings_column(con)
        stale = con.execute(f"SELECT count(*) FROM files WHERE {column} IS NOT NULL AND {column} != ?",
                            (current,)).fetchone()[0]
        return Pending(index_model=stored_model(con) if has_embeddings(con) else None,
                       wanted_model=settings.embedding_model, stale_ocr=stale)

    # -- reading -------------------------------------------------------------- #

    def search(self, query: SearchQuery) -> list[SearchResult]:
        """Raises EmptyQueryError, UnknownCategoryError. Loads the embedding model unless mode is TEXT."""
        return search.run_search(self.db.reader(), query, self.models)

    def indexed_categories(self) -> list[str]:
        """Categories that at least one indexed image has."""
        return search.indexed_categories(self.db.reader())

    def get_image(self, path: str | Path) -> ImageRecord:
        resolved = str(Path(path).expanduser().resolve())
        r = self.db.reader().execute(
            "SELECT id, path, size, mtime, hash, width, height, ocr_text, ocr_conf, description, category, "
            "category_score, error, indexed_at FROM files WHERE path=?", (resolved,)).fetchone()
        if not r:
            raise NotIndexedError(str(path))
        return ImageRecord(**dict(r))

    def stats(self, with_errors: bool = False) -> Stats:
        con = self.db.reader()
        total = con.execute("SELECT count(*) FROM files").fetchone()[0]
        with_text = con.execute("SELECT count(*) FROM files WHERE ocr_text != ''").fetchone()[0]
        errs = con.execute("SELECT count(*) FROM files WHERE error IS NOT NULL").fetchone()[0]
        # grouped on the '-' stand-in, as the listing always was
        cats = [CategoryCount(None if row["c"] == "-" else row["c"], row["n"], row["s"])
                for row in con.execute("SELECT coalesce(category, '-') c, count(*) n, avg(category_score) s "
                                       "FROM files GROUP BY c ORDER BY n DESC")]
        error_files = [(row["path"], row["error"]) for row in con.execute(
            "SELECT path, error FROM files WHERE error IS NOT NULL")] if with_errors else []
        return Stats(db_path=self.db.path, model=stored_model(con), total=total, with_text=with_text,
                     errors=errs, categories=cats, error_files=error_files)

    # -- categories ----------------------------------------------------------- #

    def categories(self) -> dict[str, str]:
        """The current category prompts: categories.json, or the built-in defaults."""
        return _categories.load_categories(self.categories_path)

    def categories_stale(self) -> bool:
        """True if images were labelled with a different category list than the current one."""
        return _categories.categories_stale(self.db.reader(), self.categories())

    def write_categories(self, categories: dict[str, str], *, dry_run: bool = False) -> CategoriesDiff:
        return _categories.write_categories(self.categories_path, categories, dry_run=dry_run)

    def init_categories(self, *, dry_run: bool = False) -> CategoriesDiff:
        """Write the built-in defaults as a file to edit. Raises CategoriesExistError."""
        return _categories.write_categories(self.categories_path, dict(DEFAULT_CATEGORIES),
                                            dry_run=dry_run, overwrite=False)

    def recategorize(self, *, dry_run: bool = False, categories: dict[str, str] | None = None,
                     progress: ProgressCallback | None = None,
                     cancel: CancelToken | None = None) -> RecategorizePlan:
        """Re-label every image from its stored embedding (seconds, no OCR).

        `categories` overrides categories.json, e.g. to preview unsaved edits with a dry run.
        """
        import numpy as np
        if categories is not None:
            _categories.validate_categories(categories)
        con = self.db.connection(readonly=dry_run)
        model = stored_model(con)
        if not model:
            raise NoEmbeddingsError
        cats = self.categories() if categories is None else categories
        rows = con.execute("SELECT id, category, embedding FROM files WHERE embedding IS NOT NULL").fetchall()
        plan = RecategorizePlan(total=len(rows), changes=[], dry_run=dry_run)
        if not rows:
            return plan
        if progress:
            progress(ProgressEvent(Stage.MODELS, message="loading models"))
        emb = self.models.embedder(model)
        if progress:
            progress(ProgressEvent(Stage.RECATEGORIZE, total=len(rows)))
        mat = np.frombuffer(b"".join(r["embedding"] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        new = classify(mat, emb.texts(list(cats.values())), list(cats), emb.scale)
        changes: dict[tuple, int] = {}
        for r, (cat, _) in zip(rows, new):
            if r["category"] != cat:
                changes[(r["category"], cat)] = changes.get((r["category"], cat), 0) + 1
        plan.changes = [CategoryChange(old, nw, n)
                        for (old, nw), n in sorted(changes.items(), key=lambda kv: -kv[1])]
        if cancel and cancel.cancelled:
            plan.cancelled = True
            return plan
        if not dry_run:
            with con:
                con.executemany("UPDATE files SET category=?, category_score=? WHERE id=?",
                                [(c, s, r["id"]) for r, (c, s) in zip(rows, new)])
                set_meta(con, "categories", _categories.categories_fingerprint(cats))
        if progress:
            progress(ProgressEvent(Stage.RECATEGORIZE, current=len(rows), total=len(rows)))
        return plan

    # -- indexing ------------------------------------------------------------- #

    def plan_index(self, opts: IndexOptions, *, dry_run: bool = True,
                   progress: ProgressCallback | None = None, cancel: CancelToken | None = None) -> IndexPlan:
        """Compare the paths with the index. Writes nothing (with dry_run=False it may create
        an empty index file, as the run that follows needs one).

        Raises PathNotFoundError, ModelMismatchError, OperationCancelled.
        """
        roots = self._resolve(opts.paths)
        con = self.db.connection(readonly=dry_run)
        settings = self.settings()
        prev, embedded = stored_model(con), has_embeddings(con)
        if opts.model is not None:
            model = opts.model
            if prev and prev != model and embedded:
                raise ModelMismatchError(prev, model)
        elif prev and embedded:
            model = prev  # also when the settings ask for another: that takes a reembed(), see pending()
        else:
            model = settings.embedding_model or prev or DEFAULT_MODEL
        plan = indexer.make_plan(con, roots, supported_extensions(), opts.retry_errors, opts.force,
                                 redo_ocr=opts.redo_ocr, ocr_params={**settings.ocr, **(opts.ocr_params or {})},
                                 progress=progress, cancel=cancel)
        plan.model = model
        return plan

    def apply_index(self, plan: IndexPlan, opts: IndexOptions, *, progress: ProgressCallback | None = None,
                    cancel: CancelToken | None = None) -> IndexReport:
        """Carry out a plan from plan_index(dry_run=False). Returns early, with
        `cancelled` set, if the token is set; batches committed by then are kept."""
        return indexer.apply_plan(self.db.writer(), plan, opts, self.models, self.categories(),
                                  progress=progress, cancel=cancel)

    def index(self, opts: IndexOptions, *, dry_run: bool = False, progress: ProgressCallback | None = None,
              cancel: CancelToken | None = None) -> IndexReport:
        """Plan, then (unless dry_run) apply. Never raises OperationCancelled: see `report.cancelled`."""
        try:
            plan = self.plan_index(opts, dry_run=dry_run, progress=progress, cancel=cancel)
        except OperationCancelled:
            return IndexReport(plan=None, dry_run=dry_run, cancelled=True)
        if dry_run:
            return IndexReport(plan=plan, dry_run=True)
        return self.apply_index(plan, opts, progress=progress, cancel=cancel)

    def reembed(self, model: str | None = None, *, dry_run: bool = False, batch_size: int = 16,
                jobs: int = 1, progress: ProgressCallback | None = None,
                cancel: CancelToken | None = None) -> ReembedReport:
        """Switch the index to another embedding model (default: the settings'), keeping the OCR text.

        New embeddings are staged and replace the old ones only once all are there, so
        search keeps working meanwhile and a cancelled run is resumed by the next one.
        """
        con = self.db.connection(readonly=dry_run)
        current = stored_model(con) if has_embeddings(con) else None
        target = model or self.settings().embedding_model or current or DEFAULT_MODEL
        report = _reembed.reembed(con, self.models, self.categories(), target, dry_run=dry_run,
                                  batch_size=batch_size, jobs=jobs, progress=progress, cancel=cancel)
        if report.applied and report.model_from:
            self.models.unload(report.model_from)  # nothing uses it any more
        return report

    def prune(self, paths: list[str | Path] | None = None, *, dry_run: bool = False) -> PrunePlan:
        """Drop index entries whose file is gone (under `paths`, or anywhere). Analyses nothing."""
        roots = [Path(p).expanduser().resolve() for p in paths] if paths else None
        return indexer.prune(self.db.connection(readonly=dry_run), roots, dry_run)

    @staticmethod
    def _resolve(paths) -> list[Path]:
        roots = []
        for r in paths:
            p = Path(r).expanduser().resolve()
            if not p.exists():
                raise PathNotFoundError(str(r))
            roots.append(p)
        return roots
