"""Switching an index to another embedding model, keeping everything else (above all the OCR text).

New embeddings are collected in the `reembed` staging table, one row per distinct
file content, committed batch by batch. Search keeps using the old embeddings
until every image is done; then one transaction swaps them in. A cancelled run
therefore never leaves embeddings of two models mixed, and the next run resumes.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shotsearch.core.categories import categories_fingerprint
from shotsearch.core.db import has_embeddings, has_table, set_meta, stored_model
from shotsearch.core.images import load_image
from shotsearch.core.indexer import chunks, embed_each
from shotsearch.core.models import EmbedderLike, ModelManager, classify
from shotsearch.core.types import CancelToken, ProgressCallback, ProgressEvent, ReembedReport, Stage


def _todo(con, target: str) -> tuple[list[tuple[str, str]], list[str], int]:
    """-> ([(hash, a path that exists)], [paths whose content is nowhere on disk], already staged)."""
    staged = set()
    if has_table(con, "reembed"):  # absent in an index older than this feature, opened read-only
        staged = {r[0] for r in con.execute("SELECT hash FROM reembed WHERE model=?", (target,))}
    by_hash: dict[str, list[str]] = {}
    for r in con.execute("SELECT hash, path FROM files WHERE hash IS NOT NULL AND error IS NULL ORDER BY path"):
        by_hash.setdefault(r["hash"], []).append(r["path"])
    todo, missing = [], []
    for h, paths in by_hash.items():
        if h in staged:
            continue
        path = next((p for p in paths if os.path.exists(p)), None)
        if path:
            todo.append((h, path))
        else:
            missing += paths
    return todo, missing, len(staged & by_hash.keys())


def _load(item: tuple[str, str], cancel: CancelToken | None):
    """-> (hash, path, image or None, error or None), or None once cancelled. Runs in worker threads."""
    if cancel and cancel.cancelled:
        return None
    h, path = item
    try:
        im = load_image(Path(path))
        im.thumbnail((1024, 1024))  # the embedder resizes to 224/384 anyway
        return h, path, im, None
    except Exception as e:  # noqa: BLE001 - keep going, record the error
        return h, path, None, f"{type(e).__name__}: {e}"


def missing_error(target: str) -> str:
    """The error recorded for an image whose file was not found when the index switched to `target`."""
    return f"not found when the index switched to {target}, so it has no embedding"


CATCH_UP_ROUNDS = 3  # times images that arrived during a run are embedded before giving up for now


class _Stager:
    """Embeds images with the target model into the staging table, batch by batch."""

    def __init__(self, con, models: ModelManager, cats: dict[str, str], target: str, report: ReembedReport,
                 batch_size: int, jobs: int, progress: ProgressCallback | None, cancel: CancelToken | None):
        self.con, self.models, self.cats, self.target, self.report = con, models, cats, target, report
        self.batch_size, self.jobs, self.progress, self.cancel = batch_size, jobs, progress, cancel
        self.emb = self.cat_emb = None
        self.done = self.total = 0

    def _load(self) -> EmbedderLike:
        if self.emb is None:
            if self.progress:
                self.progress(ProgressEvent(Stage.MODELS, message="loading models"))
            self.emb = self.models.embedder(self.target)
            self.cat_emb = self.emb.texts(list(self.cats.values()))
        return self.emb

    def stage(self, todo: list[tuple[str, str]]) -> bool:
        """Embed and stage `todo`; False if cancelled (the unfinished batch is dropped, staged ones stay)."""
        import numpy as np
        emb = self._load()
        self.total += len(todo)
        if self.progress:
            self.progress(ProgressEvent(Stage.REEMBED, current=self.done, total=self.total))
        cat_names = list(self.cats)
        pool = ThreadPoolExecutor(max_workers=self.jobs)
        try:
            for batch in chunks(todo, self.batch_size):
                rows, images = [], []
                for result in pool.map(lambda item: _load(item, self.cancel), batch):
                    if result is None:
                        continue
                    h, path, im, error = result
                    rows.append({"hash": h, "model": self.target, "embedding": None, "category": None,
                                 "category_score": None, "error": error})
                    if im is not None:
                        images.append(im)
                    self.done += 1
                    if self.progress:
                        self.progress(ProgressEvent(Stage.REEMBED, current=self.done, total=self.total, path=path))
                if self.cancel and self.cancel.cancelled:
                    return False
                ok = [r for r in rows if r["error"] is None]
                embedded = []
                for r, vec in zip(ok, embed_each(emb, images)):
                    if isinstance(vec, Exception):
                        r["error"] = f"embedding failed: {vec}"
                    else:
                        embedded.append((r, vec))
                if embedded:
                    vecs = np.stack([vec for _, vec in embedded])
                    labels = classify(vecs, self.cat_emb, cat_names, emb.scale)
                    for (r, _), vec, (cat, score) in zip(embedded, vecs, labels):
                        r["embedding"] = vec.astype(np.float32).tobytes()
                        r["category"], r["category_score"] = cat, score
                with self.con:
                    self.con.executemany("INSERT OR REPLACE INTO reembed VALUES "
                                         "(:hash, :model, :embedding, :category, :category_score, :error)", rows)
                self.report.embedded += len(rows)
                self.report.errors += sum(1 for r in rows if r["error"])
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return True


def reembed(con, models: ModelManager, cats: dict[str, str], target: str, *, dry_run: bool = False,
            batch_size: int = 16, jobs: int = 1, progress: ProgressCallback | None = None,
            cancel: CancelToken | None = None) -> ReembedReport:
    current = stored_model(con) if has_embeddings(con) else None
    report = ReembedReport(model_from=current, model_to=target, dry_run=dry_run)
    if not report.needed:
        if not dry_run:  # an interrupted switch that is no longer wanted
            with con:
                con.execute("DELETE FROM reembed")
        return report
    if not dry_run:
        with con:
            con.execute("DELETE FROM reembed WHERE model != ?", (target,))
    todo, report.missing, report.staged = _todo(con, target)
    report.to_embed = len(todo)
    if dry_run:
        return report

    if cancel and cancel.cancelled:  # before loading a model, which can take minutes
        report.cancelled = True
        return report
    stager = _Stager(con, models, cats, target, report, batch_size, jobs, progress, cancel)
    if todo and not stager.stage(todo):
        report.cancelled = True
        return report

    # Switch over only when every image has its new embedding: images indexed meanwhile (another
    # process, or another writer in this one) are embedded too, checked again under the write lock.
    for _ in range(CATCH_UP_ROUNDS + 1):
        if cancel and cancel.cancelled:
            report.cancelled = True
            return report
        con.execute("BEGIN IMMEDIATE")  # no other writer from here to the commit
        try:
            late, missing, _ = _todo(con, target)
            if not late:
                con.execute("UPDATE files SET embedding = "
                            "(SELECT r.embedding FROM reembed r WHERE r.hash = files.hash)")
                con.execute("UPDATE files SET (category, category_score) = (SELECT r.category, r.category_score "
                            "FROM reembed r WHERE r.hash = files.hash) "
                            "WHERE hash IN (SELECT hash FROM reembed WHERE embedding IS NOT NULL)")
                # Recorded as failed, or the image silently drops out of description search: an
                # unchanged file is not analysed again, and --retry-errors looks for the error.
                con.execute("UPDATE files SET error = (SELECT r.error FROM reembed r WHERE r.hash = files.hash) "
                            "WHERE error IS NULL AND hash IN (SELECT hash FROM reembed WHERE error IS NOT NULL)")
                # The same for an image whose file was not found: it may only be out of reach (a drive
                # that is not mounted), and `index` keeps it then. Once it is back, --retry-errors embeds it.
                con.execute("UPDATE files SET error = ? WHERE error IS NULL AND hash IS NOT NULL "
                            "AND hash NOT IN (SELECT hash FROM reembed)", (missing_error(target),))
                set_meta(con, "embed_model", target)
                set_meta(con, "categories", categories_fingerprint(cats))
                con.execute("DELETE FROM reembed")
                con.commit()
                report.missing = missing
                report.applied = True
                return report
            con.rollback()  # embed them without holding the lock, then check again
        except BaseException:
            if con.in_transaction:
                con.rollback()
            raise
        report.caught_up += len(late)
        if not stager.stage(late):
            report.cancelled = True
            return report
    report.unsettled = True  # still changing: everything staged is kept, the next run finishes
    return report
