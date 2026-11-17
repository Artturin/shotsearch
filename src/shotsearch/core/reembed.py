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
from shotsearch.core.models import ModelManager, classify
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


def reembed(con, models: ModelManager, cats: dict[str, str], target: str, *, dry_run: bool = False,
            batch_size: int = 16, jobs: int = 1, progress: ProgressCallback | None = None,
            cancel: CancelToken | None = None) -> ReembedReport:
    import numpy as np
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

    if todo:
        if progress:
            progress(ProgressEvent(Stage.MODELS, message="loading models"))
        emb = models.embedder(target)
        cat_names = list(cats)
        cat_emb = emb.texts(list(cats.values()))
        if progress:
            progress(ProgressEvent(Stage.REEMBED, current=0, total=len(todo)))
        pool = ThreadPoolExecutor(max_workers=jobs)
        try:
            done = 0
            for batch in chunks(todo, batch_size):
                rows, images = [], []
                for result in pool.map(lambda item: _load(item, cancel), batch):
                    if result is None:
                        continue
                    h, path, im, error = result
                    rows.append({"hash": h, "model": target, "embedding": None, "category": None,
                                 "category_score": None, "error": error})
                    if im is not None:
                        images.append(im)
                    done += 1
                    if progress:
                        progress(ProgressEvent(Stage.REEMBED, current=done, total=len(todo), path=path))
                if cancel and cancel.cancelled:
                    report.cancelled = True  # the unfinished batch is dropped; staged ones stay
                    return report
                ok = [r for r in rows if r["error"] is None]
                embedded = []
                for r, vec in zip(ok, embed_each(emb, images)):
                    if isinstance(vec, Exception):
                        r["error"] = f"embedding failed: {vec}"
                    else:
                        embedded.append((r, vec))
                if embedded:
                    vecs = np.stack([vec for _, vec in embedded])
                    for (r, _), vec, (cat, score) in zip(embedded, vecs, classify(vecs, cat_emb, cat_names, emb.scale)):
                        r["embedding"] = vec.astype(np.float32).tobytes()
                        r["category"], r["category_score"] = cat, score
                with con:
                    con.executemany("INSERT OR REPLACE INTO reembed VALUES "
                                    "(:hash, :model, :embedding, :category, :category_score, :error)", rows)
                report.embedded += len(rows)
                report.errors += sum(1 for r in rows if r["error"])
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    if cancel and cancel.cancelled:
        report.cancelled = True
        return report

    # Every image has its new embedding (or is known not to get one): switch over at once.
    with con:
        con.execute("UPDATE files SET embedding = (SELECT r.embedding FROM reembed r WHERE r.hash = files.hash)")
        con.execute("UPDATE files SET (category, category_score) = (SELECT r.category, r.category_score "
                    "FROM reembed r WHERE r.hash = files.hash) "
                    "WHERE hash IN (SELECT hash FROM reembed WHERE embedding IS NOT NULL)")
        set_meta(con, "embed_model", target)
        set_meta(con, "categories", categories_fingerprint(cats))
        con.execute("DELETE FROM reembed")
    report.applied = True
    return report
