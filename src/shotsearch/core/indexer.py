"""Indexing: compare the disk with the index (the plan), then apply the plan."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import stat
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shotsearch.core.categories import categories_fingerprint, categories_stale
from shotsearch.core.db import COPY, UPSERT, has_embeddings, ocr_settings_column, set_meta, stored_model
from shotsearch.core.errors import IndexModelChangedError
from shotsearch.core.images import load_image
from shotsearch.core.models import ModelManager, classify
from shotsearch.core.settings import ocr_fingerprint
from shotsearch.core.types import (
    CancelToken,
    HeldBack,
    IndexOptions,
    IndexPlan,
    IndexReport,
    Item,
    ProgressCallback,
    ProgressEvent,
    PrunePlan,
    Stage,
)

SCAN_REPORT_EVERY = 50  # files between progress events while scanning


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_WINDOWS_HIDDEN = 0x2 | 0x4  # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM


def _windows_hidden(path: str) -> bool:
    """Windows: hidden or system, like the $RECYCLE.BIN and System Volume Information on every
    drive, or desktop.ini. Always False elsewhere, where there are no such attributes."""
    if sys.platform != "win32":
        return False
    try:
        return bool(os.lstat(path).st_file_attributes & _WINDOWS_HIDDEN)
    except OSError:
        return False


def hidden(folder: str, name: str) -> bool:
    """A dot-name, or hidden on Windows: not walked, and not counted when telling whether a folder
    is empty."""
    return name.startswith(".") or _windows_hidden(os.path.join(folder, name))


def walk_images(root: Path, exts, excluded: frozenset[str] = frozenset(), skipped: set[str] | None = None):
    """The images in `root`, or `root` if it is an image. `excluded`: folders (as resolved path
    strings) that are not walked; those met on the way are added to `skipped`."""
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        walk = []
        for d in sorted(dirnames):
            if hidden(dirpath, d):
                continue
            if os.path.join(dirpath, d) in excluded:
                if skipped is not None:
                    skipped.add(os.path.join(dirpath, d))
                continue
            walk.append(d)
        dirnames[:] = walk
        for name in sorted(filenames):
            if Path(name).suffix.lower() in exts:
                yield Path(dirpath) / name


def iter_images(roots: list[Path], exts, excluded: frozenset[str] = frozenset(), skipped: set[str] | None = None):
    seen: set[Path] = set()  # roots may overlap or repeat; each file once
    for root in roots:
        for p in walk_images(root, exts, excluded, skipped):
            if p not in seen:
                seen.add(p)
                yield p


def under(path: str, roots: list[Path]) -> bool:
    """`path` is one of `roots` or inside one. A filesystem root ("/", "C:\\") ends in a separator already."""
    for r in roots:
        root = str(r)
        if path == root or path.startswith(root if root.endswith(os.sep) else root + os.sep):
            return True
    return False


def _nearest_existing_dir(path: str) -> str:
    folder = os.path.dirname(path)
    while not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return folder


def _looks_unavailable(folder: str, cache: dict[str, bool]) -> bool:
    """An empty folder (hidden files such as Syncthing's .stfolder or Windows' desktop.ini do not
    count), or one that cannot be read: what an unmounted drive's mount point or a folder still
    waiting for a sync looks like."""
    if folder not in cache:
        try:
            cache[folder] = not any(not hidden(folder, name) for name in os.listdir(folder))
        except OSError:
            cache[folder] = True
    return cache[folder]


def hold_back_unreachable(entries: list) -> tuple[list, list[HeldBack]]:
    """Split entries whose files are gone into those to delete and those to keep because the
    nearest folder above them that still exists looks unavailable. `entries`: (row_id, path, ...)."""
    cache: dict[str, bool] = {}
    gone, held = [], {}
    for entry in entries:
        folder = _nearest_existing_dir(entry[1])
        if _looks_unavailable(folder, cache):
            held.setdefault(folder, []).append(entry)
        else:
            gone.append(entry)
    return gone, [HeldBack(folder, [(e[0], e[1]) for e in rows]) for folder, rows in sorted(held.items())]


def make_plan(con, roots, exts, retry_errors: bool, force: bool = False, *, redo_ocr: bool = False,
              remove_unreachable: bool = False, ocr_params: dict | None = None, exclude: Sequence[Path] = (),
              progress: ProgressCallback | None = None, cancel: CancelToken | None = None) -> IndexPlan:
    """Read-only. Raises OperationCancelled if the token is set while scanning.

    With `redo_ocr`, images whose stored text came from other OCR settings than `ocr_params`
    are planned for analysis again. Entries whose files are gone are planned for deletion,
    except those `hold_back_unreachable` keeps (unless `remove_unreachable`).

    `exclude`: resolved folders that are not walked. A root in one is skipped with a warning, and
    entries under the roots that are in one are planned for removal (`plan.excluded`). The excluded
    folders this run came across, and so skipped, are in `plan.excluded_dirs`.
    """
    exclude = list(exclude)
    plan = IndexPlan(ocr_params=dict(ocr_params or {}))
    skipped: set[str] = set()
    for root in roots:
        outer = [e for e in exclude if under(str(root), [e])]
        if outer:
            plan.warnings.append(f"{root}: skipped, it is in an excluded folder")
            skipped.update(map(str, outer))
        else:
            plan.roots.append(root)
    roots = plan.roots
    current_ocr = ocr_fingerprint(ocr_params)
    rows = {r["path"]: r for r in con.execute(
        f"SELECT id, path, size, mtime, hash, error, {ocr_settings_column(con)} AS ocr_settings FROM files")}
    seen: set[str] = set()
    new: list[Item] = []

    def needs_redo(row) -> bool:
        """The options ask for this entry's analysis to be done again (also once its file has moved)."""
        return force or (retry_errors and bool(row["error"])) or (
            redo_ocr and row["ocr_settings"] is not None and row["ocr_settings"] != current_ocr)

    for n, p in enumerate(iter_images(roots, exts, frozenset(map(str, exclude)), skipped), 1):
        if cancel:
            cancel.raise_if_cancelled()
        key = str(p)
        if not key.isascii():
            try:
                key.encode()
            except UnicodeEncodeError:  # bytes that aren't UTF-8 in the name: SQLite can't store it
                shown = os.fsencode(key).decode(errors="backslashreplace")
                plan.warnings.append(f"{shown}: skipped, the file name is not valid UTF-8")
                continue
        if progress and n % SCAN_REPORT_EVERY == 0:
            progress(ProgressEvent(Stage.SCAN, current=n, path=key))
        try:
            st = p.stat()
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):  # a FIFO waits for a writer, /dev/zero never ends
            plan.warnings.append(f"{key}: skipped, not a regular file")
            continue
        seen.add(key)
        row = rows.get(key)
        redo = bool(row) and needs_redo(row)
        if row and row["size"] == st.st_size and row["mtime"] == st.st_mtime:
            if redo:
                plan.analyse.append(Item(p, row["hash"], st.st_size, st.st_mtime, row["id"]))
            else:
                plan.unchanged += 1
            continue
        try:
            h = sha256_file(p)
        except OSError as e:
            plan.warnings.append(f"{p}: {e}")
            continue
        if row and row["hash"] == h and not redo:
            plan.touched.append((row["id"], st.st_size, st.st_mtime))
        elif row:
            plan.analyse.append(Item(p, h, st.st_size, st.st_mtime, row["id"]))
        else:
            new.append(Item(p, h, st.st_size, st.st_mtime))

    missing, excluded = [], []
    for path, r in rows.items():
        if path not in seen and under(path, roots):
            (excluded if under(path, exclude) else missing).append(r)
    missing_by_hash: dict[str, list] = {}
    for r in missing + excluded:  # a file moved out of an excluded folder keeps its analysis
        missing_by_hash.setdefault(r["hash"], []).append(r)
    missing_ids = {r["id"] for r in missing + excluded}
    # rows that will still exist afterwards and can donate their analysis; not one that is to be
    # analysed again (--redo-ocr): a copy would get the analysis that is being replaced
    donors = {}
    for r in rows.values():
        if r["id"] not in missing_ids and r["hash"] and not r["error"] and not needs_redo(r):
            donors.setdefault(r["hash"], r["id"])

    moved_ids = set()
    # content this run analyses again: its new duplicates copy the new analysis afterwards (copies_after);
    # with force each file is analysed itself
    new_hashes: dict[str, str] = {}
    for it in [] if force else plan.analyse:
        new_hashes.setdefault(it.hash, str(it.path))
    for it in new:
        cands = None if force else missing_by_hash.get(it.hash)  # force: don't reuse stored analysis
        if cands:
            r = cands.pop()
            moved_ids.add(r["id"])
            plan.moved.append((r["id"], r["path"], it))
            if needs_redo(r):  # moved, and analysed again at its new path (--retry-errors, --redo-ocr)
                plan.analyse.append(Item(it.path, it.hash, it.size, it.mtime, r["id"]))
                new_hashes.setdefault(it.hash, str(it.path))
            elif not r["error"]:
                donors.setdefault(it.hash, r["id"])  # later duplicates can copy from it
        elif it.hash in donors and not force:
            plan.copies.append((donors[it.hash], it))
        elif it.hash in new_hashes:
            plan.copies_after.append((new_hashes[it.hash], it))
        else:
            new_hashes[it.hash] = str(it.path)
            plan.analyse.append(it)
    plan.missing = [(r["id"], r["path"]) for r in missing if r["id"] not in moved_ids]
    plan.excluded = [(r["id"], r["path"]) for r in excluded if r["id"] not in moved_ids]
    plan.excluded_dirs = sorted(skipped)
    if not remove_unreachable:  # what is still unaccounted for (not moved) may only be out of reach
        plan.missing, plan.held_back = hold_back_unreachable(plan.missing)
    return plan


def apply_plan(con, plan: IndexPlan, opts: IndexOptions, models: ModelManager, cats: dict[str, str], *,
               progress: ProgressCallback | None = None, cancel: CancelToken | None = None) -> IndexReport:
    """Write the plan to the index. Analysis is committed batch by batch, so a cancelled
    run keeps every batch that was committed before the token was seen."""
    report = IndexReport(plan=plan)
    now = time.time()
    with con:
        for row_id, _old, it in plan.moved:
            con.execute("UPDATE files SET path=?, size=?, mtime=? WHERE id=?",
                        (str(it.path), it.size, it.mtime, row_id))
        for row_id, size, mtime in plan.touched:
            con.execute("UPDATE files SET size=?, mtime=? WHERE id=?", (size, mtime, row_id))
        if not opts.keep_missing:
            con.executemany("DELETE FROM files WHERE id=?", [(i,) for i, _ in plan.missing])
        con.executemany("DELETE FROM files WHERE id=?", [(i,) for i, _ in plan.excluded])
        for src, it in plan.copies:
            con.execute(COPY, (str(it.path), it.size, it.mtime, now, src))

    if not plan.analyse:
        return report
    if cancel and cancel.cancelled:
        report.cancelled = True
        return report

    # OCR is ~95% of the work. Several images at once with few threads each is
    # both faster and much lighter on CPU than one image using every core.
    if progress:
        progress(ProgressEvent(Stage.MODELS, message="loading models"))
    ocr = None if opts.no_ocr else models.ocr(plan.ocr_params or None, threads=2 if opts.jobs > 1 else None)
    ocr_settings = None if opts.no_ocr else ocr_fingerprint(plan.ocr_params)
    emb = models.embedder(plan.model)
    cat_names = list(cats)
    cat_emb = emb.texts(list(cats.values()))
    with _writing_for(con, plan.model):
        set_meta(con, "embed_model", plan.model)
        if not categories_stale(con, cats):  # else leave the old value so the warning stays
            set_meta(con, "categories", categories_fingerprint(cats))

    if progress:  # models are loaded: the first of len(plan.analyse) + 1 ANALYSE events
        progress(ProgressEvent(Stage.ANALYSE, current=0, total=len(plan.analyse)))
    pool = ThreadPoolExecutor(max_workers=opts.jobs)
    try:
        committed = _analyse_batches(con, plan.analyse, opts.batch_size, pool, ocr, ocr_settings, plan.model, emb,
                                     cat_emb, cat_names, report, progress, cancel)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    with con:
        for src_path, it in plan.copies_after:
            if src_path not in committed:
                continue
            src = con.execute("SELECT id FROM files WHERE path=? AND hash=?", (src_path, it.hash)).fetchone()
            if src:
                con.execute(COPY, (str(it.path), it.size, it.mtime, time.time(), src["id"]))
    return report


@contextlib.contextmanager
def _writing_for(con, model: str):
    """A write transaction that holds the lock from its start, entered only while the index still uses
    `model`: a re-embed (maybe in another process) may have switched it since the plan was made, and
    vectors from two models in one index break search. Raises IndexModelChangedError."""
    con.execute("BEGIN IMMEDIATE")
    try:
        stored = stored_model(con)
        if stored and stored != model and has_embeddings(con):
            raise IndexModelChangedError(model, stored)
        yield
        con.commit()
    except BaseException:
        if con.in_transaction:
            con.rollback()
        raise


def load_and_ocr(it: Item, ocr, cancel: CancelToken | None = None, ocr_settings: str | None = None):
    """-> (record for UPSERT, image for the embedder or None on error), or None once cancelled.

    Runs in worker threads.
    """
    if cancel and cancel.cancelled:
        return None
    rec = {"path": str(it.path), "size": it.size, "mtime": it.mtime, "hash": it.hash,
           "width": None, "height": None, "ocr_text": "", "ocr_conf": None, "category": None,
           "category_score": None, "embedding": None, "error": None, "indexed_at": time.time(),
           "ocr_settings": ocr_settings if ocr else None}
    try:
        im = load_image(it.path)
        rec["width"], rec["height"] = im.size
        if ocr:
            rec["ocr_text"], rec["ocr_conf"] = ocr(im)
        im.thumbnail((1024, 1024))  # the embedder resizes to 224/384 anyway
        return rec, im
    except Exception as e:  # noqa: BLE001 - keep going, record the error
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["ocr_settings"] = None
        return rec, None


def embed_each(emb, images) -> list:
    """One vector, or the exception that image caused, per image."""
    try:
        return list(emb.images(images))
    except Exception:  # noqa: BLE001 - retry one at a time to isolate the bad image
        out = []
        for im in images:
            try:
                out.append(emb.images([im])[0])
            except Exception as e:  # noqa: BLE001
                out.append(e)
        return out


def _analyse_batches(con, items, batch_size, pool, ocr, ocr_settings, model, emb, cat_emb, cat_names,
                     report: IndexReport, progress: ProgressCallback | None,
                     cancel: CancelToken | None) -> set[str]:
    import numpy as np
    done = 0
    committed: set[str] = set()
    for batch in chunks(items, batch_size):
        records, images = [], []
        for result in pool.map(functools.partial(load_and_ocr, ocr=ocr, cancel=cancel,
                                                 ocr_settings=ocr_settings), batch):
            if result is None:  # cancelled before this image was started
                continue
            rec, im = result
            records.append(rec)
            if im is not None:
                images.append(im)
            done += 1
            if progress:
                progress(ProgressEvent(Stage.ANALYSE, current=done, total=len(items), path=rec["path"]))
        if cancel and cancel.cancelled:
            report.cancelled = True  # the unfinished batch is dropped; committed ones stay
            return committed

        ok = [r for r in records if r["error"] is None]
        if ok:
            embedded = []
            for r, vec in zip(ok, embed_each(emb, images)):
                if isinstance(vec, Exception):
                    r["error"] = f"embedding failed: {vec}"
                else:
                    embedded.append((r, vec))
            if embedded:
                vecs = np.stack([vec for _, vec in embedded])
                labels = classify(vecs, cat_emb, cat_names, emb.scale)
                for (r, _), vec, (cat, score) in zip(embedded, vecs, labels):
                    r["embedding"] = vec.astype(np.float32).tobytes()
                    r["category"], r["category_score"] = cat, score

        failed = [r for r in records if r["error"]]
        with _writing_for(con, model):
            # Same content as a stored analysis that worked (force, redo_ocr, an unreadable network
            # share): keep that rather than replace it with an empty, failed one.
            kept = {r["path"] for r in failed if con.execute(
                "SELECT 1 FROM files WHERE path=? AND hash=? AND error IS NULL", (r["path"], r["hash"])).fetchone()}
            con.executemany(UPSERT, [r for r in records if r["path"] not in kept])
        committed.update(r["path"] for r in records)
        report.analysed += len(records) - len(kept)
        report.errors += len(failed) - len(kept)
        report.kept += len(kept)
    return committed


def find_missing(con, roots: list[Path] | None) -> list[tuple[int, str]]:
    """Index entries whose file no longer exists (under `roots`, or anywhere)."""
    return [(r["id"], r["path"]) for r in con.execute("SELECT id, path FROM files ORDER BY path")
            if (roots is None or under(r["path"], roots)) and not os.path.exists(r["path"])]


def prune(con, roots: list[Path] | None, dry_run: bool, remove_unreachable: bool = False) -> PrunePlan:
    missing, held_back = find_missing(con, roots), []
    if not remove_unreachable:
        missing, held_back = hold_back_unreachable(missing)
    plan = PrunePlan(missing=missing, dry_run=dry_run, held_back=held_back)
    if not dry_run and plan.missing:
        with con:
            con.executemany("DELETE FROM files WHERE id=?", [(i,) for i, _ in plan.missing])
    return plan
