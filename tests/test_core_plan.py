"""Planning and the database layer: what an index run would do, with no models involved."""
import os
import sys
import threading
import time

import pytest

from shotsearch.core import IMAGE_EXTS, CancelToken, OperationCancelled, ProgressEvent, Stage, indexer
from shotsearch.core import db as coredb
from shotsearch.core.config import BUSY_TIMEOUT_MS

EXTS = IMAGE_EXTS


@pytest.fixture
def con(tmp_path):
    con = coredb.connect(tmp_path / "index.db")
    yield con
    con.close()


def write(path, content: bytes = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def add_row(con, path, *, ocr_text="", category="screenshot", error=None, ocr_settings="{}"):
    """Insert an index row matching the file on disk, as a finished index run would."""
    st = path.stat()
    with con:
        con.execute(coredb.UPSERT, {
            "path": str(path), "size": st.st_size, "mtime": st.st_mtime, "hash": indexer.sha256_file(path),
            "width": 1, "height": 1, "ocr_text": ocr_text, "ocr_conf": None, "category": category,
            "category_score": 0.9, "embedding": None, "error": error, "indexed_at": time.time(),
            "ocr_settings": None if error else ocr_settings})


def plan_for(con, *roots, **kw):
    return indexer.make_plan(con, list(roots), EXTS, kw.pop("retry_errors", False), **kw)


# --------------------------------------------------------------------------- #
# paths and connections
# --------------------------------------------------------------------------- #

def test_readonly_connect_with_uri_characters_in_path(tmp_path):
    # Windows forbids "?" in a file name; there it is percent-encoded, which must stay as it is too
    db = tmp_path / ("a#b?c%20d" if sys.platform != "win32" else "a#b%3Fc%20d") / "index.db"
    coredb.connect(db).close()
    con = coredb.connect(db, readonly=True)
    assert con.execute("SELECT count(*) FROM files").fetchone()[0] == 0
    con.close()
    assert not (tmp_path / "a").exists()  # the '#' used to truncate the path and create this


def test_every_connection_has_busy_timeout_and_wal(tmp_path):
    database = coredb.Database(tmp_path / "index.db")
    placeholder = database.reader()  # no file yet: an in-memory stand-in
    assert placeholder.execute("PRAGMA busy_timeout").fetchone()[0] == BUSY_TIMEOUT_MS
    writer = database.writer()
    reader = database.reader()
    assert reader is not placeholder  # switched to the real file once it existed
    for c in (writer, reader):
        assert c.execute("PRAGMA busy_timeout").fetchone()[0] == BUSY_TIMEOUT_MS
    assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    database.close_all()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows files have no POSIX modes")
def test_a_new_index_is_readable_by_its_owner_only_and_an_old_one_keeps_its_mode(tmp_path):
    """It holds the text of every screenshot: chats, codes, passwords. With the usual umask it was
    readable by every account on the machine. SQLite gives the -wal and -shm files the same mode."""
    old_umask = os.umask(0o022)
    try:
        con = coredb.connect(tmp_path / "new.db")
        con.execute("INSERT INTO meta VALUES('k', 'v')")
        con.commit()
        modes = {p.name: p.stat().st_mode & 0o777 for p in tmp_path.iterdir()}
        con.close()
        assert modes == {"new.db": 0o600, "new.db-wal": 0o600, "new.db-shm": 0o600}

        old = tmp_path / "old.db"
        coredb.connect(old).close()
        old.chmod(0o640)
        coredb.connect(old).close()
        assert old.stat().st_mode & 0o777 == 0o640
    finally:
        os.umask(old_umask)


def test_reader_of_missing_index_is_empty_and_creates_nothing(tmp_path):
    database = coredb.Database(tmp_path / "nowhere" / "index.db")
    assert database.reader().execute("SELECT count(*) FROM files").fetchone()[0] == 0
    assert not (tmp_path / "nowhere").exists()
    database.close_all()


def test_a_reader_keeps_reading_an_empty_index_until_the_new_file_has_its_tables(tmp_path):
    """SQLite creates the file when the first writer connects, before the schema is in it. A search
    then (the first index run started meanwhile) failed with "no such table: files"."""
    path = tmp_path / "index.db"
    database = coredb.Database(path)
    placeholder = database.reader()  # no file yet
    path.touch()  # created, no tables yet
    assert database.reader() is placeholder
    assert database.reader().execute("SELECT count(*) FROM files").fetchone()[0] == 0
    other_thread = []
    t = threading.Thread(target=lambda: other_thread.append(
        database.reader().execute("SELECT count(*) FROM files").fetchone()[0]))  # its first reader()
    t.start()
    t.join()
    assert other_thread == [0]

    database.writer()
    reader = database.reader()
    assert reader is not placeholder  # the index is there now
    assert reader.execute("PRAGMA database_list").fetchone()[2] == str(path)
    database.close_all()


def test_a_new_index_gets_its_tables_all_at_once(tmp_path, monkeypatch):
    """One transaction: a reader never sees `files` without `files_fts` (text search would fail)."""
    path = tmp_path / "index.db"
    monkeypatch.setattr(coredb, "SCHEMA", coredb.SCHEMA + "CREATE TABLE broken(;")
    with pytest.raises(coredb.sqlite3.OperationalError):
        coredb.connect(path)
    con = coredb.sqlite3.connect(path)
    assert con.execute("SELECT name FROM sqlite_master").fetchall() == []
    con.close()


def test_reader_cannot_write(tmp_path):
    database = coredb.Database(tmp_path / "index.db")
    database.writer()
    with pytest.raises(coredb.sqlite3.OperationalError):
        database.reader().execute("INSERT INTO meta VALUES ('k', 'v')")
    database.close_all()


def test_one_connection_per_thread(tmp_path):
    database = coredb.Database(tmp_path / "index.db")
    main_writer, main_reader = database.writer(), database.reader()
    assert database.reader() is main_reader and database.writer() is main_writer
    assert main_reader is not main_writer
    seen = {}

    def work():
        seen["reader"], seen["again"] = database.reader(), database.reader()
        database.close()  # a thread can close its own connections

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert seen["reader"] is seen["again"]
    assert seen["reader"] is not main_reader
    assert database.reader() is main_reader  # the other thread's close() left ours alone
    database.close_all()


def test_reads_work_while_another_thread_holds_a_write_transaction(tmp_path, con):
    add_row(con, write(tmp_path / "a.png"), ocr_text="hello")
    database = coredb.Database(tmp_path / "index.db")
    con.execute("BEGIN IMMEDIATE")
    con.execute("UPDATE files SET ocr_text = 'changed'")
    seen = []
    t = threading.Thread(target=lambda: seen.append(
        database.reader().execute("SELECT ocr_text FROM files").fetchone()[0]))
    t.start()
    t.join(timeout=3)
    con.execute("ROLLBACK")
    assert seen == ["hello"]  # did not block, and saw the last committed state
    database.close_all()


def test_a_writer_waiting_to_migrate_does_not_hold_up_another_threads_reads(tmp_path, con, monkeypatch):
    """The first read-write open of an old index migrates it, which waits up to the busy timeout for
    another process's write. Readers (the UI thread's stats and searches) must not wait with it."""
    add_row(con, write(tmp_path / "a.png"), ocr_text="hello")
    with con:
        con.execute("DELETE FROM meta WHERE key = 'generation'")  # as an index from before the migration
    database = coredb.Database(tmp_path / "index.db")
    connecting = threading.Event()
    real_connect = coredb.connect

    def connect(path, readonly=False):
        if not readonly:
            connecting.set()
        return real_connect(path, readonly)
    monkeypatch.setattr(coredb, "connect", connect)

    con.execute("BEGIN IMMEDIATE")  # another process is writing
    release = threading.Timer(3, con.rollback)
    release.start()
    writer = threading.Thread(target=database.writer)
    writer.start()
    try:
        assert connecting.wait(2)
        time.sleep(0.2)  # well inside the migration's wait for the write lock
        start = time.monotonic()
        assert database.reader().execute("SELECT ocr_text FROM files").fetchone()[0] == "hello"
        assert time.monotonic() - start < 1
    finally:
        release.join()
        writer.join()
        database.close_all()


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #

def test_iter_images_yields_each_file_once_for_overlapping_roots(tmp_path):
    a = write(tmp_path / "a.png")
    b = write(tmp_path / "sub" / "b.png")
    write(tmp_path / "notes.txt")
    write(tmp_path / ".hidden" / "c.png")
    found = list(indexer.iter_images([tmp_path, tmp_path / "sub", tmp_path, b], EXTS))
    assert found == [a, b]


def test_windows_hidden_and_system_folders_are_not_walked(tmp_path, monkeypatch):
    """Every Windows drive has a $RECYCLE.BIN (hidden and system): indexing D:\\ must not index the
    pictures deleted from it. Linux has no such attributes, so the check is faked here."""
    a = write(tmp_path / "a.png")
    write(tmp_path / "$RECYCLE.BIN" / "S-1-5-21" / "$RXYZ.png")
    monkeypatch.setattr(indexer, "_windows_hidden", lambda path: os.path.basename(path) == "$RECYCLE.BIN",
                        raising=False)
    assert list(indexer.iter_images([tmp_path], EXTS)) == [a]


def test_a_folder_left_with_only_windows_hidden_files_looks_unavailable(tmp_path, monkeypatch):
    """An unplugged drive's folder, or one Windows' sync has not filled yet, can still hold its
    desktop.ini (hidden and system): that must not count as content, as .stfolder does not."""
    folder = write(tmp_path / "usb" / "desktop.ini").parent
    monkeypatch.setattr(indexer, "_windows_hidden", lambda path: os.path.basename(path) == "desktop.ini",
                        raising=False)
    gone, held = indexer.hold_back_unreachable([(1, str(folder / "pics" / "x.png"))])
    assert gone == [] and [h.folder for h in held] == [str(folder)]


@pytest.mark.skipif(os.name != "nt", reason="drive letters are a Windows thing")
def test_entries_on_a_drive_letter_that_is_gone_are_held_back():
    letter = next(f"{c}:\\" for c in "ZYXWVUTSRQPONM" if not os.path.exists(f"{c}:\\"))
    gone, held = indexer.hold_back_unreachable([(1, f"{letter}pics\\x.png")])
    assert gone == [] and [h.folder for h in held] == [letter]


def test_plan_overlapping_roots_does_not_duplicate(con, tmp_path):
    write(tmp_path / "a.png", b"a")
    write(tmp_path / "sub" / "b.png", b"b")
    plan = plan_for(con, tmp_path, tmp_path / "sub")
    assert len(plan.analyse) == 2
    assert not plan.copies and not plan.copies_after


def test_plan_new_and_duplicate_content(con, tmp_path):
    write(tmp_path / "a.png", b"same")
    write(tmp_path / "b.png", b"same")
    write(tmp_path / "c.png", b"other")
    plan = plan_for(con, tmp_path)
    assert [it.path.name for it in plan.analyse] == ["a.png", "c.png"]
    assert [(src, it.path.name) for src, it in plan.copies_after] == [(str(tmp_path / "a.png"), "b.png")]
    assert plan.duplicates == 1 and plan.has_changes


def test_plan_unchanged_touched_changed(con, tmp_path):
    same, touched, changed = (write(tmp_path / n, n.encode()) for n in ("same.png", "touched.png", "changed.png"))
    for p in (same, touched, changed):
        add_row(con, p)
    os.utime(touched, (1, 1))
    changed.write_bytes(b"new content")
    plan = plan_for(con, tmp_path)
    assert plan.unchanged == 1
    assert len(plan.touched) == 1
    assert [it.path for it in plan.analyse] == [changed]


def test_plan_moved_copied_missing(con, tmp_path):
    old, kept, gone = (write(tmp_path / n, n.encode()) for n in ("old.png", "kept.png", "gone.png"))
    for p in (old, kept, gone):
        add_row(con, p)
    old.rename(tmp_path / "renamed.png")
    write(tmp_path / "kept-copy.png", b"kept.png")
    gone.unlink()
    plan = plan_for(con, tmp_path)
    assert [(o, it.path.name) for _, o, it in plan.moved] == [(str(old), "renamed.png")]
    assert [it.path.name for _, it in plan.copies] == ["kept-copy.png"]
    assert [p for _, p in plan.missing] == [str(gone)]
    assert not plan.analyse


def test_plan_missing_only_under_given_roots(con, tmp_path):
    a = write(tmp_path / "one" / "a.png", b"a")
    b = write(tmp_path / "two" / "b.png", b"b")
    add_row(con, a)
    add_row(con, b)
    a.unlink()
    b.unlink()
    # both folders are now empty, which looks like an unmounted drive: say they are really gone
    assert [p for _, p in plan_for(con, tmp_path / "one", remove_unreachable=True).missing] == [str(a)]


def test_plan_retry_errors_and_force(con, tmp_path):
    ok, bad = write(tmp_path / "ok.png", b"ok"), write(tmp_path / "bad.png", b"bad")
    add_row(con, ok)
    add_row(con, bad, error="boom")
    assert plan_for(con, tmp_path).unchanged == 2
    assert not plan_for(con, tmp_path).has_changes
    assert [it.path for it in plan_for(con, tmp_path, retry_errors=True).analyse] == [bad]
    forced = plan_for(con, tmp_path, force=True)
    assert sorted(it.path for it in forced.analyse) == [bad, ok]
    assert all(it.row_id is not None for it in forced.analyse)


def test_plan_force_does_not_reuse_stored_analysis(con, tmp_path):
    add_row(con, write(tmp_path / "a.png", b"same"))
    write(tmp_path / "b.png", b"same")
    forced = plan_for(con, tmp_path, force=True)
    assert len(forced.analyse) == 2 and not forced.copies


def test_plan_reports_scan_progress_and_can_be_cancelled(con, tmp_path):
    for i in range(indexer.SCAN_REPORT_EVERY * 2):
        write(tmp_path / f"{i:03}.png", str(i).encode())
    events: list[ProgressEvent] = []
    plan_for(con, tmp_path, progress=events.append)
    assert [e.current for e in events] == [indexer.SCAN_REPORT_EVERY, indexer.SCAN_REPORT_EVERY * 2]
    assert all(e.stage is Stage.SCAN for e in events)

    token = CancelToken()
    token.cancel()
    with pytest.raises(OperationCancelled):
        plan_for(con, tmp_path, cancel=token)


# --------------------------------------------------------------------------- #
# excluded folders
# --------------------------------------------------------------------------- #

def test_excluded_folders_are_not_walked_but_siblings_named_alike_are(con, tmp_path):
    keep = write(tmp_path / "a.png", b"a")
    write(tmp_path / "raw" / "b.png", b"b")
    write(tmp_path / "raw" / "deeper" / "c.png", b"c")
    sibling = write(tmp_path / "raw2" / "d.png", b"d")  # "raw" is a prefix of its name, not its folder
    plan = plan_for(con, tmp_path, exclude=[tmp_path / "raw"])
    assert [it.path for it in plan.analyse] == [keep, sibling]
    assert not plan.excluded and not plan.warnings
    assert plan.excluded_dirs == [str(tmp_path / "raw")]
    assert plan_for(con, tmp_path, exclude=[tmp_path / "raw", tmp_path / "nowhere"]).excluded_dirs == [
        str(tmp_path / "raw")]  # only the ones the walk came across


def test_indexed_entries_in_a_newly_excluded_folder_are_planned_as_excluded_not_missing(con, tmp_path):
    add_row(con, write(tmp_path / "a.png", b"a"))
    raw = write(tmp_path / "raw" / "b.png", b"b")
    add_row(con, raw)
    plan = plan_for(con, tmp_path, exclude=[tmp_path / "raw"])
    assert [p for _, p in plan.excluded] == [str(raw)]
    assert not plan.missing and not plan.held_back and plan.unchanged == 1 and plan.has_changes


def test_a_file_moved_out_of_an_excluded_folder_keeps_its_analysis(con, tmp_path):
    raw = write(tmp_path / "raw" / "b.png", b"b")
    add_row(con, raw)
    raw.rename(tmp_path / "b.png")
    write(tmp_path / "raw" / "other.png", b"other")  # the folder still has something in it
    plan = plan_for(con, tmp_path, exclude=[tmp_path / "raw"])
    assert [(old, it.path.name) for _, old, it in plan.moved] == [(str(raw), "b.png")]
    assert not plan.excluded and not plan.analyse


def test_a_root_inside_an_excluded_folder_is_skipped_with_a_warning(con, tmp_path):
    write(tmp_path / "raw" / "sub" / "b.png", b"b")
    plan = plan_for(con, tmp_path / "raw" / "sub", exclude=[tmp_path / "raw"])
    assert plan.roots == [] and not plan.analyse
    assert plan.warnings == [f"{tmp_path / 'raw' / 'sub'}: skipped, it is in an excluded folder"]
    assert plan.excluded_dirs == [str(tmp_path / "raw")]


def test_excluded_entries_outside_the_roots_are_left_alone(con, tmp_path):
    other = write(tmp_path / "two" / "raw" / "b.png", b"b")
    add_row(con, other)
    write(tmp_path / "one" / "a.png", b"a")
    plan = plan_for(con, tmp_path / "one", exclude=[tmp_path / "two" / "raw"])
    assert not plan.excluded and not plan.missing
