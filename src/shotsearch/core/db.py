"""SQLite storage: schema, and one connection per thread.

Connections are never shared between threads. Each thread gets its own
read-only connection for searches and lookups, and, if it writes, its own
read-write one. WAL mode lets readers carry on while one thread indexes.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path

from shotsearch.core.config import BUSY_TIMEOUT_MS
from shotsearch.core.errors import SQLiteTooOldError

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files(
    id             INTEGER PRIMARY KEY,
    path           TEXT NOT NULL UNIQUE,
    size           INTEGER,
    mtime          REAL,
    hash           TEXT,
    width          INTEGER,
    height         INTEGER,
    ocr_text       TEXT NOT NULL DEFAULT '',
    ocr_conf       REAL,
    description    TEXT NOT NULL DEFAULT '',
    category       TEXT,
    category_score REAL,
    embedding      BLOB,
    error          TEXT,
    indexed_at     REAL,
    ocr_settings   TEXT  -- settings.ocr_fingerprint() of the OCR run behind ocr_text; NULL: no OCR was run
);
-- Embeddings from a model the index is being switched to. They wait here, one row per distinct
-- file content, until every image is done; then they replace files.embedding in one transaction.
CREATE TABLE IF NOT EXISTS reembed(
    hash           TEXT PRIMARY KEY,
    model          TEXT NOT NULL,
    embedding      BLOB,
    category       TEXT,
    category_score REAL,
    error          TEXT
);
CREATE INDEX IF NOT EXISTS files_hash ON files(hash);
CREATE INDEX IF NOT EXISTS files_category ON files(category);
CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    ocr_text, description, content='files', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO files_fts(rowid, ocr_text, description)
    VALUES (new.id, new.ocr_text, new.description);
END;
CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, ocr_text, description)
    VALUES ('delete', old.id, old.ocr_text, old.description);
END;
CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE OF ocr_text, description ON files BEGIN
    INSERT INTO files_fts(files_fts, rowid, ocr_text, description)
    VALUES ('delete', old.id, old.ocr_text, old.description);
    INSERT INTO files_fts(rowid, ocr_text, description)
    VALUES (new.id, new.ocr_text, new.description);
END;
-- meta.generation counts the changes that matter to description search (which rows there are, their
-- embeddings and categories), made by any process, so a search can keep the embeddings it read until
-- it changes (search.VectorCache). The row itself is added by _migrate; without it nothing is counted.
CREATE TRIGGER IF NOT EXISTS files_generation_ai AFTER INSERT ON files BEGIN
    UPDATE meta SET value = value + 1 WHERE key = 'generation';
END;
CREATE TRIGGER IF NOT EXISTS files_generation_ad AFTER DELETE ON files BEGIN
    UPDATE meta SET value = value + 1 WHERE key = 'generation';
END;
CREATE TRIGGER IF NOT EXISTS files_generation_au AFTER UPDATE OF embedding, category ON files
WHEN old.embedding IS NOT new.embedding OR old.category IS NOT new.category BEGIN
    UPDATE meta SET value = value + 1 WHERE key = 'generation';
END;
"""

UPSERT = """
INSERT INTO files(path, size, mtime, hash, width, height, ocr_text, ocr_conf, description,
                  category, category_score, embedding, error, indexed_at, ocr_settings)
VALUES(:path, :size, :mtime, :hash, :width, :height, :ocr_text, :ocr_conf, '',
       :category, :category_score, :embedding, :error, :indexed_at, :ocr_settings)
ON CONFLICT(path) DO UPDATE SET
    size=excluded.size, mtime=excluded.mtime, hash=excluded.hash, width=excluded.width,
    height=excluded.height, ocr_text=excluded.ocr_text, ocr_conf=excluded.ocr_conf,
    description='', category=excluded.category, category_score=excluded.category_score,
    embedding=excluded.embedding, error=excluded.error, indexed_at=excluded.indexed_at,
    ocr_settings=excluded.ocr_settings
"""

COPY = """
INSERT INTO files(path, size, mtime, hash, width, height, ocr_text, ocr_conf, description,
                  category, category_score, embedding, error, indexed_at, ocr_settings)
SELECT ?, ?, ?, hash, width, height, ocr_text, ocr_conf, description,
       category, category_score, embedding, error, ?, ocr_settings
FROM files WHERE id=?
"""

# What a row's ocr_settings is taken to be in an index from before the column existed:
# RapidOCR as shipped ("{}") for every image that was analysed. The migration writes the same.
LEGACY_OCR_SETTINGS = "CASE WHEN error IS NULL THEN '{}' END"


_SCHEMA_OBJECTS = frozenset({
    "meta", "files", "reembed", "files_fts",
    "files_hash", "files_category",
    "files_ai", "files_ad", "files_au",
    "files_generation_ai", "files_generation_ad", "files_generation_au",
})


def _schema_complete(con: sqlite3.Connection) -> bool:
    return _SCHEMA_OBJECTS <= {row[0] for row in con.execute("SELECT name FROM sqlite_master")}


def _enable_wal(con: sqlite3.Connection):
    """Switch to WAL mode, retrying on the lock-upgrade SQLITE_BUSY race when two connections
    initialise a brand-new database at the same time (SQLite skips busy_timeout on upgrades)."""
    if con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
        return
    deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            con.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def connect(db_path: Path, readonly: bool = False) -> sqlite3.Connection:
    """Open one configured connection. `Database` hands these out per thread; tests use it directly."""
    if sqlite3.sqlite_version_info < (3, 34, 0):
        raise SQLiteTooOldError(sqlite3.sqlite_version)
    # check_same_thread=False only so Database.close_all() can close a connection from the
    # thread that shuts the application down; a connection is still used by one thread only.
    if readonly:
        con = None
        if db_path.exists():
            # as_uri() percent-encodes '#', '?' and '%', which would otherwise cut the path short
            con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
            con.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            if not has_table(con, "files"):  # just created by a writer, which is adding the tables
                con.close()
                con = None
        if con is None:
            con = sqlite3.connect(":memory:", check_same_thread=False)  # behave like an empty index
            con.executescript(SCHEMA)
            con.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _create_private(db_path)
        con = sqlite3.connect(db_path, check_same_thread=False)
        try:
            con.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            _enable_wal(con)
            # One IMMEDIATE transaction, so concurrent first opens wait on busy_timeout instead
            # of hitting a deferred-transaction upgrade race, and a reader sees all of a new
            # index's tables or none. When every object already exists nothing is written, so
            # opening an up-to-date index never waits on another process's write.
            if not _schema_complete(con):
                con.executescript(f"BEGIN IMMEDIATE; {SCHEMA} COMMIT;")
            _migrate(con)
        except BaseException:
            con.close()  # rolls back what the script had done
            raise
    con.row_factory = sqlite3.Row
    return con


def _create_private(db_path: Path):
    """Create a missing index file readable by its owner only: it holds the text of every screenshot
    (chats, codes, passwords). SQLite gives the -wal and -shm files the same mode. An existing file
    keeps its own. SQLite takes an empty file for an empty database."""
    try:
        os.close(os.open(db_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        pass


def is_placeholder(con) -> bool:
    """Whether `con` is the in-memory empty index `connect` hands out for a missing file."""
    return con.execute("PRAGMA database_list").fetchone()[2] == ""


def has_column(con, table: str, column: str) -> bool:
    return any(row[1] == column for row in con.execute(f"PRAGMA table_info({table})"))


def has_table(con, table: str) -> bool:
    return bool(con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def ocr_settings_column(con) -> str:
    """SQL for a row's ocr_settings; works on an index that has not been migrated yet (read-only use)."""
    return "ocr_settings" if has_column(con, "files", "ocr_settings") else LEGACY_OCR_SETTINGS


def _migrate(con):
    """Bring an index made by an older version up to the current schema. Read-write connections only."""
    if has_column(con, "files", "ocr_settings") and get_meta(con, "generation") is not None:
        return
    try:
        con.execute("BEGIN IMMEDIATE")
        if not has_column(con, "files", "ocr_settings"):  # another process may have just done it
            con.execute("ALTER TABLE files ADD COLUMN ocr_settings TEXT")
            con.execute(f"UPDATE files SET ocr_settings = {LEGACY_OCR_SETTINGS}")
        # counted by the files_generation_* triggers from here on (they exist: SCHEMA ran first)
        con.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('generation', '0')")
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


class Database:
    """Per-thread connections to one index file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        # (thread id, "ro" | "rw") -> connection. Keyed by the OS-level thread id rather than
        # threading.local, whose contents do not survive between tasks on threads that were
        # not started by Python (a Qt thread pool, for one).
        self._connections: dict[tuple[int, str], sqlite3.Connection] = {}
        self._placeholders: set[tuple[int, str]] = set()  # in-memory stand-ins for a missing file

    def reader(self) -> sqlite3.Connection:
        """This thread's read-only connection. A missing index file reads as an empty index."""
        key = (threading.get_ident(), "ro")
        with self._lock:
            con = self._connections.get(key)
            is_ph = key in self._placeholders
        if con is not None and (not is_ph or not self.path.exists()):
            return con
        # Open outside _lock (same as writer()): connect() may wait on busy_timeout.
        fresh = connect(self.path, readonly=True)
        fresh_is_ph = is_placeholder(fresh)
        if con is not None and fresh_is_ph:  # the file is there, its tables not yet
            fresh.close()
            return con
        with self._lock:
            old = self._connections.get(key)
            self._connections[key] = fresh
            if fresh_is_ph:
                self._placeholders.add(key)
            else:
                self._placeholders.discard(key)
        if old is not None:
            old.close()
        return fresh

    def writer(self) -> sqlite3.Connection:
        """This thread's read-write connection; creates the index file if needed."""
        key = (threading.get_ident(), "rw")
        with self._lock:
            con = self._connections.get(key)
        if con is None:
            # Not under the lock, which every thread's reader() takes: the first open of an old
            # index migrates it, waiting up to the busy timeout for another process's write. Only
            # this thread adds this thread's connection, so nothing else can add it meanwhile.
            con = connect(self.path)
            with self._lock:
                self._connections[key] = con
        return con

    def connection(self, readonly: bool) -> sqlite3.Connection:
        return self.reader() if readonly else self.writer()

    def close(self):
        """Close the calling thread's connections."""
        ident = threading.get_ident()
        with self._lock:
            for key in [k for k in self._connections if k[0] == ident]:
                self._connections.pop(key).close()
                self._placeholders.discard(key)

    def close_all(self):
        """Close every thread's connections. Only once nothing else is using the index."""
        with self._lock:
            for con in self._connections.values():
                con.close()
            self._connections.clear()
            self._placeholders.clear()


def get_meta(con, key, default=None):
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con, key, value):
    con.execute("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value))


def stored_model(con) -> str | None:
    return get_meta(con, "embed_model")


def has_embeddings(con) -> bool:
    return bool(con.execute("SELECT 1 FROM files WHERE embedding IS NOT NULL LIMIT 1").fetchone())
