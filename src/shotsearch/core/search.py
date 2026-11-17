"""Search: FTS5 over the OCR text, cosine similarity over embeddings, fused by reciprocal rank."""
from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shotsearch.core.config import RRF_K, SEARCH_POOL
from shotsearch.core.errors import EmptyQueryError, UnknownCategoryError
from shotsearch.core.models import ModelManager
from shotsearch.core.types import HL_END, HL_START, SearchMode, SearchQuery, SearchResult

if TYPE_CHECKING:
    import numpy as np


def fts_expr(query: str) -> str:
    # trigram tokenizer: terms shorter than 3 chars can't use the index
    terms = [t for t in query.split() if len(t) >= 3]
    return " ".join('"' + t.replace('"', '""') + '"' for t in terms)


def text_search(con, query, limit, category):
    cat_sql, cat_arg = (" AND f.category = ?", [category]) if category else ("", [])
    expr = fts_expr(query)
    if expr:
        sql = (f"SELECT f.id, snippet(files_fts, -1, char({ord(HL_START)}), char({ord(HL_END)}), '…', 48) AS snip "
               "FROM files_fts JOIN files f ON f.id = files_fts.rowid "
               f"WHERE files_fts MATCH ?{cat_sql} ORDER BY bm25(files_fts) LIMIT ?")
        rows = con.execute(sql, [expr, *cat_arg, limit]).fetchall()
    else:  # every word too short for the trigram index: a substring match, with % and _ taken literally
        like = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        sql = (f"SELECT f.id, NULL AS snip FROM files f "
               f"WHERE (f.ocr_text LIKE ? ESCAPE '\\' OR f.description LIKE ? ESCAPE '\\'){cat_sql} LIMIT ?")
        rows = con.execute(sql, [like, like, *cat_arg, limit]).fetchall()
    return [(r["id"], r["snip"]) for r in rows]


@dataclass(frozen=True)
class Vectors:
    """Every embedding in the index as one matrix, with each row's file id and category."""
    model: str
    ids: np.ndarray         # int64, one per row of `matrix`
    matrix: np.ndarray      # float32, rows x dimensions
    categories: np.ndarray  # object: str or None


def load_vectors(con, model: str) -> Vectors:
    """Read every embedding (about 3 kB each: 150 MB for 50,000 images)."""
    import numpy as np
    rows = con.execute("SELECT id, embedding, category FROM files WHERE embedding IS NOT NULL").fetchall()
    ids = np.fromiter((r["id"] for r in rows), dtype=np.int64, count=len(rows))
    matrix = (np.frombuffer(b"".join(r["embedding"] for r in rows), dtype=np.float32).reshape(len(rows), -1)
              if rows else np.zeros((0, 0), dtype=np.float32))
    categories = np.array([r["category"] for r in rows], dtype=object)
    return Vectors(model, ids, matrix, categories)


@contextlib.contextmanager
def read_snapshot(con):
    """One read transaction, so that everything read inside sees the same state of the index."""
    if con.in_transaction:  # inside the caller's own
        yield
        return
    con.execute("BEGIN")
    try:
        yield
    finally:
        if con.in_transaction:
            con.execute("ROLLBACK")  # nothing was written


class VectorCache:
    """Keeps `load_vectors` between description searches, which otherwise read every embedding
    each time (seconds for a large index). Kept while the index's model and generation stay the
    same: triggers (db.SCHEMA) count every insert and delete in `files` and every change of an
    embedding or category, by any process. An index without a generation (made by an older
    version, read without being migrated) is read again for every search. Thread-safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key: tuple[str, str] | None = None  # (generation, model)
        self._vectors: Vectors | None = None

    def get(self, con) -> Vectors | None:
        """The index's vectors, or None if it has no embeddings model yet."""
        with read_snapshot(con):  # the generation, the model and the rows must agree
            meta = dict(con.execute("SELECT key, value FROM meta WHERE key IN ('generation', 'embed_model')"))
            generation, model = meta.get("generation"), meta.get("embed_model")
            if not model:
                return None
            with self._lock:
                if generation is not None and self._key == (generation, model):
                    return self._vectors
                vectors = load_vectors(con, model)
                self._key, self._vectors = ((generation, model), vectors) if generation is not None else (None, None)
                return vectors

    def clear(self):
        with self._lock:
            self._key = self._vectors = None


def semantic_search(con, query, limit, category, models: ModelManager, min_sim=None,
                    cache: VectorCache | None = None):
    import numpy as np
    vectors = (cache or VectorCache()).get(con)
    if vectors is None:
        return []
    rows = np.flatnonzero(vectors.categories == category) if category else np.arange(len(vectors.ids))
    if not len(rows):
        return []
    q = models.embedder(vectors.model).texts([query])[0]
    sims = (vectors.matrix @ q)[rows]  # the category filter after the product: no copy of the matrix
    top = np.argsort(-sims)[:limit]
    return [(int(vectors.ids[rows[i]]), float(sims[i])) for i in top if min_sim is None or sims[i] >= min_sim]


def indexed_categories(con) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT DISTINCT category FROM files WHERE category IS NOT NULL ORDER BY 1")]


def check_category(con, category: str | None):
    if not category:
        return
    known = indexed_categories(con)
    if category not in known:
        raise UnknownCategoryError(category, known)


def run_search(con, query: SearchQuery, models: ModelManager, cache: VectorCache | None = None) -> list[SearchResult]:
    check_category(con, query.category)
    text = query.text.strip()
    if not text:
        if not query.category:
            raise EmptyQueryError
        rows = con.execute("SELECT id FROM files WHERE category=? ORDER BY category_score DESC LIMIT ?",
                           (query.category, query.limit)).fetchall()
        return fetch_results(con, [(r["id"], None, 0.0, None) for r in rows])

    pool = max(SEARCH_POOL, query.limit)  # candidates per retriever; never fewer than asked for
    text_hits = [] if query.mode is SearchMode.SEMANTIC else text_search(con, text, pool, query.category)
    sem_hits = [] if query.mode is SearchMode.TEXT else semantic_search(
        con, text, pool, query.category, models, query.min_sim, cache)

    scores: dict[int, float] = {}
    snippets: dict[int, str | None] = {}
    for rank, (fid, snip) in enumerate(text_hits):
        scores[fid] = scores.get(fid, 0.0) + 1.0 / (RRF_K + rank + 1)
        snippets[fid] = snip
    sims = dict(sem_hits)
    for rank, (fid, _sim) in enumerate(sem_hits):
        scores[fid] = scores.get(fid, 0.0) + 1.0 / (RRF_K + rank + 1)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[: query.limit]
    return fetch_results(con, [(fid, snippets.get(fid), sc, sims.get(fid)) for fid, sc in ranked])


def fetch_results(con, items) -> list[SearchResult]:
    out = []
    for fid, snip, score, sim in items:
        r = con.execute("SELECT path, category, category_score, ocr_text FROM files WHERE id=?",
                        (fid,)).fetchone()
        if not r:
            continue
        if not snip:
            first = next((ln for ln in r["ocr_text"].splitlines() if ln.strip()), "")
            snip = first[:100]
        out.append(SearchResult(id=fid, path=r["path"], category=r["category"],
                                category_score=r["category_score"], score=score, similarity=sim,
                                snippet=snip or ""))
    return out
