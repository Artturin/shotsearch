"""Search: FTS5 over the OCR text, cosine similarity over embeddings, fused by reciprocal rank."""
from __future__ import annotations

import contextlib
import enum
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shotsearch.core.config import RRF_K, SEARCH_POOL
from shotsearch.core.errors import EmptyQueryError, UnknownCategoryError
from shotsearch.core.models import ModelManager
from shotsearch.core.types import HL_END, HL_START, SearchMode, SearchQuery, SearchResult

if TYPE_CHECKING:
    import numpy as np


class Match(enum.IntEnum):
    """Where a text hit has the words of the query. A hit is as good as its worst word."""
    NONE = -1       # term missing from the text
    INSIDE = 0      # inside a word: "cat" in "notification"
    WORD_START = 1  # at the start of a word: "cat" in "catch"
    WORD = 2        # as a whole word


def fts_expr(terms: list[str]) -> str:
    return " ".join('"' + t.replace('"', '""') + '"' for t in terms)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _rate_term(text: str, term: str) -> Match:
    """Where `term` is in `text` at best (both in lower case). An end of the term that is not a
    word character (".nix", "c++") needs no word boundary there."""
    left, right = _is_word_char(term[0]), _is_word_char(term[-1])
    best = Match.NONE
    i = text.find(term)
    while i >= 0:
        if not (left and i and _is_word_char(text[i - 1])):
            end = i + len(term)
            if not (right and end < len(text) and _is_word_char(text[end])):
                return Match.WORD
            best = Match.WORD_START
        elif best is Match.NONE:
            best = Match.INSIDE
        i = text.find(term, i + 1)
    return best


def rate(texts, terms: list[str]) -> Match:
    """How a hit whose text is `texts` matches `terms` (lower case): by its worst term, each
    where it matches best."""
    texts = [t.lower() for t in texts]
    worst = Match.WORD
    for term in terms:
        best = max((_rate_term(text, term) for text in texts), default=Match.NONE)
        if best is Match.NONE:
            return best
        worst = min(worst, best)
    return worst


def text_search(con, query, limit, category, least=Match.INSIDE, *, all_terms=True):
    """(id, snippet) of the images whose text has the terms of `query`: those where the terms are
    whole words first, then word starts, then those with a term inside a word; within each, by
    bm25. Hits that match worse than `least` are left out. With `all_terms=True`, words shorter
    than 3 characters (which cannot use the trigram index) are still checked against each hit."""
    cat_sql, cat_arg = (" AND f.category = ?", [category]) if category else ("", [])
    query_words = query.split()
    fts_terms = [t for t in query_words if len(t) >= 3]  # trigram tokenizer: shorter terms can't use the index
    if fts_terms:
        expr = fts_expr(fts_terms)
        rows = con.execute("SELECT f.id, f.ocr_text, f.description FROM files_fts JOIN files f ON f.id = files_fts.rowid "
                           f"WHERE files_fts MATCH ?{cat_sql} ORDER BY bm25(files_fts)", [expr, *cat_arg])
        terms = query_words if all_terms else fts_terms
    else:  # every word too short for the trigram index: a substring match, with % and _ taken literally
        expr, terms = None, [query]
        like = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        rows = con.execute("SELECT f.id, f.ocr_text, f.description FROM files f "
                           f"WHERE (f.ocr_text LIKE ? ESCAPE '\\' OR f.description LIKE ? ESCAPE '\\'){cat_sql}",
                           [like, like, *cat_arg])
    terms = [t.lower() for t in terms]
    hits: list[tuple[Match, int]] = []
    words = 0
    with contextlib.closing(rows):
        for fid, *texts in rows:
            match = rate(texts, terms)
            if match >= least:
                hits.append((match, fid))
                words += match is Match.WORD
                if words == limit:  # as many whole-word hits as asked for: none further can come before them
                    break
    hits.sort(key=lambda hit: -hit[0])  # stable: within each kind of match, the order of the query
    ids = [fid for _, fid in hits[:limit]]
    snippets = _snippets(con, expr, ids) if expr else {}
    return [(fid, snippets.get(fid)) for fid in ids]


def _snippets(con, expr: str, ids: list[int]) -> dict[int, str]:
    """The matches in these hits' text, marked, in a stretch of it. Only for the hits that are
    shown: making one reads the whole text."""
    out = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out.update(con.execute(
            f"SELECT rowid, snippet(files_fts, -1, char({ord(HL_START)}), char({ord(HL_END)}), '…', 48) "
            f"FROM files_fts WHERE files_fts MATCH ? AND rowid IN ({','.join('?' * len(chunk))})", [expr, *chunk]))
    return out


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
    # hybrid: a term inside a word ("cat" in "notification") is too weak to count as a text match;
    # with even a poor embedding match on top it would outrank the best embedding matches
    least = (Match.WORD if query.whole_words else
             Match.WORD_START if query.mode is SearchMode.HYBRID else Match.INSIDE)
    all_terms = query.mode is SearchMode.TEXT or query.whole_words
    text_hits = [] if query.mode is SearchMode.SEMANTIC else text_search(
        con, text, pool, query.category, least, all_terms=all_terms)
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
