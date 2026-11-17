"""Search: FTS5 over the OCR text, cosine similarity over embeddings, fused by reciprocal rank."""
from __future__ import annotations

from shotsearch.core.config import RRF_K, SEARCH_POOL
from shotsearch.core.db import stored_model
from shotsearch.core.errors import EmptyQueryError, UnknownCategoryError
from shotsearch.core.models import ModelManager
from shotsearch.core.types import HL_END, HL_START, SearchMode, SearchQuery, SearchResult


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
    else:
        like = f"%{query}%"
        sql = (f"SELECT f.id, NULL AS snip FROM files f "
               f"WHERE (f.ocr_text LIKE ? OR f.description LIKE ?){cat_sql} LIMIT ?")
        rows = con.execute(sql, [like, like, *cat_arg, limit]).fetchall()
    return [(r["id"], r["snip"]) for r in rows]


def semantic_search(con, query, limit, category, models: ModelManager, min_sim=None):
    import numpy as np
    model = stored_model(con)
    if not model:
        return []
    cat_sql, cat_arg = (" AND category = ?", [category]) if category else ("", [])
    rows = con.execute(f"SELECT id, embedding FROM files WHERE embedding IS NOT NULL{cat_sql}",
                       cat_arg).fetchall()
    if not rows:
        return []
    ids = np.array([r["id"] for r in rows])
    mat = np.frombuffer(b"".join(r["embedding"] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    q = models.embedder(model).texts([query])[0]
    sims = mat @ q
    top = np.argsort(-sims)[:limit]
    return [(int(ids[i]), float(sims[i])) for i in top if min_sim is None or sims[i] >= min_sim]


def indexed_categories(con) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT DISTINCT category FROM files WHERE category IS NOT NULL ORDER BY 1")]


def check_category(con, category: str | None):
    if not category:
        return
    known = indexed_categories(con)
    if category not in known:
        raise UnknownCategoryError(category, known)


def run_search(con, query: SearchQuery, models: ModelManager) -> list[SearchResult]:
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
        con, text, pool, query.category, models, query.min_sim)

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
