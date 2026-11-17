"""Rough benchmark for description search on a large index; not part of the test suite.

    uv run python tests/bench_semantic_search.py [ROWS]

Builds an index of ROWS (default 20,000) synthetic 768-dimensional embeddings in a temporary
directory, then times a description search that reads every embedding (the first one, and what
every search did before the embeddings were kept) against one that reuses them. It also times what
the generation triggers add to an UPDATE of every row's category (as recategorizing does).
"""
from __future__ import annotations

import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from shotsearch.core import ModelManager, SearchMode, SearchQuery, ShotSearch
from shotsearch.core.db import connect

DIM = 768
MODEL = "bench/model"


class RandomEmbedder:
    name, scale = MODEL, 100.0

    def images(self, images):
        raise NotImplementedError("the benchmark only searches")

    def texts(self, texts):
        v = np.random.default_rng(len(texts)).standard_normal((len(texts), DIM)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def build(db: Path, rows: int):
    rng = np.random.default_rng(0)
    con = connect(db)
    with con:
        con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('embed_model', ?)", (MODEL,))
        con.executemany(
            "INSERT INTO files(path, hash, ocr_text, category, category_score, embedding) VALUES (?, ?, '', ?, 0.5, ?)",
            ((f"/pics/{i:06}.png", f"h{i}", f"c{i % 7}", rng.standard_normal(DIM).astype(np.float32).tobytes())
             for i in range(rows)))
    con.close()


def timed(fn, times=10) -> float:
    durations = []
    for _ in range(times):
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations)


def update_all_categories(db: Path) -> float:
    """A plain connection: `connect` would create the triggers again (db.SCHEMA)."""
    con = sqlite3.connect(db)
    start = time.perf_counter()
    with con:
        con.execute("UPDATE files SET category = category || 'x'")
    con.close()
    return time.perf_counter() - start


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "index.db"
        build(db, rows)
        app = ShotSearch(db, models=ModelManager(embedder_factory=lambda name, device: RandomEmbedder()),
                         categories_path=Path(tmp) / "categories.json")
        query = SearchQuery("a cat", SearchMode.SEMANTIC)
        category = SearchQuery("a cat", SearchMode.SEMANTIC, category="c3")
        app.search(query)  # the first search reads everything

        def uncached():
            app._vectors.clear()
            app.search(query)

        print(f"{rows} images, {DIM} dimensions ({rows * DIM * 4 / 1e6:.0f} MB of embeddings)")
        print(f"  search reading every embedding: {timed(uncached) * 1000:7.1f} ms")
        print(f"  search with them kept:          {timed(lambda: app.search(query)) * 1000:7.1f} ms")
        print(f"  ... and a category filter:      {timed(lambda: app.search(category)) * 1000:7.1f} ms")
        app.close()

        with_triggers = update_all_categories(db)
        con = sqlite3.connect(db)
        with con:
            for (name,) in con.execute("SELECT name FROM sqlite_master WHERE name LIKE 'files_generation_%'").fetchall():
                con.execute(f"DROP TRIGGER {name}")
        con.close()
        without = update_all_categories(db)
        print(f"  UPDATE of every category: {with_triggers * 1000:.0f} ms with the generation triggers, "
              f"{without * 1000:.0f} ms without")


if __name__ == "__main__":
    main()
