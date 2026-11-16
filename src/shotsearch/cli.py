"""shotsearch: OCR + semantic search and categorisation for screenshots and memes.

Pipeline per image:
  1. RapidOCR (PP-OCR ONNX models, bundled) -> text, stored in an SQLite FTS5
     trigram index so partial words match.
  2. SigLIP 2 image embedding -> stored as float32 blobs; used for searching by
     description ("cat on keyboard") and for zero-shot categories.
  3. Category = the closest prompt from a user-editable category list.

Search fuses full-text and embedding results with reciprocal rank fusion.
Files are tracked by size+mtime and sha256, so moved or duplicated files are
not re-analysed.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

PROG = "shotsearch"
DEFAULT_MODEL = "google/siglip2-base-patch16-224"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
SEARCH_POOL = 50  # candidates taken from each retriever before fusion
RRF_K = 60
# Bump when classify() or the way prompts are embedded changes: labels stored
# under an older value are reported as stale until `recategorize` is run.
CATEGORY_SCORING = 2

# Edit these, or put your own in $XDG_CONFIG_HOME/shotsearch/categories.json
# ({"name": "prompt", ...}) and run `shotsearch recategorize`.
DEFAULT_CATEGORIES = {
    "screenshot": "a screenshot of a computer or phone screen",
    "anime": "an anime or manga style illustration",
    #
    "meme": "a meme with caption text",
    "photo": "a photo taken with a camera",
    "document": "a scanned document, receipt or page of text",
    "diagram": "a chart, graph or diagram",
    "digital_art": "a digital painting or 3D render",
    "cartoon": "a western cartoon or comic",
}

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
    indexed_at     REAL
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
"""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def die(msg: str, code: int = 1):
    print(f"{PROG}: error: {msg}", file=sys.stderr)
    sys.exit(code)


def warn(msg: str):
    print(f"{PROG}: warning: {msg}", file=sys.stderr)


def xdg(var: str, fallback: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / fallback) / PROG


def default_db() -> Path:
    return Path(os.environ.get("SHOTSEARCH_DB") or xdg("XDG_DATA_HOME", ".local/share") / "index.db")


def categories_file() -> Path:
    return xdg("XDG_CONFIG_HOME", ".config") / "categories.json"


def tilde(p: str) -> str:
    home = str(Path.home())
    return "~" + p[len(home):] if p == home or p.startswith(home + os.sep) else p


class Style:
    def __init__(self, enabled: bool):
        on = enabled and not os.environ.get("NO_COLOR")
        self.b = "\033[1m" if on else ""
        self.d = "\033[2m" if on else ""
        self.c = "\033[36m" if on else ""
        self.y = "\033[33m" if on else ""
        self.m = "\033[35m" if on else ""
        self.hl = "\033[1;33m" if on else "["
        self.hl_end = "\033[0m" if on else "]"
        self.r = "\033[0m" if on else ""


class Progress:
    def __init__(self, total: int, label: str):
        self.total, self.label, self.n = total, label, 0
        self.tty = sys.stderr.isatty()
        self.start = time.monotonic()

    def step(self, what: str = ""):
        self.n += 1
        if self.tty:
            rate = self.n / max(time.monotonic() - self.start, 1e-6)
            line = f"\r{self.label} {self.n}/{self.total} ({rate:.1f}/s) {tilde(what)}"
            cols = shutil.get_terminal_size((100, 20)).columns
            print(line[: cols - 1].ljust(cols - 1), end="", file=sys.stderr, flush=True)
        elif self.n % 100 == 0 or self.n == self.total:
            print(f"{self.label} {self.n}/{self.total}", file=sys.stderr)

    def done(self):
        if self.tty and self.n:
            print(file=sys.stderr)


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_categories() -> dict[str, str]:
    p = categories_file()
    if not p.exists():
        return dict(DEFAULT_CATEGORIES)
    try:
        data = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        die(f"{p}: {e}")
    if not isinstance(data, dict) or not data or not all(
        isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in data.items()
    ):
        die(f'{p}: expected a JSON object like {{"name": "prompt", ...}}')
    return data


# --------------------------------------------------------------------------- #
# database
# --------------------------------------------------------------------------- #

def connect(db_path: Path, readonly: bool = False) -> sqlite3.Connection:
    if sqlite3.sqlite_version_info < (3, 34, 0):
        die(f"SQLite {sqlite3.sqlite_version} is too old; the FTS5 trigram tokenizer needs 3.34+")
    if readonly:
        if not db_path.exists():
            con = sqlite3.connect(":memory:")  # behave like an empty index
            con.executescript(SCHEMA)
        else:
            # as_uri() percent-encodes '#', '?' and '%', which would otherwise cut the path short
            con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db_path)
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
    con.row_factory = sqlite3.Row
    return con


def get_meta(con, key, default=None):
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con, key, value):
    con.execute("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value))


def stored_model(con) -> str | None:
    return get_meta(con, "embed_model")


def categories_fingerprint(cats: dict[str, str]) -> str:
    """What stored category labels were computed from."""
    return json.dumps({"scoring": CATEGORY_SCORING, "categories": cats}, sort_keys=True)


def categories_stale(con, cats: dict[str, str]) -> bool:
    """True if images were labelled with other categories (or older scoring) than the current ones."""
    if not con.execute("SELECT 1 FROM files WHERE category IS NOT NULL LIMIT 1").fetchone():
        return False
    return get_meta(con, "categories") != categories_fingerprint(cats)


def warn_if_categories_stale(con):
    if categories_stale(con, load_categories()):
        warn(f"categories have changed since images were labelled; run `{PROG} recategorize`")


# --------------------------------------------------------------------------- #
# models (imported lazily so `search -t`, `stats`, dry runs etc. stay fast)
# --------------------------------------------------------------------------- #

def load_image(path: Path):
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 400_000_000  # long scrolling screenshots
    with Image.open(path) as im:
        im.seek(0)  # first frame of GIFs
        im = ImageOps.exif_transpose(im)
        if im.has_transparency_data:
            # plain convert("RGB") drops alpha and usually leaves black, hiding dark text from OCR
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        return im.convert("RGB")


class OCR:
    def __init__(self, params: dict | None = None, threads: int | None = None):
        try:
            from rapidocr import RapidOCR
        except ImportError:
            die("rapidocr is not installed (pip install rapidocr onnxruntime)")
        base = {"Global.log_level": "error"}
        if threads:
            base["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        base.update(params or {})
        self.engine = RapidOCR(params=base)

    def __call__(self, image) -> tuple[str, float | None]:
        import numpy as np
        bgr = np.asarray(image)[:, :, ::-1]  # RapidOCR expects OpenCV BGR arrays
        res = self.engine(np.ascontiguousarray(bgr))
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        text = "\n".join(t.strip() for t in txts if t and t.strip())
        conf = float(sum(scores) / len(scores)) if scores else None
        return text, conf


class Embedder:
    def __init__(self, model_name: str, device: str = "auto"):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError:
            die("torch and transformers are needed for embeddings (or use `search -t`)")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.device, self.name = torch, device, model_name
        self._hf_logging = hf_logging
        hf_logging.set_verbosity_error()  # config warnings on every load
        self.model = self._pretrained(AutoModel).eval().to(device)
        self.tok = self._pretrained(AutoTokenizer)
        self._image_proc_cls, self._image_proc = AutoImageProcessor, None  # only indexing needs it
        self.scale = self.model.logit_scale.detach().exp().item()

    def _pretrained(self, cls):
        """Load from the local HF cache, skipping the hub round-trip (~1 s); download only if needed."""
        self._hf_logging.disable_progress_bar()  # "Loading weights" bar on every run
        try:
            return cls.from_pretrained(self.name, local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached (or incomplete): the normal path downloads or reports
            print(f"{PROG}: fetching {self.name} from Hugging Face", file=sys.stderr)
            self._hf_logging.enable_progress_bar()
            return cls.from_pretrained(self.name)

    def _norm(self, out):
        t = out if isinstance(out, self.torch.Tensor) else getattr(out, "pooler_output", out[0])
        t = t / t.norm(dim=-1, keepdim=True)
        return t.float().cpu().numpy()

    def images(self, images):
        if self._image_proc is None:
            self._image_proc = self._pretrained(self._image_proc_cls)
        with self.torch.inference_mode():
            inputs = self._image_proc(images=images, return_tensors="pt").to(self.device)
            return self._norm(self.model.get_image_features(**inputs))

    def texts(self, texts):
        # SigLIP was trained on lowercased text and the SigLIP 2 tokenizer doesn't lowercase:
        # "A Seal" and "a seal" otherwise embed quite differently.
        texts = [t.lower() for t in texts]
        with self.torch.inference_mode():
            inputs = self.tok(texts, padding="max_length", max_length=64,
                              truncation=True, return_tensors="pt").to(self.device)
            return self._norm(self.model.get_text_features(**inputs))


def classify(img_emb, cat_emb, cat_names, scale):
    """Zero-shot: closest category prompt; score is the softmax probability over all categories.

    (SigLIP's own per-pair sigmoid stays near zero for short prompts, so it says
    little about how clear the choice was.)
    """
    import numpy as np
    logits = img_emb @ cat_emb.T * scale
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    idx = probs.argmax(axis=1)
    return [(cat_names[i], float(probs[n, i])) for n, i in enumerate(idx)]


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #

@dataclass
class Item:
    path: Path
    hash: str
    size: int
    mtime: float
    row_id: int | None = None


@dataclass
class Plan:
    unchanged: int = 0
    touched: list = field(default_factory=list)   # (row_id, size, mtime): same content, new mtime
    moved: list = field(default_factory=list)     # (row_id, old_path, Item)
    copies: list = field(default_factory=list)    # (source_row_id, Item): duplicate content
    analyse: list = field(default_factory=list)   # Item: new or changed content
    copies_after: list = field(default_factory=list)  # (source_path, Item): duplicates of new items
    missing: list = field(default_factory=list)   # (row_id, path): gone from disk


def walk_images(root: Path, exts: set[str]):
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if Path(name).suffix.lower() in exts:
                yield Path(dirpath) / name


def iter_images(roots: list[Path], exts: set[str]):
    seen: set[Path] = set()  # roots may overlap or repeat; each file once
    for root in roots:
        for p in walk_images(root, exts):
            if p not in seen:
                seen.add(p)
                yield p


def under(path: str, roots: list[Path]) -> bool:
    return any(path == str(r) or path.startswith(str(r) + os.sep) for r in roots)


def make_plan(con, roots, exts, retry_errors: bool, force: bool = False) -> Plan:
    plan = Plan()
    rows = {r["path"]: r for r in con.execute("SELECT id, path, size, mtime, hash, error FROM files")}
    seen: set[str] = set()
    new: list[Item] = []

    for p in iter_images(roots, exts):
        key = str(p)
        try:
            st = p.stat()
        except OSError:
            continue
        seen.add(key)
        row = rows.get(key)
        redo = bool(row) and (force or (retry_errors and bool(row["error"])))
        if row and row["size"] == st.st_size and row["mtime"] == st.st_mtime:
            if redo:
                plan.analyse.append(Item(p, row["hash"], st.st_size, st.st_mtime, row["id"]))
            else:
                plan.unchanged += 1
            continue
        try:
            h = sha256_file(p)
        except OSError as e:
            warn(f"{p}: {e}")
            continue
        if row and row["hash"] == h and not redo:
            plan.touched.append((row["id"], st.st_size, st.st_mtime))
        elif row:
            plan.analyse.append(Item(p, h, st.st_size, st.st_mtime, row["id"]))
        else:
            new.append(Item(p, h, st.st_size, st.st_mtime))

    missing = [r for path, r in rows.items() if path not in seen and under(path, roots)]
    missing_by_hash: dict[str, list] = {}
    for r in missing:
        missing_by_hash.setdefault(r["hash"], []).append(r)
    missing_ids = {r["id"] for r in missing}
    # rows that will still exist afterwards and can donate their analysis
    donors = {}
    for r in rows.values():
        if r["id"] not in missing_ids and r["hash"] and not r["error"]:
            donors.setdefault(r["hash"], r["id"])

    moved_ids = set()
    new_hashes: dict[str, str] = {}
    for it in new:
        cands = None if force else missing_by_hash.get(it.hash)  # --force: don't reuse stored analysis
        if cands:
            r = cands.pop()
            moved_ids.add(r["id"])
            plan.moved.append((r["id"], r["path"], it))
            if not r["error"]:
                donors.setdefault(it.hash, r["id"])  # later duplicates can copy from it
        elif it.hash in donors and not force:
            plan.copies.append((donors[it.hash], it))
        elif it.hash in new_hashes:
            plan.copies_after.append((new_hashes[it.hash], it))
        else:
            new_hashes[it.hash] = str(it.path)
            plan.analyse.append(it)
    plan.missing = [(r["id"], r["path"]) for r in missing if r["id"] not in moved_ids]
    return plan


def print_plan(plan: Plan, dry_run: bool, keep_missing: bool, verbose: bool):
    s = Style(sys.stdout.isatty())
    prefix = f"{s.y}[dry-run]{s.r} " if dry_run else ""
    remove = "kept (--keep-missing)" if keep_missing else "removed from index"
    lines = [
        f"{len(plan.analyse):6} to analyse (new or changed)",
        f"{len(plan.moved):6} moved/renamed (analysis reused)",
        f"{len(plan.copies) + len(plan.copies_after):6} duplicates (analysis copied)",
        f"{len(plan.touched):6} touched (same content, new mtime)",
        f"{len(plan.missing):6} missing from disk ({remove})",
        f"{plan.unchanged:6} unchanged",
    ]
    print(prefix + "index plan:")
    for line in lines:
        print("  " + line)
    if dry_run and verbose:
        for it in plan.analyse:
            print(f"  analyse  {tilde(str(it.path))}")
        for _, old, it in plan.moved:
            print(f"  move     {tilde(old)} -> {tilde(str(it.path))}")
        for _, it in plan.copies + plan.copies_after:
            print(f"  copy     {tilde(str(it.path))}")
        for _, path in plan.missing:
            print(f"  missing  {tilde(path)}")


UPSERT = """
INSERT INTO files(path, size, mtime, hash, width, height, ocr_text, ocr_conf, description,
                  category, category_score, embedding, error, indexed_at)
VALUES(:path, :size, :mtime, :hash, :width, :height, :ocr_text, :ocr_conf, '',
       :category, :category_score, :embedding, :error, :indexed_at)
ON CONFLICT(path) DO UPDATE SET
    size=excluded.size, mtime=excluded.mtime, hash=excluded.hash, width=excluded.width,
    height=excluded.height, ocr_text=excluded.ocr_text, ocr_conf=excluded.ocr_conf,
    description='', category=excluded.category, category_score=excluded.category_score,
    embedding=excluded.embedding, error=excluded.error, indexed_at=excluded.indexed_at
"""

COPY = """
INSERT INTO files(path, size, mtime, hash, width, height, ocr_text, ocr_conf, description,
                  category, category_score, embedding, error, indexed_at)
SELECT ?, ?, ?, hash, width, height, ocr_text, ocr_conf, description,
       category, category_score, embedding, error, ?
FROM files WHERE id=?
"""


def apply_plan(con, plan: Plan, args):
    now = time.time()
    with con:
        for row_id, _old, it in plan.moved:
            con.execute("UPDATE files SET path=?, size=?, mtime=? WHERE id=?",
                        (str(it.path), it.size, it.mtime, row_id))
        for row_id, size, mtime in plan.touched:
            con.execute("UPDATE files SET size=?, mtime=? WHERE id=?", (size, mtime, row_id))
        if not args.keep_missing:
            con.executemany("DELETE FROM files WHERE id=?", [(i,) for i, _ in plan.missing])
        for src, it in plan.copies:
            con.execute(COPY, (str(it.path), it.size, it.mtime, now, src))

    if not plan.analyse:
        return 0

    # OCR is ~95% of the work. Several images at once with few threads each is
    # both faster and much lighter on CPU than one image using every core.
    ocr = None if args.no_ocr else OCR(args.ocr_params, threads=2 if args.jobs > 1 else None)
    emb = Embedder(args.model, args.device)
    cats = load_categories()
    cat_names = list(cats)
    cat_emb = emb.texts(list(cats.values()))
    with con:
        set_meta(con, "embed_model", args.model)
        if not categories_stale(con, cats):  # else leave the old value so the warning stays
            set_meta(con, "categories", categories_fingerprint(cats))

    progress = Progress(len(plan.analyse), "analysing")
    pool = ThreadPoolExecutor(max_workers=args.jobs)
    try:
        errors = analyse_batches(con, plan.analyse, args.batch_size, pool, ocr, emb,
                                 cat_emb, cat_names, progress)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    progress.done()

    with con:
        for src_path, it in plan.copies_after:
            src = con.execute("SELECT id FROM files WHERE path=?", (src_path,)).fetchone()
            if src:
                con.execute(COPY, (str(it.path), it.size, it.mtime, time.time(), src["id"]))
    return errors


def load_and_ocr(it: Item, ocr):
    """-> (record for UPSERT, image for the embedder or None on error). Runs in worker threads."""
    rec = {"path": str(it.path), "size": it.size, "mtime": it.mtime, "hash": it.hash,
           "width": None, "height": None, "ocr_text": "", "ocr_conf": None, "category": None,
           "category_score": None, "embedding": None, "error": None, "indexed_at": time.time()}
    try:
        im = load_image(it.path)
        rec["width"], rec["height"] = im.size
        if ocr:
            rec["ocr_text"], rec["ocr_conf"] = ocr(im)
        im.thumbnail((1024, 1024))  # the embedder resizes to 224/384 anyway
        return rec, im
    except Exception as e:  # noqa: BLE001 - keep going, record the error
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec, None


def analyse_batches(con, items, batch_size, pool, ocr, emb, cat_emb, cat_names, progress) -> int:
    import numpy as np
    errors = 0
    for batch in chunks(items, batch_size):
        records, images = [], []
        for rec, im in pool.map(functools.partial(load_and_ocr, ocr=ocr), batch):
            records.append(rec)
            if im is not None:
                images.append(im)
            progress.step(rec["path"])

        ok = [r for r in records if r["error"] is None]
        if ok:
            try:
                vecs = emb.images(images)
            except Exception:  # noqa: BLE001 - retry one at a time to isolate the bad image
                vecs = []
                for r, im in zip(ok, images):
                    try:
                        vecs.append(emb.images([im])[0])
                    except Exception as e:  # noqa: BLE001
                        r["error"] = f"embedding failed: {e}"
                ok = [r for r in ok if r["error"] is None]
            if len(vecs):
                vecs = np.stack(vecs)
                labels = classify(vecs, cat_emb, cat_names, emb.scale)
                for r, vec, (cat, score) in zip(ok, vecs, labels):
                    r["embedding"] = vec.astype(np.float32).tobytes()
                    r["category"], r["category_score"] = cat, score

        with con:
            con.executemany(UPSERT, records)
        errors += sum(1 for r in records if r["error"])
    return errors


def cmd_index(args):
    exts = set(IMAGE_EXTS)
    try:
        import pillow_heif  # optional HEIC/HEIF support
        pillow_heif.register_heif_opener()
        exts |= {".heic", ".heif"}
    except ImportError:
        pass
    from PIL import features
    if features.check("avif"):  # built into Pillow 11.3+
        exts.add(".avif")

    roots = []
    for r in args.paths:
        p = Path(r).expanduser().resolve()
        if not p.exists():
            die(f"no such file or directory: {r}")
        roots.append(p)

    con = connect(args.db, readonly=args.dry_run)
    prev = stored_model(con)
    if args.model is None:
        args.model = prev or DEFAULT_MODEL
    elif prev and prev != args.model and con.execute(
            "SELECT 1 FROM files WHERE embedding IS NOT NULL LIMIT 1").fetchone():
        die(f"index was built with {prev}; mixing embedding models breaks search. "
            f"Use --model {prev}, or start a new index with --db.")

    warn_if_categories_stale(con)
    plan = make_plan(con, roots, exts, args.retry_errors, args.force)
    print_plan(plan, args.dry_run, args.keep_missing, args.verbose)
    if args.dry_run:
        if plan.analyse:
            print(f"  would load OCR + {args.model} and analyse {len(plan.analyse)} image(s)")
        return 0
    errors = apply_plan(con, plan, args)
    if errors:
        warn(f"{errors} image(s) failed; see `{PROG} stats --errors`, retry with --retry-errors")
    return 0


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #

def fts_expr(query: str) -> str:
    # trigram tokenizer: terms shorter than 3 chars can't use the index
    terms = [t for t in query.split() if len(t) >= 3]
    return " ".join('"' + t.replace('"', '""') + '"' for t in terms)


def text_search(con, query, limit, category):
    cat_sql, cat_arg = (" AND f.category = ?", [category]) if category else ("", [])
    expr = fts_expr(query)
    if expr:
        sql = ("SELECT f.id, snippet(files_fts, -1, char(2), char(3), '…', 48) AS snip "
               "FROM files_fts JOIN files f ON f.id = files_fts.rowid "
               f"WHERE files_fts MATCH ?{cat_sql} ORDER BY bm25(files_fts) LIMIT ?")
        rows = con.execute(sql, [expr, *cat_arg, limit]).fetchall()
    else:
        like = f"%{query}%"
        sql = (f"SELECT f.id, NULL AS snip FROM files f "
               f"WHERE (f.ocr_text LIKE ? OR f.description LIKE ?){cat_sql} LIMIT ?")
        rows = con.execute(sql, [like, like, *cat_arg, limit]).fetchall()
    return [(r["id"], r["snip"]) for r in rows]


def semantic_search(con, query, limit, category, device, min_sim=None):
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
    q = Embedder(model, device).texts([query])[0]
    sims = mat @ q
    top = np.argsort(-sims)[:limit]
    return [(int(ids[i]), float(sims[i])) for i in top if min_sim is None or sims[i] >= min_sim]


def check_category(con, category: str | None):
    if not category:
        return
    known = [r[0] for r in con.execute(
        "SELECT DISTINCT category FROM files WHERE category IS NOT NULL ORDER BY 1")]
    if category not in known:
        die(f"no images in category {category!r}; the index has: {', '.join(known) or '(nothing yet)'}")


def run_search(con, args) -> list[dict]:
    check_category(con, args.category)
    query = " ".join(args.query).strip()
    if not query:
        if not args.category:
            die("give a query, a --category, or both")
        rows = con.execute("SELECT id FROM files WHERE category=? ORDER BY category_score DESC LIMIT ?",
                           (args.category, args.limit)).fetchall()
        return fetch_results(con, [(r["id"], None, 0.0, None) for r in rows])

    pool = max(SEARCH_POOL, args.limit)  # candidates per retriever; never fewer than asked for
    text_hits = [] if args.semantic else text_search(con, query, pool, args.category)
    sem_hits = [] if args.text else semantic_search(con, query, pool, args.category, args.device,
                                                    args.min_sim)

    scores: dict[int, float] = {}
    snippets: dict[int, str | None] = {}
    for rank, (fid, snip) in enumerate(text_hits):
        scores[fid] = scores.get(fid, 0.0) + 1.0 / (RRF_K + rank + 1)
        snippets[fid] = snip
    sims = dict(sem_hits)
    for rank, (fid, _sim) in enumerate(sem_hits):
        scores[fid] = scores.get(fid, 0.0) + 1.0 / (RRF_K + rank + 1)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[: args.limit]
    return fetch_results(con, [(fid, snippets.get(fid), sc, sims.get(fid)) for fid, sc in ranked])


def fetch_results(con, items):
    out = []
    for fid, snip, score, sim in items:
        r = con.execute("SELECT path, category, category_score, ocr_text FROM files WHERE id=?",
                        (fid,)).fetchone()
        if not r:
            continue
        if not snip:
            first = next((ln for ln in r["ocr_text"].splitlines() if ln.strip()), "")
            snip = first[:100]
        out.append({"path": r["path"], "category": r["category"], "category_score": r["category_score"],
                    "score": score, "similarity": sim, "snippet": snip or ""})
    return out


def cmd_search(args):
    con = connect(args.db, readonly=True)
    results = run_search(con, args)
    if args.json:
        for r in results:
            r["snippet"] = r["snippet"].replace("\x02", "").replace("\x03", "")
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif args.paths:
        for r in results:
            print(r["path"])
    else:
        s = Style(sys.stdout.isatty())
        if not results:
            print(f"{s.d}no matches{s.r}", file=sys.stderr)
        for i, r in enumerate(results, 1):
            cat = f"{r['category'] or '?'} {r['category_score'] or 0:.2f}"
            print(f"{s.d}{i:3}.{s.r} {s.y}{cat:<16}{s.r} {s.b}{tilde(r['path'])}{s.r}")
            snip = " ".join(r["snippet"].split())
            if snip:
                snip = snip.replace("\x02", s.hl).replace("\x03", s.hl_end)
                print(f"     {s.d}{snip}{s.r}")
    return 0 if results else 1


def cmd_pick(args):
    if not shutil.which("fzf"):
        die("fzf is not installed")
    con = connect(args.db, readonly=True)
    results = run_search(con, args)
    if not results:
        print("no matches", file=sys.stderr)
        return 1
    if shutil.which("chafa"):
        preview = "chafa --size=${FZF_PREVIEW_COLUMNS}x${FZF_PREVIEW_LINES} {}"
    else:
        preview = f"{shlex.quote(sys.executable)} -m shotsearch --db {shlex.quote(str(args.db))} show {{}}"
    proc = subprocess.run(
        ["fzf", "--multi", "--preview", preview, "--preview-window", "right,60%"],
        input="\n".join(r["path"] for r in results), text=True, stdout=subprocess.PIPE, check=False)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    return proc.returncode


# --------------------------------------------------------------------------- #
# other commands
# --------------------------------------------------------------------------- #

def cmd_show(args):
    con = connect(args.db, readonly=True)
    path = str(Path(args.path).expanduser().resolve())
    r = con.execute("SELECT * FROM files WHERE path=?", (path,)).fetchone()
    if not r:
        die(f"not in index: {args.path}")
    s = Style(sys.stdout.isatty())
    print(f"{s.b}{tilde(r['path'])}{s.r}")
    print(f"  category  {r['category']} ({(r['category_score'] or 0):.2f})")
    print(f"  size      {r['width']}x{r['height']}, {r['size']} bytes")
    if r["ocr_conf"] is not None:
        print(f"  ocr conf  {r['ocr_conf']:.2f}")
    if r["error"]:
        print(f"  error     {r['error']}")
    if r["description"]:
        print(f"\n{s.b}Description{s.r}\n{r['description']}")
    print(f"\n{s.b}Text{s.r}\n{r['ocr_text'] or s.d + '(none)' + s.r}")
    return 0


def cmd_stats(args):
    con = connect(args.db, readonly=True)
    total = con.execute("SELECT count(*) FROM files").fetchone()[0]
    with_text = con.execute("SELECT count(*) FROM files WHERE ocr_text != ''").fetchone()[0]
    errs = con.execute("SELECT count(*) FROM files WHERE error IS NOT NULL").fetchone()[0]
    print(f"index      {args.db}")
    print(f"model      {stored_model(con) or '-'}")
    print(f"images     {total} ({with_text} with text, {errs} errors)")
    print("categories:")
    for row in con.execute("SELECT coalesce(category, '-') c, count(*) n, avg(category_score) s "
                           "FROM files GROUP BY c ORDER BY n DESC"):
        print(f"  {row['c']:<16} {row['n']:6}   avg score {row['s'] or 0:.2f}")
    if args.errors:
        for row in con.execute("SELECT path, error FROM files WHERE error IS NOT NULL"):
            print(f"  {tilde(row['path'])}: {row['error']}")
    warn_if_categories_stale(con)
    return 0


def cmd_recategorize(args):
    import numpy as np
    con = connect(args.db, readonly=args.dry_run)
    model = stored_model(con)
    if not model:
        die("index has no embeddings yet; run `index` first")
    cats = load_categories()
    rows = con.execute("SELECT id, category, embedding FROM files WHERE embedding IS NOT NULL").fetchall()
    if not rows:
        return 0
    emb = Embedder(model, args.device)
    mat = np.frombuffer(b"".join(r["embedding"] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    new = classify(mat, emb.texts(list(cats.values())), list(cats), emb.scale)
    changes: dict[tuple, int] = {}
    for r, (cat, _) in zip(rows, new):
        if r["category"] != cat:
            changes[(r["category"], cat)] = changes.get((r["category"], cat), 0) + 1
    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}{sum(changes.values())} of {len(rows)} image(s) change category")
    for (old, nw), n in sorted(changes.items(), key=lambda kv: -kv[1]):
        print(f"  {old or '-':>14} -> {nw:<14} {n}")
    if not args.dry_run:
        with con:
            con.executemany("UPDATE files SET category=?, category_score=? WHERE id=?",
                            [(c, s, r["id"]) for r, (c, s) in zip(rows, new)])
            set_meta(con, "categories", categories_fingerprint(cats))
    return 0


def cmd_categories(args):
    p = categories_file()
    if args.init:
        if p.exists():
            die(f"{p} already exists")
        if args.dry_run:
            print(f"[dry-run] would write default categories to {p}")
            return 0
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(DEFAULT_CATEGORIES, indent=2) + "\n")
        print(f"wrote {p}; edit it, then run `{PROG} recategorize`")
        return 0
    src = str(p) if p.exists() else "built-in defaults"
    print(f"categories ({src}):")
    for name, prompt in load_categories().items():
        print(f"  {name:<14} {prompt}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return n


def json_object(value: str) -> dict:
    try:
        data = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"invalid JSON: {e}") from None
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return data


def default_jobs() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def build_parser():
    from shotsearch import __version__
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--db", type=Path, default=default_db(),
                    help="index database (default: %(default)s; env SHOTSEARCH_DB)")
    # --db is also accepted after the subcommand; SUPPRESS keeps an absent one
    # from overwriting the value parsed before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=argparse.SUPPRESS,
                        help="index database (may also be given before the command)")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=functools.partial(
        argparse.ArgumentParser, parents=[common]))

    p = sub.add_parser("index", help="add/update images (also handles moves, duplicates, deletions)")
    p.add_argument("paths", nargs="+", help="directories or image files")
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would change; write nothing")
    p.add_argument("-v", "--verbose", action="store_true", help="with --dry-run, list every file")
    p.add_argument("--keep-missing", action="store_true", help="don't drop index entries for deleted files")
    p.add_argument("--retry-errors", action="store_true", help="re-analyse images that failed before")
    p.add_argument("--force", action="store_true",
                   help="re-analyse every image under the paths (e.g. after indexing with --no-ocr)")
    p.add_argument("--no-ocr", action="store_true", help="skip OCR (embeddings/categories only)")
    p.add_argument("--ocr-params", metavar="JSON", type=json_object,
                   help='extra RapidOCR params, e.g. \'{"Global.max_side_len": 4000}\'')
    p.add_argument("--model", default=None, help=f"embedding model (default: {DEFAULT_MODEL})")
    p.add_argument("--device", default="auto", help="torch device: auto, cpu, cuda (default: auto)")
    p.add_argument("--batch-size", type=positive_int, default=16, help="images per embedding batch")
    p.add_argument("-j", "--jobs", type=positive_int, default=default_jobs(),
                   help="images loaded and OCR'd in parallel (default: %(default)s)")
    p.set_defaults(func=cmd_index)

    for name, func, hlp in (("search", cmd_search, "search by text in the image and/or description"),
                            ("pick", cmd_pick, "search, then choose results in fzf with previews")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("query", nargs="*")
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("-t", "--text", action="store_true", help="OCR text only (fast, no model load)")
        mode.add_argument("-s", "--semantic", action="store_true", help="description/embedding only")
        p.add_argument("-c", "--category", help="only this category")
        p.add_argument("-k", "--limit", type=positive_int, default=20)
        p.add_argument("--min-sim", type=float, metavar="X",
                       help="drop embedding matches with cosine similarity below X "
                            "(see \"similarity\" in --json output to pick a value)")
        p.add_argument("--device", default="auto")
        if name == "search":
            out = p.add_mutually_exclusive_group()
            out.add_argument("--paths", action="store_true", help="print paths only")
            out.add_argument("--json", action="store_true")
        p.set_defaults(func=func)

    p = sub.add_parser("show", help="show what is stored for an image")
    p.add_argument("path")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("stats", help="index summary")
    p.add_argument("--errors", action="store_true", help="list images that failed")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("recategorize", help="re-run categories from stored embeddings (fast)")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_recategorize)

    p = sub.add_parser("categories", help="list categories, or --init a categories.json to edit")
    p.add_argument("--init", action="store_true")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.set_defaults(func=cmd_categories)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    try:
        return args.func(args)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except BrokenPipeError:  # e.g. `shotsearch search --paths x | head -1`
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 141


if __name__ == "__main__":
    sys.exit(main())
