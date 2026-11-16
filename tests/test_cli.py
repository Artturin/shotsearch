"""Tests for the parts that need no models: planning, the database, search plumbing, argument parsing."""
import argparse
import os
import time

import numpy as np
import pytest
from PIL import Image

from shotsearch import cli

EXTS = cli.IMAGE_EXTS


@pytest.fixture
def con(tmp_path):
    con = cli.connect(tmp_path / "index.db")
    yield con
    con.close()


def write(path, content: bytes = b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def add_row(con, path, *, ocr_text="", category="screenshot", error=None):
    """Insert an index row matching the file on disk, as a finished `index` run would."""
    st = path.stat()
    with con:
        con.execute(cli.UPSERT, {
            "path": str(path), "size": st.st_size, "mtime": st.st_mtime, "hash": cli.sha256_file(path),
            "width": 1, "height": 1, "ocr_text": ocr_text, "ocr_conf": None, "category": category,
            "category_score": 0.9, "embedding": None, "error": error, "indexed_at": time.time()})


def plan_for(con, *roots, **kw):
    return cli.make_plan(con, list(roots), EXTS, kw.pop("retry_errors", False), **kw)


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #

def test_default_db_matches_readme(monkeypatch, tmp_path):
    monkeypatch.delenv("SHOTSEARCH_DB", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert cli.default_db() == tmp_path / "shotsearch" / "index.db"


def test_readonly_connect_with_uri_characters_in_path(tmp_path):
    db = tmp_path / "a#b?c%20d" / "index.db"
    cli.connect(db).close()
    con = cli.connect(db, readonly=True)
    assert con.execute("SELECT count(*) FROM files").fetchone()[0] == 0
    con.close()
    assert not (tmp_path / "a").exists()  # the '#' used to truncate the path and create this


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #

def test_iter_images_yields_each_file_once_for_overlapping_roots(tmp_path):
    a = write(tmp_path / "a.png")
    b = write(tmp_path / "sub" / "b.png")
    write(tmp_path / "notes.txt")
    write(tmp_path / ".hidden" / "c.png")
    found = list(cli.iter_images([tmp_path, tmp_path / "sub", tmp_path, b], EXTS))
    assert found == [a, b]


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
    assert [p for _, p in plan_for(con, tmp_path / "one").missing] == [str(a)]


def test_plan_retry_errors_and_force(con, tmp_path):
    ok, bad = write(tmp_path / "ok.png", b"ok"), write(tmp_path / "bad.png", b"bad")
    add_row(con, ok)
    add_row(con, bad, error="boom")
    assert plan_for(con, tmp_path).unchanged == 2
    assert [it.path for it in plan_for(con, tmp_path, retry_errors=True).analyse] == [bad]
    forced = plan_for(con, tmp_path, force=True)
    assert sorted(it.path for it in forced.analyse) == [bad, ok]
    assert all(it.row_id is not None for it in forced.analyse)


def test_plan_force_does_not_reuse_stored_analysis(con, tmp_path):
    add_row(con, write(tmp_path / "a.png", b"same"))
    write(tmp_path / "b.png", b"same")
    forced = plan_for(con, tmp_path, force=True)
    assert len(forced.analyse) == 2 and not forced.copies


# --------------------------------------------------------------------------- #
# categories
# --------------------------------------------------------------------------- #

def test_classify_scores_are_softmax_over_categories():
    img = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    cats = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    (c0, s0), (c1, _), (c2, s2) = cli.classify(img, cats, ["x", "y"], scale=10.0)
    assert (c0, c1, c2) == ("x", "y", "y")
    assert s0 == pytest.approx(1 / (1 + np.exp(-10.0)))
    assert s2 == pytest.approx(1 / (1 + np.exp(-2.0)))  # logits 6 vs 8
    assert s2 < s0


def test_categories_stale(con, tmp_path):
    cats = {"a": "prompt a", "b": "prompt b"}
    assert not cli.categories_stale(con, cats)  # nothing labelled yet
    add_row(con, write(tmp_path / "a.png"))
    assert cli.categories_stale(con, cats)  # labelled, but never recorded with what
    cli.set_meta(con, "categories", cli.categories_fingerprint(cats))
    assert not cli.categories_stale(con, cats)
    assert not cli.categories_stale(con, dict(reversed(cats.items())))  # order doesn't matter
    assert cli.categories_stale(con, {**cats, "b": "another prompt"})


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #

def search_args(*query, **kw):
    base = {"query": list(query), "text": True, "semantic": False, "category": None, "limit": 20,
            "device": "cpu", "min_sim": None}
    return argparse.Namespace(**{**base, **kw})


def test_fts_expr_quotes_terms_and_drops_short_ones():
    assert cli.fts_expr('go build "x" failed') == '"build" """x""" "failed"'
    assert cli.fts_expr("a of") == ""


def test_text_search_limit_above_pool(con, tmp_path):
    n = cli.SEARCH_POOL + 7
    for i in range(n):
        add_row(con, write(tmp_path / f"{i:03}.png", str(i).encode()), ocr_text=f"hello world {i}")
    assert len(cli.run_search(con, search_args("hello", limit=200))) == n
    assert len(cli.run_search(con, search_args("hello", limit=5))) == 5


def test_text_search_matches_substrings_case_insensitively(con, tmp_path):
    add_row(con, write(tmp_path / "a.png", b"a"), ocr_text="error: NixOS-unstable build failed")
    add_row(con, write(tmp_path / "b.png", b"b"), ocr_text="nothing relevant")
    hits = cli.run_search(con, search_args("nixos", "unstab"))
    assert [h["path"] for h in hits] == [str(tmp_path / "a.png")]
    assert hits[0]["similarity"] is None


def test_unknown_category_is_an_error(con, tmp_path, capsys):
    add_row(con, write(tmp_path / "a.png"), category="meme")
    assert len(cli.run_search(con, search_args(category="meme"))) == 1
    with pytest.raises(SystemExit):
        cli.run_search(con, search_args(category="memes"))
    assert "the index has: meme" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# images
# --------------------------------------------------------------------------- #

def test_load_image_flattens_transparency_onto_white(tmp_path):
    im = Image.new("RGBA", (4, 4), (0, 0, 0, 0))  # transparent "black"
    im.putpixel((0, 0), (0, 0, 0, 255))          # one opaque black pixel (the "text")
    im.save(tmp_path / "t.png")
    out = cli.load_image(tmp_path / "t.png")
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((3, 3)) == (255, 255, 255)


def test_load_image_opaque_is_untouched(tmp_path):
    Image.new("RGB", (2, 2), (10, 20, 30)).save(tmp_path / "o.png")
    assert cli.load_image(tmp_path / "o.png").getpixel((1, 1)) == (10, 20, 30)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def test_db_option_before_or_after_subcommand(monkeypatch, tmp_path):
    monkeypatch.setenv("SHOTSEARCH_DB", str(tmp_path / "env.db"))
    parse = cli.build_parser().parse_args
    assert parse(["stats"]).db == tmp_path / "env.db"
    assert parse(["--db", "/x/before.db", "stats"]).db.name == "before.db"
    assert parse(["stats", "--db", "/x/after.db"]).db.name == "after.db"


@pytest.mark.parametrize("argv", [
    ["index", "--batch-size", "0", "."],
    ["index", "--jobs", "0", "."],
    ["index", "--ocr-params", "{bad", "."],
    ["index", "--ocr-params", "[1]", "."],
    ["search", "-k", "0", "x"],
])
def test_bad_arguments_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(argv)
    assert e.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_ocr_params_parsed_to_dict():
    args = cli.build_parser().parse_args(["index", "--ocr-params", '{"Global.max_side_len": 4000}', "."])
    assert args.ocr_params == {"Global.max_side_len": 4000}


def test_end_to_end_text_only(monkeypatch, tmp_path, capsys):
    """index bookkeeping + search + show through main(), with no model involved."""
    db = tmp_path / "index.db"
    con = cli.connect(db)
    pic = write(tmp_path / "pics" / "a.png", b"a")
    add_row(con, pic, ocr_text="cargo build failed")
    con.close()
    assert cli.main(["--db", str(db), "search", "-t", "--paths", "cargo"]) == 0
    assert capsys.readouterr().out.strip() == str(pic)
    assert cli.main(["search", "-t", "nomatchhere", "--db", str(db)]) == 1
    pic.rename(pic.with_name("b.png"))
    assert cli.main(["--db", str(db), "index", str(pic.parent)]) == 0  # a move: no analysis needed
    assert cli.main(["--db", str(db), "search", "-t", "--paths", "cargo"]) == 0
    assert capsys.readouterr().out.strip().endswith("b.png")
