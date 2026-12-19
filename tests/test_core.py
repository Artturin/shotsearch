"""The core through its public API (`ShotSearch`), with stub models."""
import ast
import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import CATEGORIES, make_image, posix_only, symlink_or_skip
from PIL import Image

import shotsearch.core
from shotsearch.core import (
    DEFAULT_CATEGORIES,
    CancelToken,
    CategoriesError,
    CategoriesExistError,
    EmptyQueryError,
    IndexOptions,
    ModelManager,
    ModelMismatchError,
    ModelState,
    NoEmbeddingsError,
    NotIndexedError,
    PathNotFoundError,
    SearchMode,
    SearchQuery,
    Stage,
    UnknownCategoryError,
    load_image,
    load_thumbnail,
)
from shotsearch.core.categories import categories_fingerprint, categories_stale
from shotsearch.core.db import connect, set_meta
from shotsearch.core.models import classify


def opts(*paths, jobs=2, **kw):
    return IndexOptions(paths=list(paths), jobs=jobs, **kw)


def dump(db_path):
    """Everything in the index, for before/after comparisons."""
    con = sqlite3.connect(db_path)
    try:
        return (con.execute("SELECT * FROM files ORDER BY path").fetchall(),
                con.execute("SELECT * FROM meta ORDER BY key").fetchall())
    finally:
        con.close()


def names(results):
    return [Path(r.path).name for r in results]


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #

def test_index_analyses_and_labels_every_image(app, pics, stubs):
    events = []
    report = app.index(opts(pics), progress=events.append)
    assert (report.analysed, report.errors, report.cancelled, report.dry_run) == (5, 0, False, False)
    assert len(report.plan.analyse) == 5 and report.plan.model == "google/siglip2-large-patch16-256"

    st = app.stats()
    assert (st.total, st.with_text, st.errors) == (5, 5, 0)
    assert {c.name: c.count for c in st.categories} == {"reddish": 3, "greenish": 1, "bluish": 1}
    rec = app.get_image(pics / "green.png")
    assert (rec.category, rec.ocr_text, rec.width, rec.height) == ("greenish", "green picture", 8, 8)
    assert rec.category_score > 0.99

    stages = [e.stage for e in events]
    assert stages[0] is Stage.MODELS
    analyse = [e for e in events if e.stage is Stage.ANALYSE]
    assert [e.current for e in analyse] == [0, 1, 2, 3, 4, 5]
    assert all(e.total == 5 for e in analyse)
    assert {Path(e.path).name for e in analyse[1:]} == {p.name for p in pics.rglob("*.png")}
    assert stubs.embedder_loads == 1


def test_second_run_is_a_no_op(app, pics, stubs):
    app.index(opts(pics))
    before, calls = dump(app.db_path), stubs.ocr.calls
    report = app.index(opts(pics))
    assert report.plan.unchanged == 5 and not report.plan.has_changes and report.analysed == 0
    assert dump(app.db_path) == before and stubs.ocr.calls == calls


def test_moved_file_keeps_its_analysis(app, pics, stubs):
    app.index(opts(pics))
    old = app.get_image(pics / "blue.png")
    (pics / "blue.png").rename(pics / "sub" / "moved.png")
    calls = stubs.ocr.calls
    report = app.index(opts(pics))
    assert len(report.plan.moved) == 1 and report.analysed == 0 and stubs.ocr.calls == calls
    new = app.get_image(pics / "sub" / "moved.png")
    assert (new.id, new.hash, new.ocr_text, new.category) == (old.id, old.hash, old.ocr_text, old.category)
    with pytest.raises(NotIndexedError):
        app.get_image(pics / "blue.png")
    assert app.stats().total == 5


def test_retry_errors_retries_a_failed_image_that_has_moved(app, pics, monkeypatch):
    from shotsearch.core import indexer
    original = indexer.load_image

    def flaky(path):
        if path.name == "green.png":
            raise OSError("Host is down")
        return original(path)
    monkeypatch.setattr(indexer, "load_image", flaky)
    app.index(opts(pics))
    old = app.get_image(pics / "green.png")
    assert old.error == "OSError: Host is down"
    monkeypatch.setattr(indexer, "load_image", original)  # readable again, and moved meanwhile
    (pics / "green.png").rename(pics / "sub" / "moved.png")

    report = app.index(opts(pics, retry_errors=True))
    assert len(report.plan.moved) == 1 and (report.analysed, report.errors) == (1, 0)
    new = app.get_image(pics / "sub" / "moved.png")
    assert (new.id, new.error, new.category) == (old.id, None, "greenish")
    assert app.stats().total == 5


def test_duplicates_copy_the_analysis(app, pics, stubs):
    # a duplicate of a file that is new in the same run, and later one of an indexed file
    (pics / "red1-copy.png").write_bytes((pics / "red1.png").read_bytes())
    report = app.index(opts(pics))
    assert len(report.plan.analyse) == 5 and len(report.plan.copies_after) == 1
    assert stubs.ocr.calls == 5

    (pics / "green-copy.png").write_bytes((pics / "green.png").read_bytes())
    report = app.index(opts(pics))
    assert len(report.plan.copies) == 1 and report.analysed == 0 and stubs.ocr.calls == 5
    for copy, original in (("red1-copy.png", "red1.png"), ("green-copy.png", "green.png")):
        a, b = app.get_image(pics / copy), app.get_image(pics / original)
        assert (a.hash, a.ocr_text, a.category, a.category_score) == (b.hash, b.ocr_text, b.category, b.category_score)
        assert a.id != b.id
    assert app.stats().total == 7
    assert "green-copy.png" in names(app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=2)))


def test_deleted_files_are_pruned_unless_kept(app, pics):
    app.index(opts(pics))
    (pics / "green.png").unlink()
    report = app.index(opts(pics, keep_missing=True))
    assert [Path(p).name for _, p in report.plan.missing] == ["green.png"]
    assert app.stats().total == 5
    app.index(opts(pics))
    assert app.stats().total == 4
    assert app.search(SearchQuery("green picture", SearchMode.TEXT)) == []  # gone from the text index too


def test_changed_content_is_reanalysed_in_place(app, pics):
    app.index(opts(pics))
    old = app.get_image(pics / "blue.png")
    make_image(pics / "blue.png", "green", (12, 12))
    report = app.index(opts(pics))
    assert report.analysed == 1
    new = app.get_image(pics / "blue.png")
    assert (new.id, new.category, new.ocr_text, new.width) == (old.id, "greenish", "green picture", 12)


def test_unreadable_image_is_recorded_and_retried(app, pics):
    bad = pics / "broken.png"
    bad.write_bytes(b"not an image")
    report = app.index(opts(pics))
    assert (report.analysed, report.errors) == (6, 1)
    st = app.stats(with_errors=True)
    assert st.errors == 1 and st.error_files[0][0] == str(bad)
    assert app.index(opts(pics)).analysed == 0  # not retried by default
    make_image(bad, "red", (20, 20))
    time.sleep(0.01)
    assert app.index(opts(pics, retry_errors=True)).errors == 0
    assert app.stats().errors == 0


def test_stats_distinguishes_dash_category_from_uncategorised(app, tmp_path):
    app.categories_path.write_text(json.dumps({"-": "a red picture"}))
    folder = tmp_path / "dash_pics"
    make_image(folder / "good.png", "red")
    (folder / "bad.png").write_bytes(b"not an image")
    report = app.index(opts(folder))
    assert (report.analysed, report.errors) == (2, 1)
    by_name = {c.name: c.count for c in app.stats().categories}
    assert by_name == {"-": 1, None: 1}


@pytest.mark.parametrize("how", ["force", "redo_ocr"])
def test_a_failed_reanalysis_keeps_the_stored_analysis(app, pics, monkeypatch, how):
    # e.g. a network share that drops during `--redo-ocr`: the file is the same, it just can't be read now
    app.index(opts(pics))
    before = app.get_image(pics / "green.png")
    from shotsearch.core import indexer
    original = indexer.load_image

    def flaky(path):
        if path.name == "green.png":
            raise OSError("Host is down")
        return original(path)
    monkeypatch.setattr(indexer, "load_image", flaky)
    kw = {"force": True} if how == "force" else {"redo_ocr": True, "ocr_params": {"Global.max_side_len": 999}}
    report = app.index(opts(pics, **kw))
    after = app.get_image(pics / "green.png")
    assert (after.ocr_text, after.category, after.error) == (before.ocr_text, before.category, None)
    con = app.db.reader()
    assert con.execute("SELECT embedding IS NOT NULL FROM files WHERE path=?", (str(pics / "green.png"),)).fetchone()[0]
    assert (report.analysed, report.errors, report.kept) == (4, 0, 1)


def test_changed_content_that_cannot_be_read_is_recorded_as_an_error(app, pics, monkeypatch):
    app.index(opts(pics))
    make_image(pics / "green.png", "green", (12, 12))  # new content: the stored analysis no longer fits
    from shotsearch.core import indexer
    monkeypatch.setattr(indexer, "load_image", lambda path: (_ for _ in ()).throw(OSError("Host is down")))
    report = app.index(opts(pics))
    assert (report.errors, report.kept) == (1, 0)
    assert app.get_image(pics / "green.png").error == "OSError: Host is down"


@posix_only("Windows names are UTF-16: no name is undecodable")
def test_a_file_name_that_is_not_utf8_is_skipped_with_a_warning(app, pics):
    # Linux allows any bytes in a name; SQLite text must be UTF-8, so the path can't be stored.
    import os
    bad = Path(os.fsdecode(os.fsencode(pics) + b"/bad\xff.png"))
    make_image(bad, "red", (11, 11))
    report = app.index(opts(pics))
    assert (report.analysed, report.errors) == (5, 0)  # the other images are still indexed
    assert len(report.plan.warnings) == 1 and "bad\\xff.png" in report.plan.warnings[0]
    report.plan.warnings[0].encode()  # printable: no lone surrogates
    assert app.index(opts(pics)).analysed == 0


def test_no_ocr_then_force(app, pics, stubs):
    app.index(opts(pics, no_ocr=True))
    assert stubs.ocr.calls == 0 and app.stats().with_text == 0
    report = app.index(opts(pics, force=True))
    assert report.analysed == 5 and app.stats().with_text == 5


def test_index_errors(app, pics, tmp_path):
    with pytest.raises(PathNotFoundError) as e:
        app.index(opts(tmp_path / "nope"))
    assert e.value.path == str(tmp_path / "nope")
    app.index(opts(pics))
    with pytest.raises(ModelMismatchError) as e:
        app.index(opts(pics, model="other/model"), dry_run=True)
    assert (e.value.stored, e.value.requested) == ("google/siglip2-large-patch16-256", "other/model")


# --------------------------------------------------------------------------- #
# dry runs
# --------------------------------------------------------------------------- #

def test_index_dry_run_on_a_new_index_creates_nothing(app, pics, stubs):
    report = app.index(opts(pics), dry_run=True)
    assert report.dry_run and len(report.plan.analyse) == 5 and report.analysed == 0
    assert not app.db_path.exists() and not app.db_path.parent.exists()
    assert stubs.embedder_loads == 0 and stubs.ocr.calls == 0


def test_index_dry_run_leaves_an_existing_index_alone(app, pics, stubs):
    app.index(opts(pics))
    (pics / "blue.png").rename(pics / "moved.png")
    (pics / "green.png").unlink()
    make_image(pics / "new.png", "blue", (30, 30))
    before, calls = dump(app.db_path), stubs.ocr.calls
    report = app.index(opts(pics), dry_run=True)
    plan = report.plan
    assert (len(plan.moved), len(plan.missing), len(plan.analyse), plan.unchanged) == (1, 1, 1, 3)
    assert dump(app.db_path) == before and stubs.ocr.calls == calls


def test_prune(app, pics, tmp_path):
    other = tmp_path / "other"
    make_image(other / "x.png", "blue", (40, 40))
    app.index(opts(pics, other))
    (pics / "green.png").unlink()
    (other / "x.png").unlink()
    other.rmdir()  # removed on purpose (an emptied folder that still exists is kept: see below)
    before = dump(app.db_path)

    plan = app.prune(dry_run=True)
    assert plan.dry_run and sorted(Path(p).name for _, p in plan.missing) == ["green.png", "x.png"]
    assert dump(app.db_path) == before

    assert [Path(p).name for _, p in app.prune([other]).missing] == ["x.png"]  # only under that folder
    assert app.stats().total == 5
    assert [Path(p).name for _, p in app.prune().missing] == ["green.png"]
    assert app.stats().total == 4 and app.prune().missing == []


def test_prune_under_the_root_of_a_drive(app, pics):
    """A filesystem root ("/", "C:\\") already ends in a separator: entries below it are under it."""
    app.index(opts(pics))
    (pics / "green.png").unlink()
    root = Path(pics.anchor)
    assert [Path(p).name for _, p in app.prune([root], dry_run=True).missing] == ["green.png"]


def test_symlinked_files_can_be_looked_up(app, pics, tmp_path, monkeypatch):
    """The index keeps a symlinked file under the link's path; looking it up must not resolve it away."""
    from shotsearch.common.overview import lookup
    real = make_image(tmp_path / "elsewhere" / "real.png", "blue", (50, 50))
    symlink_or_skip(pics / "link.png", real)
    app.index(opts(pics))
    link = str(pics / "link.png")
    assert link in [r.path for r in app.search(SearchQuery("blue", SearchMode.SEMANTIC, limit=10))]
    record = lookup(app, link)  # what the GUI and TUI use
    assert app.get_image(link).path == link and record is not None and record.width == 50
    monkeypatch.chdir(pics)
    assert app.get_image("link.png").path == link  # relative, as typed on the command line
    assert app.get_image(pics / "green.png").path == str(pics / "green.png")
    symlink_or_skip(tmp_path / "alias.png", pics / "green.png")  # a link to a file indexed under its real name
    assert app.get_image(tmp_path / "alias.png").path == str(pics / "green.png")
    with pytest.raises(NotIndexedError):
        app.get_image(real)  # the link's target was never indexed itself


# --------------------------------------------------------------------------- #
# folders that look unavailable (unmounted drive, sync not done yet)
# --------------------------------------------------------------------------- #

@pytest.fixture
def drive(tmp_path):
    """A "drive" mounted at mnt/usb holding nine pictures; `unmount()` leaves the mount point empty."""
    import shutil
    mount = tmp_path / "mnt" / "usb"
    for i in range(9):
        make_image(mount / "pics" / f"{i}.png", "red", (4 + i, 4))
    make_image(mount / "pics" / "sub" / "s.png", "blue", (30, 30))

    class Drive:
        root = mount

        @staticmethod
        def unmount():
            shutil.rmtree(mount)
            mount.mkdir()
    return Drive


def test_entries_of_an_unmounted_drive_are_kept(app, drive):
    app.index(opts(drive.root))
    assert app.stats().total == 10
    drive.unmount()
    before = dump(app.db_path)

    report = app.index(opts(drive.root))
    plan = report.plan
    assert plan.missing == [] and plan.analyse == []
    assert [(h.folder, len(h.entries)) for h in plan.held_back] == [(str(drive.root), 10)]
    assert dump(app.db_path) == before  # nothing deleted, nothing re-pointed

    report = app.index(opts(drive.root, remove_unreachable=True))  # if they really are gone
    assert len(report.plan.missing) == 10 and report.plan.held_back == []
    assert app.stats().total == 0


def test_hidden_files_do_not_make_a_folder_available(app, drive):
    app.index(opts(drive.root))
    drive.unmount()
    (drive.root / ".stfolder").mkdir()  # e.g. Syncthing's marker, before the files have synced
    assert len(app.index(opts(drive.root), dry_run=True).plan.held_back) == 1


def test_files_deleted_on_purpose_are_still_removed(app, drive):
    import shutil
    app.index(opts(drive.root))
    shutil.rmtree(drive.root / "pics" / "sub")  # a folder deleted: its parent still has pictures
    (drive.root / "pics" / "0.png").unlink()    # a file deleted from a folder that has others
    plan = app.index(opts(drive.root)).plan
    assert sorted(Path(p).name for _, p in plan.missing) == ["0.png", "s.png"] and plan.held_back == []
    assert app.stats().total == 8


def test_a_moved_file_is_still_recognised_next_to_an_unavailable_folder(app, drive, tmp_path):
    app.index(opts(drive.root, tmp_path / "mnt"))
    moved = tmp_path / "mnt" / "moved.png"
    (drive.root / "pics" / "sub" / "s.png").rename(moved)  # moved off the drive
    drive.unmount()
    plan = app.index(opts(drive.root, tmp_path / "mnt")).plan
    assert len(plan.held_back[0].entries) == 9   # the drive's other files are kept
    assert [it.path for _, _, it in plan.moved] == [moved] and plan.missing == []


def test_prune_keeps_entries_of_an_unavailable_folder(app, drive, pics):
    app.index(opts(drive.root, pics))
    drive.unmount()
    (pics / "green.png").unlink()
    plan = app.prune(dry_run=True)
    assert [Path(p).name for _, p in plan.missing] == ["green.png"]
    assert [(h.folder, len(h.entries)) for h in plan.held_back] == [(str(drive.root), 10)]
    app.prune()
    assert app.stats().total == 14
    assert len(app.prune(remove_unreachable=True).missing) == 10 and app.stats().total == 4


def test_recategorize_dry_run_then_apply(app, pics):
    app.index(opts(pics))
    assert not app.categories_stale()
    swapped = {"warm": "a red picture", "cold": "a blue picture", "greenish": "a green picture"}
    before = dump(app.db_path)

    plan = app.recategorize(dry_run=True, categories=swapped)
    assert plan.dry_run and (plan.total, plan.changed) == (5, 4)
    assert [(c.old, c.new, c.count) for c in plan.changes] == [("reddish", "warm", 3), ("bluish", "cold", 1)]
    assert dump(app.db_path) == before

    diff = app.write_categories(swapped)
    assert app.categories_stale()  # the file changed, the labels have not yet
    assert set(diff.added) == {"warm", "cold"} and set(diff.removed) == {"reddish", "bluish"}
    events = []
    plan = app.recategorize(progress=events.append)
    assert not plan.dry_run and plan.changed == 4
    assert {c.name: c.count for c in app.stats().categories} == {"warm": 3, "cold": 1, "greenish": 1}
    assert not app.categories_stale()
    assert app.recategorize(dry_run=True).changed == 0
    assert [e.stage for e in events] == [Stage.MODELS, Stage.RECATEGORIZE, Stage.RECATEGORIZE]


def test_recategorize_needs_embeddings_and_honours_cancel(app, pics):
    with pytest.raises(NoEmbeddingsError):
        app.recategorize(dry_run=True)
    app.index(opts(pics))
    before = dump(app.db_path)
    token = CancelToken()
    token.cancel()
    plan = app.recategorize(categories={"x": "a red picture", "y": "a green picture"}, cancel=token)
    assert plan.cancelled and plan.changed == 5
    assert dump(app.db_path) == before


def _while_labelling(monkeypatch, embedder, action):
    """Run `action` once, as another process would, while recategorize embeds the category prompts."""
    original = embedder.texts

    def texts(texts):
        monkeypatch.setattr(embedder, "texts", original)
        action()
        return original(texts)
    monkeypatch.setattr(embedder, "texts", texts)


def test_recategorize_labels_the_embeddings_it_stores_the_labels_with(app, pics, stubs, monkeypatch):
    app.index(opts(pics))
    blue = app.get_image(pics / "blue.png")

    def reanalyse_red1_as_blue():  # another process: red1.png was replaced by a blue image
        other = sqlite3.connect(app.db_path)
        with other:
            other.execute("UPDATE files SET embedding = (SELECT embedding FROM files WHERE id=?), "
                          "category = 'bluish' WHERE path=?", (blue.id, str(pics / "red1.png")))
        other.close()
    _while_labelling(monkeypatch, stubs.embedder, reanalyse_red1_as_blue)
    app.recategorize()
    assert app.get_image(pics / "red1.png").category == "bluish"


def test_recategorize_follows_a_reembed_that_switched_the_index_meanwhile(app, pics, stubs, monkeypatch):
    app.index(opts(pics))
    other = app.on_index(app.db_path)  # another writer on the same index
    _while_labelling(monkeypatch, stubs.embedder, lambda: other.reembed("stub/model-v2"))
    plan = app.recategorize(categories={"warm": "a red picture", "rest": "a green or blue picture"})
    other.close()
    assert plan.total == 5 and app.stats().model == "stub/model-v2"
    assert {c.name: c.count for c in app.stats().categories} == {"warm": 3, "rest": 2}


def test_write_categories_dry_run_and_init(app, tmp_path):
    path = app.categories_path
    original = path.read_text()
    new = {**CATEGORIES, "bluish": "a very blue picture", "extra": "something else"}
    del new["reddish"]
    diff = app.write_categories(new, dry_run=True)
    assert diff.dry_run and diff.existed and diff.has_changes
    assert diff.added == {"extra": "something else"}
    assert diff.removed == {"reddish": "a red picture"}
    assert diff.changed == {"bluish": ("a blue picture", "a very blue picture")}
    assert path.read_text() == original

    app.write_categories(new)
    assert app.categories() == new and json.loads(path.read_text()) == new
    assert not app.write_categories(new, dry_run=True).has_changes

    with pytest.raises(CategoriesExistError):
        app.init_categories()
    path.unlink()
    assert app.categories() == DEFAULT_CATEGORIES  # no file: the built-in defaults
    assert not app.init_categories(dry_run=True).existed and not path.exists()
    app.init_categories()
    assert json.loads(path.read_text()) == DEFAULT_CATEGORIES


@pytest.mark.parametrize("content", [
    "{broken", "[]", "{}", '{"a": ""}', '{"a": 1}', '{"": "a cat"}', '{"   ": "a cat"}',
])
def test_invalid_categories_file(app, content):
    app.categories_path.write_text(content)
    with pytest.raises(CategoriesError) as e:
        app.categories()
    assert str(app.categories_path) in str(e.value)


def test_invalid_categories_are_not_written(app):
    original = app.categories_path.read_text()
    with pytest.raises(CategoriesError):
        app.write_categories({"a": "  "})
    with pytest.raises(CategoriesError):
        app.recategorize(dry_run=True, categories={})  # before anything else is looked at
    assert app.categories_path.read_text() == original


# --------------------------------------------------------------------------- #
# cancellation
# --------------------------------------------------------------------------- #

def test_cancelled_index_keeps_committed_batches(app, pics):
    token = CancelToken()

    def progress(event):
        if event.stage is Stage.ANALYSE and event.current == 3:  # during the second batch of two
            token.cancel()

    report = app.index(opts(pics, batch_size=2, jobs=1), progress=progress, cancel=token)
    assert report.cancelled and report.analysed == 2
    assert app.stats().total == 2  # the first batch was committed; the interrupted one was not
    assert app.stats().model  # and the index is usable: it knows its model

    report = app.index(opts(pics, batch_size=2, jobs=1))  # picks up where it stopped
    assert not report.cancelled and report.plan.unchanged == 2 and report.analysed == 3
    assert app.stats().total == 5


def test_cancel_before_analysis_still_does_the_bookkeeping(app, pics, stubs):
    app.index(opts(pics))
    (pics / "blue.png").rename(pics / "moved.png")
    make_image(pics / "new.png", "blue", (30, 30))
    token = CancelToken()
    calls = stubs.ocr.calls

    def progress(event):  # set while the plan is applied, before any image is analysed
        token.cancel()

    report = app.apply_index(app.plan_index(opts(pics), dry_run=False), opts(pics), progress=progress, cancel=token)
    assert report.cancelled and report.analysed == 0 and stubs.ocr.calls == calls
    assert app.get_image(pics / "moved.png")
    with pytest.raises(NotIndexedError):
        app.get_image(pics / "new.png")


def test_cancel_while_scanning(app, pics):
    token = CancelToken()
    token.cancel()
    report = app.index(opts(pics), cancel=token)
    assert report.cancelled and report.plan is None and app.stats().total == 0


def test_cancelled_index_does_not_copy_from_uncommitted_reanalysis(app, tmp_path):
    """A duplicate of a file being re-analysed (modified or --redo-ocr) must not copy the source's
    old row if the run is cancelled before the source's batch commits."""
    folder = tmp_path / "pics"
    first = make_image(folder / "0_first.png", "red", (8, 8))
    target = make_image(folder / "a.png", "red", (9, 9))
    app.index(opts(folder, jobs=1))

    # Overwrite both: 0_first.png -> blue (batch 1), a.png -> green (batch 2), plus duplicates of each.
    make_image(first, "blue", (10, 10))
    make_image(target, "green", (11, 11))
    first_copy = folder / "0_first_copy.png"
    target_copy = folder / "b.png"
    first_copy.write_bytes(first.read_bytes())
    target_copy.write_bytes(target.read_bytes())

    token = CancelToken()

    def cancel_on_second_batch(event):
        if event.stage is Stage.ANALYSE and event.current == 2:
            token.cancel()

    report = app.index(opts(folder, batch_size=1, jobs=1), progress=cancel_on_second_batch, cancel=token)
    assert report.cancelled and report.analysed == 1
    assert app.get_image(first_copy).category == "bluish"
    assert app.get_image(first_copy).hash == app.get_image(first).hash
    with pytest.raises(NotIndexedError):
        app.get_image(target_copy)


def test_cancelled_redo_ocr_does_not_copy_stale_ocr_to_new_duplicate(app, tmp_path):
    folder = tmp_path / "pics"
    first = make_image(folder / "0_first.png", "blue", (8, 8))
    target = make_image(folder / "a.png", "red", (9, 9))
    app.index(opts(folder, jobs=1))

    first_copy = folder / "0_first_copy.png"
    target_copy = folder / "b.png"
    first_copy.write_bytes(first.read_bytes())
    target_copy.write_bytes(target.read_bytes())

    token = CancelToken()

    def cancel_on_second_batch(event):
        if event.stage is Stage.ANALYSE and event.current == 2:
            token.cancel()

    new_ocr = {"Global.max_side_len": 999}
    report = app.index(opts(folder, redo_ocr=True, ocr_params=new_ocr, batch_size=1, jobs=1),
                       progress=cancel_on_second_batch, cancel=token)
    assert report.cancelled and report.analysed == 1
    assert app.get_image(first_copy).hash == app.get_image(first).hash
    with pytest.raises(NotIndexedError):
        app.get_image(target_copy)


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #

@pytest.fixture
def indexed(app, pics, stubs):
    stubs.ocr.texts[(9, 9)] = "Invoice total 42 EUR"     # red2.png
    stubs.ocr.texts[(8, 8)] = "nothing to see"           # red1, green, blue
    app.index(opts(pics))
    return app


def test_text_search(indexed, stubs):
    hits = indexed.search(SearchQuery("invoice", SearchMode.TEXT))
    assert names(hits) == ["red2.png"]
    assert hits[0].similarity is None and hits[0].score > 0
    assert hits[0].snippet_plain == "Invoice total 42 EUR"
    assert hits[0].snippet != hits[0].snippet_plain  # the match is marked
    assert names(indexed.search(SearchQuery("voic tota", SearchMode.TEXT))) == ["red2.png"]  # substrings
    assert indexed.search(SearchQuery("green", SearchMode.TEXT)) == []  # not in any OCR text
    assert stubs.embedder.text_calls == 1  # only the category prompts while indexing: no model for text search


def test_semantic_search(indexed):
    hits = indexed.search(SearchQuery("something green", SearchMode.SEMANTIC, limit=1))
    assert names(hits) == ["green.png"]
    assert hits[0].similarity == pytest.approx(1.0)
    assert set(names(indexed.search(SearchQuery("red", SearchMode.SEMANTIC, limit=3)))) == {
        "red1.png", "red2.png", "red3.png"}
    assert len(indexed.search(SearchQuery("qwerty", SearchMode.SEMANTIC))) == 5  # always a "closest" image
    assert indexed.search(SearchQuery("qwerty", SearchMode.SEMANTIC, min_sim=0.5)) == []
    assert names(indexed.search(SearchQuery("red", SearchMode.SEMANTIC, min_sim=0.5, limit=50))).count("green.png") == 0


def test_hybrid_search_fuses_both(indexed):
    # "red picture" is red3's OCR text, and all three red images match by embedding
    hits = indexed.search(SearchQuery("red picture"))
    assert names(hits)[0] == "red3.png"  # found by both retrievers
    assert set(names(hits)[:3]) == {"red1.png", "red2.png", "red3.png"}
    assert hits[0].score > hits[1].score
    assert hits[0].similarity == pytest.approx(1.0) and hits[0].snippet_plain == "red picture"
    assert len(indexed.search(SearchQuery("red picture", limit=2))) == 2


def test_hybrid_search_ignores_text_inside_a_word(app, tmp_path, stubs):
    """"red" inside "covered" is not a text match for a hybrid search: with the image's (weak)
    embedding match on top it would rank above the image that really shows red."""
    pics = tmp_path / "pics"
    make_image(pics / "red.png", "red", (10, 10))
    make_image(pics / "green.png", "green", (8, 8))
    make_image(pics / "blue.png", "blue", (9, 9))
    stubs.ocr.texts.update({(10, 10): "nothing to see", (8, 8): "covered in dust", (9, 9): "redo the build"})
    app.index(opts(pics))

    hits = {Path(r.path).name: r for r in app.search(SearchQuery("red"))}
    assert list(hits)[:2] == ["blue.png", "red.png"]  # a word that starts with "red" still counts
    assert hits["blue.png"].snippet != hits["blue.png"].snippet_plain  # its match is marked
    green = hits["green.png"]
    assert green.similarity == pytest.approx(0.0) and green.snippet == "covered in dust"  # found by its embedding only
    assert names(app.search(SearchQuery("red", SearchMode.TEXT))) != []  # text search still finds substrings


def test_category_filter_and_listing(indexed):
    assert set(indexed.indexed_categories()) == {"reddish", "greenish", "bluish"}
    listing = indexed.search(SearchQuery(category="reddish"))
    assert len(listing) == 3 and all(r.category == "reddish" and r.score == 0.0 for r in listing)
    assert names(indexed.search(SearchQuery("nothing", SearchMode.TEXT, category="greenish"))) == ["green.png"]
    assert names(indexed.search(SearchQuery("red", SearchMode.SEMANTIC, category="bluish"))) == ["blue.png"]
    with pytest.raises(UnknownCategoryError) as e:
        indexed.search(SearchQuery("x", category="memes"))
    assert e.value.known == ["bluish", "greenish", "reddish"]
    with pytest.raises(EmptyQueryError):
        indexed.search(SearchQuery("   "))


def test_search_on_an_empty_index(app):
    for mode in SearchMode:
        assert app.search(SearchQuery("anything", mode)) == []
    assert not app.db_path.exists()


def embedding_reads(app):
    """How often searches on this thread read the embeddings, from now on."""
    statements = []
    app.db.reader().set_trace_callback(statements.append)
    return lambda: sum(s.startswith("SELECT id, embedding") for s in statements)


def test_description_search_keeps_the_embeddings_until_the_index_changes(indexed, pics, stubs):
    """Reading every embedding for each search takes seconds for a large index: they are kept, and
    read again only after a change to the index's rows, embeddings or categories (by anyone)."""
    from shotsearch.core import ShotSearch

    def describe(text, category=None, limit=10):
        return names(indexed.search(SearchQuery(text, SearchMode.SEMANTIC, category=category, limit=limit)))

    reads = embedding_reads(indexed)
    first = describe("red")
    assert describe("red") == first and describe("something green")[0] == "green.png"
    assert describe("red", category="bluish") == ["blue.png"]  # filtered on the kept matrix
    assert reads() == 1

    (pics / "green.png").rename(pics / "moved.png")  # a move changes the path only: nothing to read again
    indexed.index(opts(pics))
    assert describe("something green")[0] == "moved.png" and reads() == 1

    make_image(pics / "new.png", "blue", (11, 11))
    indexed.index(opts(pics))
    assert "new.png" in describe("blue") and reads() == 2

    indexed.recategorize(categories={"warm": "a red picture", "greenish": "a green picture",
                                     "bluish": "a blue picture"})
    assert set(describe("red", category="warm")) == {"red1.png", "red2.png", "red3.png"} and reads() == 3

    indexed.reembed("stub/model-v2")  # other vectors, two dimensions longer
    assert describe("something green", limit=1) == ["moved.png"] and reads() == 4

    (pics / "new.png").unlink()
    indexed.prune()
    assert "new.png" not in describe("blue") and reads() == 5

    other = ShotSearch(indexed.db_path, models=stubs.manager(), categories_path=indexed.categories_path)
    make_image(pics / "other.png", "green", (12, 12))
    other.index(opts(pics))  # another instance (or process) writes to the same index
    other.close()
    assert "other.png" in describe("something green") and reads() == 6


def test_a_search_reads_the_model_and_the_embeddings_from_one_state_of_the_index(indexed, monkeypatch):
    """A re-embed's switch-over commits the new model and every new embedding at once. A search that
    read the model before it and the embeddings after it paired one model's query vector with the
    other model's vectors (here of another length: the product fails)."""
    from shotsearch.core import search as search_module

    load_vectors = search_module.load_vectors

    def switch_over_meanwhile(con, model):
        other = sqlite3.connect(indexed.db_path)
        with other:
            other.execute("UPDATE files SET embedding = zeroblob(40) WHERE embedding IS NOT NULL")  # 10 floats
            other.execute("UPDATE meta SET value = 'stub/model-v2' WHERE key = 'embed_model'")
        other.close()
        return load_vectors(con, model)

    monkeypatch.setattr(search_module, "load_vectors", switch_over_meanwhile)
    assert names(indexed.search(SearchQuery("something green", SearchMode.SEMANTIC, limit=1))) == ["green.png"]


def test_an_index_without_a_generation_is_read_for_every_search(indexed):
    """An index from an older version that is only read (never migrated) cannot tell whether it
    changed: its embeddings are read again for every search."""
    con = sqlite3.connect(indexed.db_path)
    with con:
        con.execute("DELETE FROM meta WHERE key = 'generation'")
    con.close()
    reads = embedding_reads(indexed)
    for _ in range(2):
        assert names(indexed.search(SearchQuery("something green", SearchMode.SEMANTIC, limit=1))) == ["green.png"]
    assert reads() == 2


def test_migration_adds_the_generation_and_its_triggers(indexed, pics):
    from shotsearch.core import ShotSearch
    from shotsearch.core.db import get_meta

    con = sqlite3.connect(indexed.db_path)
    with con:  # as made by a version before the generation existed
        for name, in con.execute("SELECT name FROM sqlite_master WHERE name LIKE 'files_generation_%'").fetchall():
            con.execute(f"DROP TRIGGER {name}")
        con.execute("DELETE FROM meta WHERE key = 'generation'")
    con.close()
    later = ShotSearch(indexed.db_path, models=indexed.models, categories_path=indexed.categories_path)
    try:
        assert get_meta(later.db.reader(), "generation") is None  # reading migrates nothing
        writer = later.db.writer()
        assert get_meta(writer, "generation") == "0"
        make_image(pics / "new.png", "blue", (11, 11))
        later.index(opts(pics))
        assert get_meta(later.db.reader(), "generation") == "1"  # one insert
    finally:
        later.close()


def test_concurrent_first_connect_does_not_fail_with_busy(tmp_path):
    """Two connections opening a brand-new DB simultaneously must not hit a deferred-transaction
    upgrade race (SQLITE_BUSY bypassing busy_timeout)."""
    expected = {
        "meta", "files", "reembed", "files_fts", "files_hash", "files_category",
        "files_ai", "files_ad", "files_au",
        "files_generation_ai", "files_generation_ad", "files_generation_au",
    }

    def run_once(db_path: Path, attempt: int):
        barrier = threading.Barrier(6)
        errors: list[Exception] = []
        conns: list[sqlite3.Connection] = []
        lock = threading.Lock()

        def worker():
            try:
                barrier.wait(timeout=5)
                con = connect(db_path)
                with lock:
                    conns.append(con)
            except (sqlite3.Error, threading.BrokenBarrierError) as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        try:
            assert not errors, f"attempt {attempt}: {errors!r}"
            assert len(conns) == 6
            objects = {r[0] for r in conns[0].execute("SELECT name FROM sqlite_master")}
            assert expected <= objects
        finally:
            for c in conns:
                c.close()

    for attempt in range(5):
        run_once(tmp_path / f"race_{attempt}.db", attempt)


def test_connect_existing_db_does_not_wait_on_active_writer(tmp_path, monkeypatch):
    from shotsearch.core import db as db_mod

    db_path = tmp_path / "live.db"
    connect(db_path).close()

    holder = sqlite3.connect(db_path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    monkeypatch.setattr(db_mod, "BUSY_TIMEOUT_MS", 100)
    try:
        con = connect(db_path)
        try:
            assert con.execute("SELECT 1").fetchone()[0] == 1
        finally:
            con.close()
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_connect_recreates_missing_schema_objects(tmp_path):
    db_path = tmp_path / "partial.db"
    con = connect(db_path)
    with con:
        con.execute("DROP TRIGGER files_generation_au")
    con.close()

    reopened = connect(db_path)
    try:
        names_ = {r[0] for r in reopened.execute("SELECT name FROM sqlite_master")}
        assert "files_generation_au" in names_
    finally:
        reopened.close()


def test_database_reader_does_not_hold_lock_during_connect(tmp_path, monkeypatch):
    from shotsearch.core import db as db_mod
    from shotsearch.core.db import Database

    db_path = tmp_path / "reader_lock.db"
    connect(db_path).close()
    db = Database(db_path)
    try:
        db.reader()  # cache this thread's connection
        entered = threading.Event()
        proceed = threading.Event()
        real_connect = db_mod.connect

        def slow_connect(path, readonly=False):
            entered.set()
            proceed.wait(timeout=5)
            return real_connect(path, readonly=readonly)

        monkeypatch.setattr(db_mod, "connect", slow_connect)
        t = threading.Thread(target=db.reader)
        t.start()
        assert entered.wait(timeout=5)
        try:
            # Another thread holding a cached reader must not block while t is inside connect()
            assert db._lock.acquire(blocking=False), "Database.reader() held _lock during connect()"
            db._lock.release()
        finally:
            proceed.set()
            t.join(timeout=5)
    finally:
        db.close_all()


def test_short_queries_match_percent_and_underscore_literally(app, tmp_path):
    """Queries whose words are all under 3 characters fall back to LIKE, where % and _ are wildcards."""
    con = app.db.writer()
    with con:
        con.executemany("INSERT INTO files(path, ocr_text) VALUES (?, ?)", [
            (str(tmp_path / "sale.png"), "50% off"), (str(tmp_path / "plain.png"), "5000 items"),
            (str(tmp_path / "snake.png"), "a_b"), (str(tmp_path / "other.png"), "axb"),
            (str(tmp_path / "slash.png"), "c\\d")])
    assert names(app.search(SearchQuery("0%", SearchMode.TEXT))) == ["sale.png"]
    assert names(app.search(SearchQuery("_b", SearchMode.TEXT))) == ["snake.png"]
    assert names(app.search(SearchQuery("\\", SearchMode.TEXT))) == ["slash.png"]  # the escape character itself


def test_text_search_lists_whole_words_first(app, tmp_path):
    """Whole words, then word starts, then the term inside a word; within each, the FTS ranking.
    bm25 alone would put the short text with three "red"s inside words first."""
    con = app.db.writer()
    with con:
        con.executemany("INSERT INTO files(path, ocr_text) VALUES (?, ?)", [
            (str(tmp_path / "inside.png"), "covered powdered tired"),
            (str(tmp_path / "start.png"), "redo the build once more, and then again"),
            (str(tmp_path / "word.png"), "a red alert was raised over the whole long day"),
            (str(tmp_path / "word2.png"), "Red."),
            (str(tmp_path / "mixed.png"), "red covered redo, written down in some longer text")])
    found = names(app.search(SearchQuery("red", SearchMode.TEXT)))
    assert set(found[:3]) == {"word.png", "word2.png", "mixed.png"} and found[3:] == ["start.png", "inside.png"]
    assert set(names(app.search(SearchQuery("red", SearchMode.TEXT, limit=2)))) <= set(found[:3])
    # a hit is as good as its worst term: "red" is inside a word in inside.png, "cove" starts one in mixed.png
    assert names(app.search(SearchQuery("red cove", SearchMode.TEXT))) == ["mixed.png", "inside.png"]
    assert names(app.search(SearchQuery("re", SearchMode.TEXT, limit=10)))[-1] == "inside.png"  # LIKE too


def test_whole_words_only(app, tmp_path):
    con = app.db.writer()
    with con:
        con.executemany("INSERT INTO files(path, ocr_text) VALUES (?, ?)", [
            (str(tmp_path / "word.png"), "a red alert"), (str(tmp_path / "start.png"), "redo it"),
            (str(tmp_path / "inside.png"), "covered")])
    for mode in (SearchMode.TEXT, SearchMode.HYBRID):  # no embeddings here: hybrid has only its text half
        assert names(app.search(SearchQuery("red", mode, whole_words=True))) == ["word.png"]
    assert names(app.search(SearchQuery("red", SearchMode.HYBRID))) == ["word.png", "start.png"]
    assert app.search(SearchQuery("re", SearchMode.TEXT, whole_words=True)) == []  # LIKE too
    assert names(app.search(SearchQuery("redo", SearchMode.TEXT, whole_words=True))) == ["start.png"]


@pytest.mark.parametrize(("texts", "terms", "expected"), [
    (["a cat sat"], ["cat"], "WORD"),
    (["Cat."], ["cat"], "WORD"),
    (["notification, then a catch"], ["cat"], "WORD_START"),  # the best place counts
    (["notification"], ["cat"], "INSIDE"),
    (["my_cat"], ["cat"], "INSIDE"),               # _ is part of a word
    (["flake.nix"], [".nix"], "WORD"),             # an end that is not a letter needs no boundary
    (["c++17"], ["c++"], "WORD"),
    (["abc++"], ["c++"], "INSIDE"),
    (["ÄPFEL kaufen"], ["äpfel"], "WORD"),
    (["notification", "Cat"], ["cat"], "WORD"),    # in either column: OCR text or description
    (["red redo"], ["red", "redo"], "WORD"),
    (["red covered"], ["red", "cove"], "WORD_START"),  # a hit is as good as its worst term
    (["exit 1"], ["exit", "0"], "NONE"),
    (["notification"], ["cat", "missing"], "NONE"),    # missing term beats an earlier INSIDE match
])
def test_rate_finds_word_boundaries(texts, terms, expected):
    from shotsearch.core.search import Match, rate
    assert rate(texts, terms) is Match[expected]


def test_mixed_short_tokens_filtered_in_text_and_whole_words_but_not_hybrid(app, tmp_path):
    """Short (<3-char) tokens cannot use the FTS5 trigram index, so TEXT mode and whole_words
    filter candidates on every query term; plain HYBRID keeps ignoring them for stopwords like 'a'."""
    con = app.db.writer()
    with con:
        con.executemany("INSERT INTO files(path, ocr_text) VALUES (?, ?)", [
            (str(tmp_path / "exit0.png"), "process finished with exit 0"),
            (str(tmp_path / "exit10.png"), "process finished with exit 10"),
            (str(tmp_path / "exit1.png"), "process finished with exit 1"),
            (str(tmp_path / "go_err.png"), "go error: unexpected EOF"),
            (str(tmp_path / "good_err.png"), "good error message"),
            (str(tmp_path / "cargo_err.png"), "cargo error: failed"),
            (str(tmp_path / "rust_err.png"), "rust error: failed"),
            (str(tmp_path / "a_cat.png"), "a cat sat"),
            (str(tmp_path / "the_cat.png"), "the cat sat"),
            (str(tmp_path / "cat_only.png"), "cat sleeping"),
        ])
    # TEXT mode requires short tokens too, ranked whole-word -> word-start -> inside
    assert names(app.search(SearchQuery("exit 0", SearchMode.TEXT))) == ["exit0.png", "exit10.png"]
    assert names(app.search(SearchQuery("exit 0", SearchMode.TEXT, whole_words=True))) == ["exit0.png"]
    assert names(app.search(SearchQuery("go error", SearchMode.TEXT))) == [
        "go_err.png", "good_err.png", "cargo_err.png"]
    assert names(app.search(SearchQuery("go error", SearchMode.TEXT, whole_words=True))) == ["go_err.png"]
    # Plain HYBRID stays tolerant of short stopwords like "a" (no embeddings here -> text hits only)
    assert set(names(app.search(SearchQuery("a cat", SearchMode.HYBRID)))) == {
        "a_cat.png", "the_cat.png", "cat_only.png"}
    # With whole_words=True, HYBRID also requires every query term as a whole word
    assert names(app.search(SearchQuery("a cat", SearchMode.HYBRID, whole_words=True))) == ["a_cat.png"]
    assert names(app.search(SearchQuery("exit 0", SearchMode.HYBRID, whole_words=True))) == ["exit0.png"]


def test_text_search_limit_above_pool(app, tmp_path):
    from shotsearch.core.config import SEARCH_POOL
    con = app.db.writer()
    n = SEARCH_POOL + 7
    with con:
        con.executemany("INSERT INTO files(path, ocr_text) VALUES (?, ?)",
                        [(str(tmp_path / f"{i:03}.png"), f"hello world {i}") for i in range(n)])
    assert len(app.search(SearchQuery("hello", SearchMode.TEXT, limit=200))) == n
    assert len(app.search(SearchQuery("hello", SearchMode.TEXT, limit=5))) == 5
    assert len(app.search(SearchQuery("he", SearchMode.TEXT, limit=5))) == 5  # too short for trigrams: LIKE


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #

def test_model_is_loaded_once_and_stays_loaded(indexed, stubs):
    for _ in range(3):
        indexed.search(SearchQuery("red", SearchMode.SEMANTIC))
    indexed.recategorize(dry_run=True)
    assert stubs.embedder_loads == 1
    assert indexed.models.status.state is ModelState.READY
    assert indexed.models.is_loaded("google/siglip2-large-patch16-256")


def test_concurrent_callers_share_one_load():
    loads, statuses = [], []

    def slow_factory(name, device):
        loads.append(name)
        time.sleep(0.05)
        return object()

    manager = ModelManager(embedder_factory=slow_factory)
    assert manager.status.state is ModelState.NOT_LOADED
    unsubscribe = manager.subscribe(statuses.append)
    got = []
    threads = [threading.Thread(target=lambda: got.append(manager.embedder("m"))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads == ["m"] and len(got) == 8 and all(g is got[0] for g in got)
    assert [s.state for s in statuses] == [ModelState.LOADING, ModelState.READY]
    assert statuses[0].model == "m"
    unsubscribe()
    manager.embedder("other")
    assert len(statuses) == 2  # no longer listening


def test_failed_load_is_reported_and_can_be_retried():
    attempts = []

    def flaky(name, device):
        attempts.append(name)
        if len(attempts) == 1:
            raise RuntimeError("no network")
        return object()

    manager = ModelManager(embedder_factory=flaky)
    with pytest.raises(RuntimeError):
        manager.embedder("m")
    assert manager.status.state is ModelState.FAILED and "no network" in manager.status.message
    manager.embedder("m")
    assert manager.status.state is ModelState.READY


def test_ocr_engines_are_reused_per_settings(stubs):
    built = []

    def make_ocr(params, threads=None):
        built.append((params, threads))
        return lambda image: None

    manager = ModelManager(ocr_factory=make_ocr)
    a = manager.ocr(None, threads=2)
    assert manager.ocr(None, threads=2) is a
    assert manager.ocr({"x": 1}, threads=2) is not a
    assert len(built) == 2


# --------------------------------------------------------------------------- #
# categories, images
# --------------------------------------------------------------------------- #

def test_classify_scores_are_softmax_over_categories():
    img = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    cats = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    (c0, s0), (c1, _), (c2, s2) = classify(img, cats, ["x", "y"], scale=10.0)
    assert (c0, c1, c2) == ("x", "y", "y")
    assert s0 == pytest.approx(1 / (1 + np.exp(-10.0)))
    assert s2 == pytest.approx(1 / (1 + np.exp(-2.0)))  # logits 6 vs 8
    assert s2 < s0


def test_categories_stale(tmp_path):
    con = connect(tmp_path / "index.db")
    cats = {"a": "prompt a", "b": "prompt b"}
    assert not categories_stale(con, cats)  # nothing labelled yet
    with con:
        con.execute("INSERT INTO files(path, category) VALUES ('/x.png', 'a')")
    assert categories_stale(con, cats)  # labelled, but never recorded with what
    set_meta(con, "categories", categories_fingerprint(cats))
    assert not categories_stale(con, cats)
    assert not categories_stale(con, dict(reversed(cats.items())))  # order doesn't matter
    assert categories_stale(con, {**cats, "b": "another prompt"})
    con.close()


def test_load_image_flattens_transparency_onto_white(tmp_path):
    im = Image.new("RGBA", (4, 4), (0, 0, 0, 0))  # transparent "black"
    im.putpixel((0, 0), (0, 0, 0, 255))          # one opaque black pixel (the "text")
    im.save(tmp_path / "t.png")
    out = load_image(tmp_path / "t.png")
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((3, 3)) == (255, 255, 255)


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")  # Pillow's, from inside Image.open
def test_images_over_the_pixel_limit_are_refused_before_decoding(tmp_path, monkeypatch, app):
    """Pillow only warns up to twice its limit: a 95 kB PNG then decodes to gigabytes. The limit is a
    hard one. (Scaled down here: 20x20 is over a limit of 300, and under twice it.)"""
    from shotsearch.core import images
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS)  # restored afterwards
    monkeypatch.setattr(images, "MAX_IMAGE_PIXELS", 300)
    make_image(tmp_path / "pics" / "big.png", size=(20, 20))
    make_image(tmp_path / "pics" / "small.png", size=(10, 10))
    for load in (load_image, lambda p: load_thumbnail(p, (8, 8))):
        with pytest.raises(Image.DecompressionBombError, match="400 pixels"):
            load(tmp_path / "pics" / "big.png")
    report = app.index(opts(tmp_path / "pics"))
    assert (report.analysed, report.errors) == (2, 1)
    assert "DecompressionBombError" in app.get_image(tmp_path / "pics" / "big.png").error
    assert app.get_image(tmp_path / "pics" / "small.png").error is None


def test_a_file_in_another_format_is_refused_and_never_reaches_ghostscript(tmp_path, monkeypatch, app):
    """Pillow goes by the content, not the name: PostScript named .png would be handed to Ghostscript,
    which has had ways out of -dSAFER. Only the formats of the indexed extensions are opened. A JPEG
    named .png (common for downloaded memes) still is."""
    from PIL import EpsImagePlugin
    calls = []

    def check_call(cmd, **kwargs):
        calls.append(cmd)
        raise OSError("Ghostscript was run")
    monkeypatch.setattr(EpsImagePlugin, "gs_binary", "gs")  # as if Ghostscript were installed
    monkeypatch.setattr(EpsImagePlugin.subprocess, "check_call", check_call)
    pics = tmp_path / "pics"
    pics.mkdir()
    (pics / "meme.png").write_text("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n")
    Image.new("RGB", (8, 8), (255, 0, 0)).save(pics / "jpeg.png", "JPEG")
    for load in (load_image, lambda p: load_thumbnail(p, (8, 8))):
        with pytest.raises(Image.UnidentifiedImageError):
            load(pics / "meme.png")
        assert load(pics / "jpeg.png").size == (8, 8)
    report = app.index(opts(pics))
    assert (report.analysed, report.errors) == (2, 1)
    assert "UnidentifiedImageError" in app.get_image(pics / "meme.png").error
    assert calls == []


@posix_only("Windows has no FIFOs or /dev/zero")
def test_a_fifo_or_device_named_like_an_image_or_video_is_skipped_not_waited_on(tmp_path, app):
    """Opening a FIFO waits for a writer, and /dev/zero never ends: hashing either one hung the scan
    for good, where the cancel token is not seen. Only regular files are indexed or opened. A video
    (told by its name) is opened by another path than an image, so there is a FIFO of each."""
    import os
    import sys
    if sys.platform == "win32":  # skipped there already (posix_only); this tells the type checker
        return
    pics = tmp_path / "pics"
    make_image(pics / "red.png")
    fifos = [pics / "stuck.png", pics / "stuck.mp4"]
    for fifo in fifos:
        os.mkfifo(fifo)
    symlink_or_skip(pics / "zero.png", "/dev/zero")
    out = {}

    def work():
        out["report"] = app.index(opts(pics))
        for path in (*fifos, pics / "zero.png"):
            for load in (load_image, lambda p: load_thumbnail(p, (8, 8))):
                with pytest.raises(OSError, match="not a regular file"):
                    load(path)
        out["done"] = True
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(10)
    try:
        assert out.get("done"), "stuck on a FIFO or /dev/zero"
    finally:
        for fifo in fifos:
            try:  # let a reader that is stuck in open() go
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass
    report = out["report"]
    assert report.analysed == 1 and report.errors == 0
    assert sorted(w.split(":")[0] for w in report.plan.warnings) == sorted(
        [*map(str, fifos), str(pics / "zero.png")])
    assert [r.path for r in app.search(SearchQuery("red", SearchMode.SEMANTIC))] == [str(pics / "red.png")]


def test_load_image_reads_heic_in_a_fresh_process(tmp_path):
    # In a fresh process nothing may have registered the HEIF opener yet (reembed calls load_image
    # without planning first): load_image must not depend on another call having done it.
    import subprocess
    import sys

    import pillow_heif
    pillow_heif.register_heif_opener()
    Image.new("RGB", (16, 16), (255, 0, 0)).save(tmp_path / "a.heic")
    code = ("import sys; from pathlib import Path; from shotsearch.core.images import load_image; "
            "print(load_image(Path(sys.argv[1])).size)")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "a.heic")],
                         check=False, capture_output=True, text=True)
    assert (out.returncode, out.stdout.strip()) == (0, "(16, 16)"), out.stderr


def test_load_thumbnail_fits_the_box_and_never_enlarges(tmp_path):
    Image.new("RGB", (400, 200), (10, 20, 30)).save(tmp_path / "wide.jpg")
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(tmp_path / "small.png")
    thumb = load_thumbnail(tmp_path / "wide.jpg", (100, 100))
    assert thumb.size == (100, 50) and thumb.mode == "RGB"
    small = load_thumbnail(tmp_path / "small.png", (100, 100))
    assert small.size == (10, 10) and small.getpixel((0, 0)) == (255, 255, 255)


# --------------------------------------------------------------------------- #
# the core stays free of user-interface concerns
# --------------------------------------------------------------------------- #

def test_core_does_not_print_exit_or_raise_systemexit():
    """What the core may import (no UI, no argparse) is checked in test_imports.py."""
    files = sorted(Path(shotsearch.core.__file__).parent.glob("*.py"))
    assert len(files) >= 8
    for file in files:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            where = f"{file.name}:{getattr(node, 'lineno', '?')}"
            if isinstance(node, ast.Call):
                func = ast.unparse(node.func)
                assert func not in {"print", "input", "sys.exit", "exit", "quit", "os._exit"}, f"{where} calls {func}"
            if isinstance(node, ast.Raise) and node.exc is not None:
                assert "SystemExit" not in ast.unparse(node.exc), f"{where} raises SystemExit"


def test_excluded_entries_are_removed_even_when_missing_ones_are_kept(app, pics):
    app.index(opts(pics))
    assert app.stats().total == 5
    report = app.index(opts(pics, exclude=[pics / "sub"], keep_missing=True))
    assert [Path(p).name for _, p in report.plan.excluded] == ["red3.png"]
    assert app.stats().total == 4
    assert (pics / "sub" / "red3.png").exists()  # only the index entry goes
