"""Configurable models: config.json, switching the embedding model (re-embed), OCR settings."""
import json
import sqlite3
from pathlib import Path

import pytest
from conftest import StubEmbedder, make_image, posix_only
from test_core import dump, names, opts

from shotsearch import cli
from shotsearch.core import (
    DEFAULT_CATEGORIES,
    DEFAULT_MODEL,
    CancelToken,
    CategoriesError,
    IndexModelChangedError,
    ModelManager,
    ModelMismatchError,
    ModelState,
    SearchMode,
    SearchQuery,
    Settings,
    SettingsError,
    SettingsExistError,
    Stage,
    available_ocr_models,
    ocr_fingerprint,
    ocr_model_params,
)
from shotsearch.core import db as coredb

V2 = "stub/model-v2"
OLD_SCHEMA_FILES = """
CREATE TABLE files(
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, size INTEGER, mtime REAL, hash TEXT, width INTEGER,
    height INTEGER, ocr_text TEXT NOT NULL DEFAULT '', ocr_conf REAL, description TEXT NOT NULL DEFAULT '',
    category TEXT, category_score REAL, embedding BLOB, error TEXT, indexed_at REAL);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
"""


def embedding_sizes(app):
    con = sqlite3.connect(app.db_path)
    try:
        return {len(row[0]) // 4 for row in con.execute("SELECT embedding FROM files WHERE embedding IS NOT NULL")}
    finally:
        con.close()


# --------------------------------------------------------------------------- #
# the settings file
# --------------------------------------------------------------------------- #

def test_settings_default_without_a_file(app):
    assert not app.settings_path.exists()
    assert app.settings() == Settings(embedding_model=None, device="auto", ocr={})
    assert not app.pending()


def test_write_settings_dry_run_then_write(app):
    new = Settings(embedding_model=V2, device="cpu", ocr={"Rec.lang_type": "korean"})
    diff = app.write_settings(new, dry_run=True)
    assert diff.dry_run and not diff.existed and diff.has_changes
    assert diff.changed == {"embedding_model": (None, V2), "device": ("auto", "cpu"),
                            "ocr": ({}, {"Rec.lang_type": "korean"})}
    assert not app.settings_path.exists()

    app.write_settings(new)
    assert app.settings() == new
    assert json.loads(app.settings_path.read_text()) == {
        "embedding_model": V2, "device": "cpu", "ocr": {"Rec.lang_type": "korean"}}
    again = app.write_settings(new, dry_run=True)
    assert again.existed and not again.has_changes
    assert app.write_settings(Settings(device="cpu"), dry_run=True).changed.keys() == {"embedding_model", "ocr"}


def test_init_settings_describes_what_is_in_use(app, pics):
    app.index(opts(pics, model="stub/model"))
    assert not app.init_settings(dry_run=True).existed and not app.settings_path.exists()
    app.init_settings()
    assert app.settings() == Settings(embedding_model="stub/model")  # the index's model, not the default
    assert not app.pending()
    with pytest.raises(SettingsExistError):
        app.init_settings()


@pytest.mark.parametrize("content", ["{broken", "[]", '{"device": ""}', '{"embedding_model": 3}', '{"ocr": []}',
                                     '{"modle": "x"}'])
def test_invalid_settings_file(app, content):
    app.settings_path.write_text(content)
    with pytest.raises(SettingsError) as e:
        app.settings()
    assert str(app.settings_path) in str(e.value)


def test_remembering_a_folder_typed_another_way_adds_it_once(app, pics, tmp_path, monkeypatch):
    """"Remember this folder" (GUI and TUI index screens) kept every spelling as another folder."""
    from shotsearch.common.actions import run_index
    from shotsearch.core import IndexOptions

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what ~ means on Windows
    for typed in (pics, f"{pics}/", "~/pics", f"{pics}/sub/..", pics / "sub"):
        run_index(app, IndexOptions(paths=[typed], jobs=1), dry_run=False, remember=True, cancel=CancelToken())
    assert app.settings().folders == (str(pics.resolve()), str((pics / "sub").resolve()))


def test_changing_the_index_file_and_the_model_together_reembeds_the_new_file(app, pics, stubs, tmp_path):
    """One Apply in the settings dialog that sets both "db" and the model: the window then reopens on
    the new file, so that is the index to switch to the new model, not the one being left."""
    from shotsearch.common.actions import apply_settings, preview_settings
    from shotsearch.core import IndexOptions, ShotSearch

    app.index(IndexOptions(paths=[pics / "sub"], jobs=1))  # the old file: 1 image
    new_db = tmp_path / "elsewhere" / "index.db"
    other = ShotSearch(new_db, models=stubs.manager(), categories_path=app.categories_path)
    other.index(IndexOptions(paths=[pics], jobs=1))  # the new file: 5 images
    other.close()
    wanted = Settings(db=str(new_db), embedding_model=V2)

    preview = preview_settings(app, wanted)
    assert preview.reembed is not None and preview.reembed.needed and preview.reembed.to_embed == 5
    assert preview.pending.index_model == DEFAULT_MODEL and app.settings().db is None  # nothing written

    outcome = apply_settings(app, wanted, CancelToken())
    assert outcome.reembed is not None and outcome.reembed.applied and outcome.reembed.model_to == V2 and not outcome.pending.model_change
    assert app.stats().model == DEFAULT_MODEL  # the file being left is as it was
    reopened = ShotSearch(models=stubs.manager(), settings_path=app.settings_path,
                          categories_path=app.categories_path)  # as the window reopens it
    try:
        assert reopened.db_path == new_db and reopened.stats().model == V2
    finally:
        reopened.close()


# --------------------------------------------------------------------------- #
# embedding model
# --------------------------------------------------------------------------- #

def test_new_index_uses_the_configured_model(app, pics, stubs):
    assert app.index(opts(pics), dry_run=True).plan.model == DEFAULT_MODEL
    app.write_settings(Settings(embedding_model=V2))
    assert app.index(opts(pics)).plan.model == V2
    assert app.stats().model == V2 and list(stubs.embedders) == [V2]


def test_configured_model_differing_from_the_index_is_pending_not_an_error(app, pics, stubs):
    app.index(opts(pics))
    app.write_settings(Settings(embedding_model=V2))
    pending = app.pending()
    assert pending.model_change and (pending.index_model, pending.wanted_model) == (DEFAULT_MODEL, V2)

    make_image(pics / "new.png", "blue", (30, 30))
    report = app.index(opts(pics))  # still works, with the index's own model: nothing gets mixed
    assert report.plan.model == DEFAULT_MODEL and report.analysed == 1
    assert embedding_sizes(app) == {8} and list(stubs.embedders) == [DEFAULT_MODEL]
    with pytest.raises(ModelMismatchError):
        app.index(opts(pics, model=V2), dry_run=True)  # asked for explicitly: cannot be done silently


def test_reembed_dry_run_then_apply(app, pics, stubs):
    app.index(opts(pics))
    app.write_settings(Settings(embedding_model=V2))
    before = dump(app.db_path)

    plan = app.reembed(dry_run=True)
    assert plan.dry_run and plan.needed and not plan.applied
    assert (plan.model_from, plan.model_to, plan.to_embed, plan.staged, plan.missing) == (DEFAULT_MODEL, V2, 5, 0, [])
    assert dump(app.db_path) == before and list(stubs.embedders) == [DEFAULT_MODEL]

    events = []
    report = app.reembed(progress=events.append, batch_size=2, jobs=2)
    assert report.applied and not report.cancelled and (report.embedded, report.errors) == (5, 0)
    assert [e.current for e in events if e.stage is Stage.REEMBED] == [0, 1, 2, 3, 4, 5]
    assert app.stats().model == V2 and embedding_sizes(app) == {10}
    assert not app.pending().model_change

    # everything but embeddings and the model is as it was
    after = dump(app.db_path)
    assert [row[:12] + row[13:] for row in after[0]] == [row[:12] + row[13:] for row in before[0]]  # 12: embedding
    assert names(app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=1))) == ["green.png"]  # with the new model
    assert names(app.search(SearchQuery("green picture", SearchMode.TEXT))) == ["green.png"]
    assert not app.models.is_loaded(DEFAULT_MODEL) and app.models.is_loaded(V2)  # the old one was unloaded
    assert stubs.ocr.calls == 5  # no OCR was repeated

    again = app.reembed()
    assert not again.needed and not again.applied and again.to_embed == 0


def test_reembed_embeds_duplicates_once_and_reports_missing_files(app, pics, stubs):
    (pics / "red1-copy.png").write_bytes((pics / "red1.png").read_bytes())
    app.index(opts(pics))
    (pics / "blue.png").unlink()
    (pics / "red1.png").unlink()  # its copy still has the content
    plan = app.reembed(V2, dry_run=True)
    assert plan.to_embed == 4 and plan.missing == [str(pics / "blue.png")]

    report = app.reembed(V2)
    assert report.applied and report.embedded == 4 and report.missing == [str(pics / "blue.png")]
    assert stubs.embedders[V2].images_embedded == 4
    con = sqlite3.connect(app.db_path)
    have = dict(con.execute("SELECT path, embedding IS NOT NULL FROM files"))
    con.close()
    assert not have[str(pics / "blue.png")] and have[str(pics / "red1.png")] and have[str(pics / "red1-copy.png")]
    assert names(app.search(SearchQuery("blue picture", SearchMode.TEXT))) == ["blue.png"]  # still found by text
    assert "blue.png" not in names(app.search(SearchQuery("blue", SearchMode.SEMANTIC)))
    assert app.get_image(pics / "blue.png").category == "bluish"  # keeps the label it had


def test_cancelled_reembed_changes_nothing_visible_and_resumes(app, pics, stubs):
    app.index(opts(pics))
    token = CancelToken()

    def progress(event):
        if event.stage is Stage.REEMBED and event.current == 3:  # in the second batch of two
            token.cancel()

    report = app.reembed(V2, batch_size=2, jobs=1, progress=progress, cancel=token)
    assert report.cancelled and not report.applied and report.embedded == 2
    assert app.stats().model == DEFAULT_MODEL and embedding_sizes(app) == {8}  # search still on the old model
    assert names(app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=1))) == ["green.png"]

    plan = app.reembed(V2, dry_run=True)
    assert (plan.staged, plan.to_embed) == (2, 3)
    report = app.reembed(V2, batch_size=2, jobs=1)
    assert report.applied and (report.staged, report.embedded) == (2, 3)
    assert stubs.embedders[V2].images_embedded == 5  # nothing was embedded twice
    assert app.stats().model == V2 and embedding_sizes(app) == {10}
    assert names(app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=1))) == ["green.png"]


def test_interrupted_reembed_is_discarded_for_another_target(app, pics):
    app.index(opts(pics))
    token = CancelToken()
    app.reembed(V2, batch_size=2, jobs=1, cancel=token,
                progress=lambda e: token.cancel() if e.stage is Stage.REEMBED and e.current == 3 else None)
    assert app.reembed(V2, dry_run=True).staged == 2
    assert app.reembed("stub/other", dry_run=True).staged == 0   # staged work is for V2 only
    assert not app.reembed(DEFAULT_MODEL).needed                 # back to the current model: drop it
    assert app.reembed(V2, dry_run=True).staged == 0


def other_process(app, stubs_model_name=DEFAULT_MODEL):
    """Another ShotSearch on the same index file, as a second `shotsearch index` process would be."""
    from conftest import Stubs

    from shotsearch.core import ShotSearch
    return ShotSearch(app.db_path, models=Stubs().manager(), categories_path=app.categories_path,
                      settings_path=app.settings_path)


def test_images_indexed_during_a_reembed_get_the_new_model_too(app, pics, stubs, tmp_path):
    """Indexed by another process while the re-embed runs: before the fix, the switch-over set
    their embeddings to NULL, so they silently dropped out of description search."""
    app.index(opts(pics))
    late_folder = tmp_path / "late"
    other = other_process(app)
    added = []

    def progress(event):
        if event.stage is Stage.REEMBED and event.current == 5 and not added:  # the last of the planned ones
            make_image(late_folder / "late.png", "green", (33, 33))
            other.index(opts(late_folder))  # embedded with the old model by the other "process"
            added.append(True)

    report = app.reembed(V2, progress=progress, batch_size=2, jobs=1)
    other.close()
    assert report.applied and report.caught_up == 1 and report.embedded == 6
    assert app.stats().model == V2 and embedding_sizes(app) == {10}  # every embedding from the new model
    hits = app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=2))  # equally green: either order
    assert {Path(h.path).name for h in hits} == {"late.png", "green.png"}


def test_reembed_gives_up_for_now_if_images_keep_arriving(app, pics, stubs, tmp_path, monkeypatch):
    import shotsearch.core.reembed as reembed_module
    app.index(opts(pics))
    other = other_process(app)
    count = [0]

    def progress(event):  # every time it has caught up, another image arrives
        if event.stage is Stage.REEMBED and event.current == event.total and event.path:
            count[0] += 1
            make_image(tmp_path / f"late{count[0]}" / "x.png", "blue", (20 + count[0], 20))
            other.index(opts(tmp_path / f"late{count[0]}"))

    monkeypatch.setattr(reembed_module, "CATCH_UP_ROUNDS", 2)
    report = app.reembed(V2, progress=progress, batch_size=10, jobs=1)
    assert report.unsettled and not report.applied
    assert app.stats().model == DEFAULT_MODEL and embedding_sizes(app) == {8}  # nothing switched, nothing lost
    other.close()
    report = app.reembed(V2, batch_size=10, jobs=1)  # once things are quiet, the next run finishes
    assert report.applied and report.staged == 5 + count[0] - 1 and embedding_sizes(app) == {10}


def test_an_index_run_planned_before_a_reembed_switch_does_not_write_old_vectors_after_it(app, pics, tmp_path):
    """Another process planned with the old model, then spent minutes loading it while the switch
    committed: writing its vectors would mix two models, and semantic search would fail."""
    app.index(opts(pics))
    other = other_process(app)
    make_image(tmp_path / "late" / "late.png", "green", (33, 33))
    plan = other.plan_index(opts(tmp_path / "late"), dry_run=False)
    assert plan.model == DEFAULT_MODEL
    assert app.reembed(V2, batch_size=10, jobs=1).applied
    with pytest.raises(IndexModelChangedError, match=V2):
        other.apply_index(plan, opts(tmp_path / "late"))
    other.close()
    assert app.stats().model == V2 and embedding_sizes(app) == {10}  # one model only
    app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=2))
    assert app.index(opts(tmp_path / "late")).analysed == 1  # indexing again picks it up, with V2
    assert embedding_sizes(app) == {10}


def test_a_cancelled_reembed_returns_before_loading_the_model(app, pics, stubs):
    """A settings apply queued behind an index run still runs when the window closes, already
    cancelled: it must write its file and stop, not first load the new model (minutes to download)."""
    app.index(opts(pics))
    app.models.unload(DEFAULT_MODEL)
    stubs.embedders.clear()
    cancel = CancelToken()
    cancel.cancel()
    assert app.reembed(V2, cancel=cancel).cancelled
    assert stubs.embedders == {}  # no model was loaded
    assert app.stats().model == DEFAULT_MODEL


def test_an_image_that_fails_in_a_reembed_is_recorded_as_failed_and_can_be_retried(app, pics, monkeypatch):
    """It has no embedding of the new model. Unrecorded, it silently dropped out of description search:
    --retry-errors skipped it, and its unchanged size and mtime kept `index` from redoing it."""
    from shotsearch.core import reembed as reembed_module
    app.index(opts(pics))
    green = str(pics / "green.png")
    real_load = reembed_module.load_image

    def load(path):
        if str(path) == green:
            raise OSError("the share went away")
        return real_load(path)
    monkeypatch.setattr(reembed_module, "load_image", load)
    report = app.reembed(V2, batch_size=2, jobs=1)
    assert report.applied and report.errors == 1
    st = app.stats(with_errors=True)
    assert st.errors == 1 and st.error_files == [(green, "OSError: the share went away")]
    assert app.get_image(green).ocr_text == "green picture"  # its text is still there, found by text search
    assert names(app.search(SearchQuery("green picture", SearchMode.TEXT))) == ["green.png"]

    monkeypatch.setattr(reembed_module, "load_image", real_load)
    assert app.index(opts(pics, retry_errors=True)).analysed == 1
    assert app.stats().errors == 0 and embedding_sizes(app) == {10}
    assert names(app.search(SearchQuery("green", SearchMode.SEMANTIC, limit=1))) == ["green.png"]


def test_an_image_on_an_unmounted_drive_during_a_reembed_is_embedded_again_once_it_is_back(app, tmp_path):
    """Its file cannot be found, so it loses its embedding. `index` keeps it while the drive is away,
    and its size and mtime are unchanged once it is back: unrecorded, it dropped out of description
    search for good. It is recorded as failed, so --retry-errors embeds it again."""
    drive, local = tmp_path / "mnt" / "drive", tmp_path / "local"
    on_drive = make_image(drive / "shots" / "red.png", "red", (8, 8))
    make_image(local / "blue.png", "blue", (8, 8))
    app.index(opts(drive, local))
    (drive / "shots").rename(tmp_path / "away")  # unmounted: the mount point is empty

    report = app.reembed(V2)
    assert report.applied and report.missing == [str(on_drive)]
    error = app.get_image(on_drive).error
    assert error and V2 in error
    report = app.index(opts(drive, local))
    assert report.plan.missing == [] and report.plan.held_back  # the drive looks unmounted: kept

    (tmp_path / "away").rename(drive / "shots")  # mounted again
    assert app.index(opts(drive, local)).analysed == 0  # unchanged on disk: plain `index` leaves it
    assert app.index(opts(drive, local, retry_errors=True)).analysed == 1
    assert app.get_image(on_drive).error is None and embedding_sizes(app) == {10}
    assert names(app.search(SearchQuery("red", SearchMode.SEMANTIC, limit=1))) == ["red.png"]


def test_reembed_without_embeddings_is_not_needed(app):
    report = app.reembed(V2)
    assert not report.needed and not report.applied and report.model_from is None


def test_model_manager_device_change_and_unload(stubs):
    manager = stubs.manager()
    first = manager.embedder("m")
    assert first.device == "cpu"
    manager.set_device("cpu")
    assert manager.embedder("m") is first  # unchanged device: nothing reloads
    manager.set_device("cuda")
    assert manager.status.state is ModelState.NOT_LOADED
    second = manager.embedder("m")
    assert second is not first and second.device == "cuda"
    manager.unload("m")
    assert not manager.is_loaded("m") and manager.status.state is ModelState.NOT_LOADED
    manager.unload("never-loaded")


def test_a_device_change_does_not_wait_for_a_model_load(stubs):
    """Opening a profile sets the device, on the GUI thread. A load holds the load lock for seconds
    (minutes when the model is downloaded), so set_device must not take it: the load finishes on
    the old device, and the change applies right after."""
    import threading
    import time

    loading, release = threading.Event(), threading.Event()

    def slow_factory(name, device):
        loading.set()
        release.wait(5)
        return stubs.make_embedder(name, device)

    manager = ModelManager(device="cpu", embedder_factory=slow_factory, ocr_factory=stubs.make_ocr)
    loaded = []
    thread = threading.Thread(target=lambda: loaded.append(manager.embedder("m")))
    thread.start()
    assert loading.wait(5)
    start = time.monotonic()
    manager.set_device("cpu")
    manager.set_device("cuda")
    assert time.monotonic() - start < 0.5
    assert manager.device == "cuda"  # what was asked for, at once
    release.set()
    thread.join(5)
    assert loaded[0].device == "cpu"  # the load that was running finished on the old device
    assert not manager.is_loaded("m") and manager.status.state is ModelState.NOT_LOADED
    embedder = manager.embedder("m")
    assert isinstance(embedder, StubEmbedder) and embedder.device == "cuda"


def _stub_hf(monkeypatch, *, model_cached=True, tok_cached=True, proc_cached=False, on_proc_download=None):
    """Stub torch and transformers so Embedder can be tested without loading real weights."""
    import contextlib
    import sys
    import types

    import numpy as np

    class FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float32)

        def detach(self):
            return self

        def exp(self):
            return FakeTensor(np.exp(self.arr))

        def item(self):
            return float(self.arr.item())

        def norm(self, dim=-1, keepdim=True):
            return FakeTensor(np.linalg.norm(self.arr, axis=dim, keepdims=keepdim))

        def __truediv__(self, other):
            return FakeTensor(self.arr / other.arr)

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeModel:
        logit_scale = FakeTensor(np.array(1.0))

        def eval(self):
            return self

        def to(self, device):
            return self

        def get_image_features(self, **kwargs):
            return FakeTensor(np.ones((len(kwargs["images"]), 4), dtype=np.float32))

    class FakeBatch(dict):
        def to(self, device):
            return self

    def make_loader(cached, factory, on_download=None):
        class Loader:
            @staticmethod
            def from_pretrained(name, *, local_files_only=False):
                if local_files_only and not cached:
                    raise OSError("not in cache")
                if not local_files_only and on_download is not None:
                    on_download(name)
                return factory()
        return Loader

    def make_module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    torch_mod = make_module(
        "torch",
        Tensor=FakeTensor,
        cuda=types.SimpleNamespace(is_available=lambda: False),
        inference_mode=contextlib.nullcontext,
    )
    hf_logging = make_module(
        "transformers.utils.logging",
        set_verbosity_error=lambda: None,
        disable_progress_bar=lambda: None,
        enable_progress_bar=lambda: None,
    )
    hf_utils = make_module("transformers.utils", logging=hf_logging)
    hf_mod = make_module(
        "transformers",
        AutoModel=make_loader(model_cached, FakeModel),
        AutoTokenizer=make_loader(tok_cached, lambda: (lambda *a, **kw: FakeBatch())),
        AutoImageProcessor=make_loader(
            proc_cached,
            lambda: (lambda images, return_tensors="pt": FakeBatch(images=images)),
            on_download=on_proc_download,
        ),
        utils=hf_utils,
    )

    for mod_name, mod in [("torch", torch_mod), ("transformers", hf_mod),
                          ("transformers.utils", hf_utils), ("transformers.utils.logging", hf_logging)]:
        monkeypatch.setitem(sys.modules, mod_name, mod)


def test_lazy_image_processor_download_restores_ready_status(monkeypatch):
    _stub_hf(monkeypatch, model_cached=True, tok_cached=True, proc_cached=False)
    mgr = ModelManager(device="cpu")
    statuses = []
    mgr.subscribe(statuses.append)

    emb = mgr.embedder("m")
    assert mgr.status.state is ModelState.READY and not mgr.status.downloading
    emb.images([object()])
    assert mgr.status.state is ModelState.READY and mgr.status.model == "m" and not mgr.status.downloading
    assert [(s.state, s.downloading) for s in statuses] == [
        (ModelState.LOADING, False),
        (ModelState.READY, False),
        (ModelState.LOADING, True),
        (ModelState.READY, False),
    ]


def test_lazy_image_processor_download_failure_reports_failed_status(monkeypatch):
    def fail(name):
        raise RuntimeError("offline")

    _stub_hf(monkeypatch, model_cached=True, tok_cached=True, proc_cached=False, on_proc_download=fail)
    mgr = ModelManager(device="cpu")
    emb = mgr.embedder("m")
    with pytest.raises(RuntimeError, match="offline"):
        emb.images([object()])
    assert mgr.status.state is ModelState.FAILED and mgr.status.model == "m" and "offline" in mgr.status.message


def test_unload_during_lazy_image_processor_download_is_not_overwritten(monkeypatch):
    import threading

    downloading, release = threading.Event(), threading.Event()

    def slow_download(name):
        downloading.set()
        release.wait(5)

    _stub_hf(monkeypatch, model_cached=True, tok_cached=True, proc_cached=False, on_proc_download=slow_download)
    mgr = ModelManager(device="cpu")
    emb = mgr.embedder("m")

    thread = threading.Thread(target=lambda: emb.images([object()]))
    thread.start()
    assert downloading.wait(5)
    assert mgr.status.state is ModelState.LOADING and mgr.status.downloading
    mgr.unload("m")
    assert mgr.status.state is ModelState.NOT_LOADED
    release.set()
    thread.join(5)
    assert mgr.status.state is ModelState.NOT_LOADED


def test_initial_model_download_does_not_flash_ready_before_tokenizer_loads(monkeypatch):
    _stub_hf(monkeypatch, model_cached=False, tok_cached=False, proc_cached=False)
    mgr = ModelManager(device="cpu")
    statuses = []
    mgr.subscribe(statuses.append)

    mgr.embedder("m")
    assert [s.state for s in statuses] == [
        ModelState.LOADING,
        ModelState.LOADING,
        ModelState.LOADING,
        ModelState.READY,
    ]


def test_is_loaded_does_not_wait_for_in_progress_load():
    import threading

    loading, release = threading.Event(), threading.Event()

    def factory(name, device):
        if name == "second":
            loading.set()
            release.wait(5)
        return object()

    mgr = ModelManager(embedder_factory=factory)
    mgr.embedder("first")

    loader = threading.Thread(target=mgr.embedder, args=("second",))
    loader.start()
    assert loading.wait(5)
    try:
        results: dict[str, bool] = {}

        def probe():
            results["first"] = mgr.is_loaded("first")
            results["second"] = mgr.is_loaded("second")
            results["other"] = mgr.is_loaded("other")

        checker = threading.Thread(target=probe)
        checker.start()
        checker.join(timeout=0.5)
        assert not checker.is_alive(), "ModelManager.is_loaded() blocked on _load_lock"
        assert results == {"first": True, "second": False, "other": False}
    finally:
        release.set()
        loader.join(5)
    assert mgr.is_loaded("second")


# --------------------------------------------------------------------------- #
# OCR settings
# --------------------------------------------------------------------------- #

def ocr_settings_of(app):
    con = sqlite3.connect(app.db_path)
    try:
        return {Path(p).name: v for p, v in con.execute("SELECT path, ocr_settings FROM files")}
    finally:
        con.close()


def test_ocr_fingerprint_ignores_what_does_not_change_the_text():
    assert ocr_fingerprint(None) == ocr_fingerprint({}) == "{}"
    assert ocr_fingerprint({"EngineConfig.onnxruntime.intra_op_num_threads": 2, "Global.log_level": "error"}) == "{}"
    assert ocr_fingerprint({"b": 1, "a": 2}) == ocr_fingerprint({"a": 2, "b": 1}) != "{}"


def test_ocr_settings_are_recorded_and_stale_text_is_redone_on_request(app, pics, stubs):
    app.index(opts(pics))
    assert set(ocr_settings_of(app).values()) == {"{}"} and stubs.ocr.params is None
    korean = {"Rec.lang_type": "korean"}
    app.write_settings(Settings(ocr=korean))
    assert app.pending().stale_ocr == 5

    make_image(pics / "new.png", "blue", (30, 30))
    report = app.index(opts(pics))  # a normal run only analyses the new image, with the new settings
    assert report.analysed == 1 and stubs.ocr.params == korean
    assert ocr_settings_of(app)["new.png"] == ocr_fingerprint(korean)
    assert app.pending().stale_ocr == 5

    assert len(app.index(opts(pics, redo_ocr=True), dry_run=True).plan.analyse) == 5
    assert app.pending().stale_ocr == 5  # the dry run redid nothing
    assert app.index(opts(pics, redo_ocr=True)).analysed == 5
    assert set(ocr_settings_of(app).values()) == {ocr_fingerprint(korean)} and not app.pending()
    assert app.index(opts(pics, redo_ocr=True)).analysed == 0


def test_run_ocr_params_go_on_top_of_the_settings(app, pics, stubs):
    app.write_settings(Settings(ocr={"Rec.lang_type": "korean", "Global.max_side_len": 1000}))
    extra = {"Global.max_side_len": 4000}
    app.index(opts(pics, ocr_params=extra))
    merged = {"Rec.lang_type": "korean", "Global.max_side_len": 4000}
    assert stubs.ocr.params == merged and set(ocr_settings_of(app).values()) == {ocr_fingerprint(merged)}
    assert app.pending().stale_ocr == 5 and app.pending(extra).stale_ocr == 0


def test_images_indexed_without_ocr_or_that_failed_are_never_stale(app, pics):
    (pics / "broken.png").write_bytes(b"not an image")
    app.index(opts(pics, no_ocr=True))
    assert set(ocr_settings_of(app).values()) == {None}
    app.write_settings(Settings(ocr={"Rec.lang_type": "korean"}))
    assert app.pending().stale_ocr == 0
    assert len(app.index(opts(pics, redo_ocr=True), dry_run=True).plan.analyse) == 0


def test_moved_and_copied_files_keep_their_ocr_settings(app, pics):
    app.index(opts(pics))
    (pics / "blue.png").rename(pics / "moved.png")
    (pics / "green-copy.png").write_bytes((pics / "green.png").read_bytes())
    app.write_settings(Settings(ocr={"Rec.lang_type": "korean"}))
    assert app.index(opts(pics)).analysed == 0
    assert ocr_settings_of(app)["moved.png"] == ocr_settings_of(app)["green-copy.png"] == "{}"
    assert app.pending().stale_ocr == 6


def test_redo_ocr_redoes_moved_files_and_new_copies_of_stale_ones(app, pics, stubs):
    app.index(opts(pics))
    korean = {"Rec.lang_type": "korean"}
    app.write_settings(Settings(ocr=korean))
    (pics / "blue.png").rename(pics / "sub" / "moved.png")
    (pics / "green-copy.png").write_bytes((pics / "green.png").read_bytes())
    calls = stubs.ocr.calls

    report = app.index(opts(pics, redo_ocr=True))
    assert len(report.plan.moved) == 1 and len(report.plan.copies_after) == 1 and not report.plan.copies
    assert report.analysed == 5 and stubs.ocr.calls == calls + 5  # the copy is not read: it copies green.png
    assert set(ocr_settings_of(app).values()) == {ocr_fingerprint(korean)} and app.pending().stale_ocr == 0
    assert app.stats().total == 6


def test_index_from_before_the_column_existed_is_migrated(app, pics):
    app.db_path.parent.mkdir(parents=True)
    old = sqlite3.connect(app.db_path)
    old.executescript(OLD_SCHEMA_FILES)
    old.executemany("INSERT INTO files(path, ocr_text, error) VALUES (?, ?, ?)",
                    [(str(pics / "red1.png"), "hello", None), (str(pics / "bad.png"), "", "boom")])
    old.commit()
    old.close()

    # read-only use works before any migration and treats the text as made with RapidOCR's defaults
    assert app.stats().total == 2 and app.pending().stale_ocr == 0
    app.write_settings(Settings(ocr={"Rec.lang_type": "korean"}))
    assert app.pending().stale_ocr == 1
    assert app.index(opts(pics), dry_run=True).plan is not None
    assert not coredb.has_column(app.db.reader(), "files", "ocr_settings")  # reading migrated nothing
    assert app.reembed(V2, dry_run=True).needed is False

    app.db.writer()  # the first read-write connection migrates
    assert ocr_settings_of(app) == {"red1.png": "{}", "bad.png": None}
    assert app.pending().stale_ocr == 1


def test_available_ocr_models_come_from_rapidocr():
    choices = available_ocr_models()
    assert any(c.version == "PP-OCRv6" and c.model_type == "small" and "en" in c.langs for c in choices)
    assert {c.version for c in choices} >= {"PP-OCRv5", "PP-OCRv6"}
    params = ocr_model_params("PP-OCRv5", "mobile", "korean")
    assert params["Rec.lang_type"] == "korean" and params["Det.ocr_version"] == "PP-OCRv5"
    assert params["Det.lang_type"] != "korean"  # there is no Korean detection model: a multilingual one is used


def test_model_names_from_a_file_become_what_rapidocr_accepts():
    from shotsearch.core.models import rapidocr_params
    out = rapidocr_params({"Rec.ocr_version": "PP-OCRv5", "Rec.model_type": "mobile", "Rec.lang_type": "korean",
                           "Global.max_side_len": 4000})
    assert out["Rec.ocr_version"].value == "PP-OCRv5" and type(out["Rec.ocr_version"]).__name__ == "OCRVersion"
    assert out["Rec.model_type"].value == "mobile"
    assert out["Rec.lang_type"] == "korean" and out["Global.max_side_len"] == 4000  # these stay as they are
    with pytest.raises(SettingsError, match="Rec.ocr_version: 'PP-OCRv9' is not one of PP-OCRv4"):
        rapidocr_params({"Rec.ocr_version": "PP-OCRv9"})


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #

@pytest.fixture
def run(monkeypatch, tmp_path, stubs, capsys):
    monkeypatch.setattr(cli, "ModelManager", lambda **kw: stubs.manager())
    monkeypatch.setenv("NO_COLOR", "1")
    config_dir = tmp_path / "xdg-config" / "shotsearch"
    config_dir.mkdir(parents=True)
    (config_dir / "categories.json").write_text(json.dumps(
        {"reddish": "a red picture", "greenish": "a green picture", "bluish": "a blue picture"}))
    db = tmp_path / "index.db"

    return CliRun(capsys, config_dir / "config.json", db)


class CliRun:
    """`run(*argv)` runs the command line on `db` and returns (exit code, stdout, stderr)."""

    def __init__(self, capsys, config: Path, db: Path):
        self.capsys, self.config, self.db = capsys, config, db

    def __call__(self, *argv):
        try:
            code = cli.main(["--db", str(self.db), *map(str, argv)])
        except SystemExit as e:
            code = e.code
        out = self.capsys.readouterr()
        return code, out.out, out.err


def test_cli_config_show_and_init(run, pics):
    code, out, err = run("config")
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "settings (built-in defaults):",
        f"  embedding model  (not set: the index decides, else {DEFAULT_MODEL})",
        "  device           auto",
        "  ocr              (RapidOCR defaults)",
        f"index ({run.db}):",
        "  embedding model  -",
    ]
    assert run("config", "--init", "-n") == (0, f"[dry-run] would write the current settings to {run.config}\n", "")
    assert not run.config.exists()
    assert run("config", "--init")[0] == 0
    assert json.loads(run.config.read_text()) == {"embedding_model": DEFAULT_MODEL, "device": "auto", "ocr": {}}
    assert run("config", "--init") == (2, "", f"shotsearch: error: {run.config} already exists\n")
    assert run("config")[1].splitlines()[:2] == [f"settings ({run.config}):", f"  embedding model  {DEFAULT_MODEL}"]


def test_cli_broken_config_is_an_error_not_a_traceback(run):
    run.config.write_text("{broken")
    code, out, err = run("stats")
    assert code == 2 and out == "" and err.startswith(f"shotsearch: error: {run.config}: ")


def test_cli_device_flag_beats_config(run, pics, stubs):
    run.config.write_text('{"device": "config-device"}')
    run("index", pics)
    assert stubs.embedder.device == "config-device"
    run("search", "-s", "red", "--device", "flag-device")
    assert stubs.embedder.device == "flag-device"


def test_control_characters_in_model_names_and_settings_are_shown_not_sent_to_the_terminal(run, pics):
    """Model names come from config.json and from the index (an index file from elsewhere), as do the
    other settings `config` shows: printed as they are, they could retitle or clear the terminal."""
    evil = "stub/x\x1b]0;PWNED\x07"
    run.config.write_text(json.dumps({"embedding_model": evil, "device": "cpu\x1b[2J",
                                      "ocr": {"Rec.lang_type": "\x9b2J"}}))
    outputs = [run("index", "-n", pics), run("index", pics), run("config"), run("stats"),
               run("reembed", "-n", "--model", "stub/model-v2")]
    (pics / "blue.png").unlink()
    outputs += [run("reembed", "--model", "stub/model-v2"), run("reembed", "--model", evil)]
    for _, out, err in outputs:
        assert not set("\x1b\x07\x9b") & set(out + err)
    assert "stub/x\\x1b]0;PWNED\\x07" in outputs[2][1]  # visible instead


def test_cli_reembed(run, pics, stubs):
    assert run("reembed", "--model", V2) == (
        0, f"nothing to re-embed: the index has no embeddings yet; the next `index` uses {V2}\n", "")
    run("index", pics)
    run.config.write_text(json.dumps({"embedding_model": V2}))
    warning = (f"shotsearch: warning: index uses {DEFAULT_MODEL} but config.json asks for {V2}; "
               "run `shotsearch reembed`\n")
    assert run("stats")[2] == warning
    assert run("index", "-n", pics)[2] == warning
    (pics / "blue.png").unlink()

    code, out, err = run("reembed", "-n")
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        f"[dry-run] re-embed {DEFAULT_MODEL} -> {V2}:",
        "       4 image(s) to embed",
        "       0 already embedded by an interrupted run",
        "       1 missing from disk (lose their embedding; still found by text)",
        f"  missing  {pics / 'blue.png'}",
    ]
    assert run("stats")[2] == warning  # the dry run switched nothing

    code, out, err = run("reembed", "-j", "2")
    assert code == 0 and out == f"index now uses {V2}: embedded 4 image(s)\n"
    assert "embedding 4/4" in err and "1 image(s) are missing from disk" in err
    assert run("stats")[2] == "" and f"model      {V2}" in run("stats")[1]
    assert run("reembed") == (0, f"nothing to re-embed: the index already uses {V2}\n", "")
    assert run("search", "-s", "--paths", "-k", "1", "green")[1].strip() == str(pics / "green.png")


def test_cli_redo_ocr(run, pics, stubs):
    run("index", pics)
    run.config.write_text(json.dumps({"ocr": {"Rec.lang_type": "korean"}}))
    warning = ("shotsearch: warning: 5 image(s) have text from other OCR settings; "
               "redo them with `shotsearch index --redo-ocr`\n")
    assert run("stats")[2] == warning
    _, out, err = run("index", pics)
    assert "       0 to analyse" in out and err == warning
    _, out, err = run("index", "--redo-ocr", "-n", pics)
    assert "       5 to analyse" in out and err == ""  # no reminder while doing exactly that
    assert run("index", "--redo-ocr", pics)[0] == 0
    assert stubs.ocr.params == {"Rec.lang_type": "korean"} and run("stats")[2] == ""
    # --ocr-params for one run goes on top of config.json
    run("index", "--force", "--ocr-params", '{"Global.max_side_len": 4000}', pics)
    assert stubs.ocr.params == {"Rec.lang_type": "korean", "Global.max_side_len": 4000}


# --------------------------------------------------------------------------- #
# files that cannot be read can be replaced (repaired from a frontend)
# --------------------------------------------------------------------------- #

def backups(path):
    return sorted(path.parent.glob(path.name + ".broken-*"))


def test_unreadable_config_json_is_replaced_and_kept_as_a_backup(app):
    app.settings_path.write_text("{broken")
    with pytest.raises(SettingsError):
        app.settings()
    diff = app.write_settings(Settings(device="cpu"), dry_run=True)
    assert diff.broken and diff.backup is None and diff.has_changes
    assert app.settings_path.read_text() == "{broken" and backups(app.settings_path) == []  # dry run: nothing

    diff = app.write_settings(Settings(device="cpu"))
    assert app.settings() == Settings(device="cpu")
    assert backups(app.settings_path) == [diff.backup] and diff.backup.read_text() == "{broken"
    assert diff.changed == {"device": ("auto", "cpu")}  # against the defaults, as if the file were not there
    assert app.write_settings(Settings(device="cpu"), dry_run=True).broken is None


def test_unreadable_categories_json_is_replaced_and_kept_as_a_backup(app):
    app.categories_path.write_text('{"a": ""}')
    with pytest.raises(CategoriesError):
        app.categories()
    new = {"x": "a red picture", "y": "a green picture"}
    diff = app.write_categories(new, dry_run=True)
    assert diff.broken and diff.backup is None and backups(app.categories_path) == []
    diff = app.write_categories(new)
    assert app.categories() == new and diff.backup.read_text() == '{"a": ""}'
    assert set(diff.removed) == set(DEFAULT_CATEGORIES)  # diffed against what would be in effect


def test_a_profile_writes_its_own_files_when_the_default_ones_cannot_be_read(app, tmp_path):
    import json

    from shotsearch.core import ShotSearch, create_profile, default_profile, resolve_profile
    default = default_profile()
    default.config_dir.mkdir(parents=True, exist_ok=True)
    default.settings_path.write_text("{broken")
    default.categories_path.write_text("[]")
    create_profile("work")
    work = ShotSearch(db_path=tmp_path / "work.db", models=app.models, profile=resolve_profile("work"))
    work.write_settings(Settings(device="cpu"))
    work.write_categories({"x": "a red picture"})
    assert json.loads(work.settings_path.read_text()) == {"device": "cpu"}  # only what differs from defaults
    assert work.categories() == {"x": "a red picture"}
    assert backups(default.settings_path) == [] and backups(default.categories_path) == []  # not theirs to touch
    work.close()


# --------------------------------------------------------------------------- #
# writing config files
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("which", ["settings", "categories"])
def test_a_failed_write_leaves_the_old_file(app, monkeypatch, which):
    import os

    def write(n):
        if which == "settings":
            app.write_settings(Settings(device=f"cuda:{n}"))
        else:
            app.write_categories({f"c{n}": "a red picture"})

    path = app.settings_path if which == "settings" else app.categories_path
    write(0)
    before = path.read_text()

    def disk_full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", disk_full)
    with pytest.raises(OSError):
        write(1)
    monkeypatch.undo()
    assert path.read_text() == before  # not truncated, not half written
    assert [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")] == []  # no leftovers


def test_replacing_a_file_another_program_holds_is_retried_on_windows_only(tmp_path):
    """Windows cannot replace a file another program has open (an editor, a virus scanner)
    until it lets go: retry for about a second. Elsewhere PermissionError is final."""
    import os

    from shotsearch.core.config import replace_file
    tries, slept = [], []

    def busy(times):
        def replace(src, dst):
            tries.append(dst)
            if len(tries) <= times:
                raise PermissionError(13, "The process cannot access the file because it is being used")
            os.replace(src, dst)
        return replace

    src, dst = tmp_path / "new", tmp_path / "old"
    src.write_text("new")
    dst.write_text("old")
    replace_file(src, dst, "win32", replace=busy(2), sleep=slept.append)
    assert dst.read_text() == "new" and len(tries) == 3

    tries.clear()
    src.write_text("newer")
    with pytest.raises(PermissionError):
        replace_file(src, dst, "linux", replace=busy(2), sleep=slept.append)
    assert len(tries) == 1

    tries.clear()
    slept.clear()
    with pytest.raises(PermissionError):  # still held after the time is up
        replace_file(src, dst, "win32", replace=busy(1000), sleep=slept.append)
    assert 0.9 <= sum(slept) <= 1.1 and dst.read_text() == "new"


def test_settings_are_written_through_a_binary_descriptor(app, monkeypatch):
    """On Windows os.open() gives a text-mode descriptor unless asked for O_BINARY: the C runtime
    then turns each \\n, already \\r\\n from Python's text layer, into \\r\\r\\n."""
    import os
    real_open, flags = os.open, []
    monkeypatch.setattr(os, "O_BINARY", 0x40000000, raising=False)  # Linux has none: a stand-in

    def recording_open(path, flag, *args):
        flags.append(flag)
        return real_open(path, flag & ~0x40000000, *args)

    monkeypatch.setattr(os, "open", recording_open)
    app.write_settings(Settings(device="cpu"))
    assert flags and flags[0] & os.O_WRONLY and flags[0] & 0x40000000


@posix_only("Windows keeps only a read-only flag, not permission bits")
def test_writing_keeps_the_file_permissions(app):
    import os
    import stat
    app.write_settings(Settings(device="cpu"))
    mode = stat.S_IMODE(app.settings_path.stat().st_mode)
    assert mode == 0o666 & ~_umask()  # a new file: as usual
    os.chmod(app.settings_path, 0o600)
    app.write_settings(Settings(device="cuda"))
    assert stat.S_IMODE(app.settings_path.stat().st_mode) == 0o600 and app.settings().device == "cuda"


def test_writing_through_a_symlink_keeps_the_link(app, tmp_path):
    """config.json and categories.json linked from a dotfiles folder (or home-manager): saving
    replaces the file the link points to. Replaced itself, the link silently stopped following it."""
    from conftest import symlink_or_skip
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    (dotfiles / "config.json").write_text("{}\n")
    (dotfiles / "categories.json").write_text(app.categories_path.read_text())
    app.categories_path.unlink()
    symlink_or_skip(app.settings_path, dotfiles / "config.json")
    symlink_or_skip(app.categories_path, dotfiles / "categories.json")

    app.write_settings(Settings(device="cpu"))
    app.write_categories({"cats": "a photo of a cat"})
    assert app.settings_path.is_symlink() and app.categories_path.is_symlink()
    assert json.loads((dotfiles / "config.json").read_text())["device"] == "cpu"
    assert json.loads((dotfiles / "categories.json").read_text()) == {"cats": "a photo of a cat"}
    assert sorted(p.name for p in dotfiles.iterdir()) == ["categories.json", "config.json"]  # no temp file left


def _umask() -> int:
    import os
    mask = os.umask(0)
    os.umask(mask)
    return mask


def test_exclude_is_written_only_when_set_and_used_by_index(app, pics):
    app.write_settings(Settings(device="cpu"))
    assert "exclude" not in json.loads(app.settings_path.read_text())
    relative = Path("..") / "pics" / "sub"  # relative to the config file's folder
    app.write_settings(Settings(device="cpu", exclude=(str(relative),)))
    assert json.loads(app.settings_path.read_text())["exclude"] == [str(relative)]
    assert app.excluded() == [app.settings_path.parent / relative]
    report = app.index(opts(pics, exclude=[pics / "green.png"]))  # a file named as a folder: excludes nothing
    assert sorted(it.path.name for it in report.plan.analyse) == ["blue.png", "green.png", "red1.png", "red2.png"]


def test_cli_index_exclude_and_config_show_it(run, pics):
    run.config.write_text(json.dumps({"exclude": [str(pics / "sub")]}))
    code, out, err = run("config")
    assert (code, err) == (0, "") and f"  exclude          {pics / 'sub'}" in out.splitlines()
    assert run("index", pics)[0] == 0
    run.config.write_text("{}")
    code, out, _ = run("index", "-n", "-v", pics, "--exclude", pics / "sub", "--exclude", pics / "nowhere")
    assert code == 0 and "     0 to analyse (new or changed)" in out  # red3.png was never indexed
    assert "     1 to analyse (new or changed)" in run("index", "-n", pics)[1]
    assert run("index", pics)[0] == 0
    code, out, _ = run("index", "-n", "-v", pics, "--exclude", pics / "sub")
    assert "     1 in excluded folders (removed from index)" in out
    assert "     1 excluded folders skipped" in out and f"  skipped  {pics / 'sub'}" in out
    assert f"  excluded {pics / 'sub' / 'red3.png'}" in out
