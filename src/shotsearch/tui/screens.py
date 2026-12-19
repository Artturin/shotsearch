"""The screens that open on top of the main one: details, indexing, categories, models, profiles, messages."""
from __future__ import annotations

import functools
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import Screen
from textual.widgets import Button, Footer, Input, Label, OptionList, ProgressBar, Static, Switch, TextArea
from textual.widgets.option_list import Option

from shotsearch.common.actions import apply_categories, preview_categories, run_index
from shotsearch.common.categories import categories_from_text, categories_to_text, names_not_editable_as_text
from shotsearch.common.overview import lookup
from shotsearch.common.text import (
    category_label,
    describe_categories,
    describe_reembed,
    match_label,
    progress_text,
    summarize_index,
)
from shotsearch.core import (
    DEFAULT_CATEGORIES,
    DEFAULT_PROFILE,
    CancelToken,
    IndexOptions,
    NoFoldersError,
    SearchResult,
    ShotSearch,
    ShotsearchError,
    Stage,
    create_profile,
    default_jobs,
    list_profiles,
    resolve_profile,
)
from shotsearch.tui.images import RENDERERS, BaseImage, decode_preview
from shotsearch.tui.plain import PlainStatic, plain
from shotsearch.tui.workers import TaskFailed, TaskFinished, TaskProgress, Tasks

OPENER_WATCH_SECONDS = 10.0  # how long the opener's output is collected for the messages screen


def open_folder(app, path: str):
    """Show the file's folder in the file manager (xdg-open), detached from the TUI.

    Says so at once. What the opener prints until it exits (at most OPENER_WATCH_SECONDS)
    goes to the messages screen: xdg-open exits 0 even when the program it starts fails, so
    its output is often the only sign. The output goes to an unlinked temporary file, not a
    pipe, so the opened program can still write to it after the TUI has quit."""
    folder = str(Path(path).parent)
    out = tempfile.TemporaryFile()  # noqa: SIM115 - the watcher thread closes it
    try:
        proc = subprocess.Popen(["xdg-open", folder], stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as e:
        out.close()
        app.notify(f"Could not run xdg-open: {e}", severity="error", markup=False)
        return
    app.notify(f"Opening {folder}", markup=False)
    threading.Thread(target=_watch_opener, args=(app, folder, proc, out), daemon=True).start()


def _watch_opener(app, folder: str, proc: subprocess.Popen, out):
    """Thread: collect the opener's output until it exits or the time is up, then report it."""
    deadline = time.monotonic() + OPENER_WATCH_SECONDS
    chunks: list[bytes] = []
    offset = 0
    try:
        while True:
            code = proc.poll()
            chunk = os.pread(out.fileno(), 65536, offset)
            if chunk:
                chunks.append(chunk)
                offset += len(chunk)
                continue
            if code is not None or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    finally:
        out.close()
    text = b"".join(chunks).decode(errors="replace").strip()
    try:
        app.call_from_thread(app.opener_finished, folder, text, code)
    except RuntimeError:  # the app has quit meanwhile
        pass


class StatusBar(PlainStatic):
    """One line: profile, index stats, model state. Follows the app's `status_text`."""

    def on_mount(self):
        self.watch(self.app, "status_text", self._show)

    def _show(self, text: str):
        self.update(text)


class SubScreen(Tasks, Screen):
    """A screen above the main one: escape goes back; it has the status line and the key footer."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "back", "Back")]

    @property
    def core(self) -> ShotSearch:
        return self.app.core

    def action_back(self):
        self.dismiss()

    def compose_status(self) -> ComposeResult:
        yield StatusBar("")
        yield Footer()


# --------------------------------------------------------------------------- #
# details
# --------------------------------------------------------------------------- #

def load_detail(core: ShotSearch, path: str):
    return lookup(core, path), decode_preview(path)


class DetailScreen(SubScreen):
    """One result large: the image, what the index holds for it, and the OCR text."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "copy_path", "Copy path"),
        Binding("t", "copy_text", "Copy text"),
        Binding("o", "open_folder", "Open folder"),
    ]

    def __init__(self, result: SearchResult):
        super().__init__()
        self.result = result
        self.text = ""

    def compose(self) -> ComposeResult:
        with Horizontal(id="detail"):
            yield RENDERERS[self.app.images](id="detail-image")
            with Vertical(id="detail-side"):
                yield PlainStatic(self._info(None), id="detail-info")
                yield TextArea("", read_only=True, id="detail-text")
        yield from self.compose_status()

    def _info(self, record) -> str:
        lines = [self.result.path, f"Category: {category_label(self.result)}", match_label(self.result)]
        if record is not None:
            lines[1] = f"Category: {record.category or '?'} {record.category_score or 0:.2f}"
            if record.width and record.height:
                lines.append(f"{record.width}×{record.height}")
            if record.ocr_conf is not None:
                lines.append(f"OCR confidence {record.ocr_conf:.2f}")
            if record.error:
                lines.append(f"error: {record.error}")
        return "\n".join(line for line in lines if line)

    def on_mount(self):
        self.run_task("detail", 0, functools.partial(load_detail, self.core, self.result.path))

    def on_task_finished(self, message: TaskFinished):
        record, image = message.result
        self.query_one("#detail-info", Static).update(
            self._info(record) + ("" if record else "\nNo longer in the index"))
        self.text = record.ocr_text if record else ""
        self.query_one("#detail-text", TextArea).load_text(plain(self.text))  # `t` copies self.text
        if image is not None:
            self.query_one("#detail-image", BaseImage).image = image

    def action_copy_path(self):
        self.app.copy_to_clipboard(self.result.path)
        self.notify("Copied path", markup=False)

    def action_copy_text(self):
        self.app.copy_to_clipboard(self.text)
        self.notify("Copied text", markup=False)

    def action_open_folder(self):
        open_folder(self.app, self.result.path)


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #

class IndexScreen(SubScreen):
    """Index a folder: options, progress with the current file, cancel, and a summary."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "back", "Back (cancels a run)"),
        Binding("ctrl+x", "cancel", "Cancel run"),
    ]
    SWITCHES = (
        ("dry", "Dry run (show what would change, write nothing)"),
        ("keep", "Keep entries for deleted files"),
        ("retry", "Retry failed"),
        ("redo", "Redo text with the current OCR settings"),
        ("all", "All of this profile's folders"),
        ("remember", "Remember this folder in the profile"),
    )

    def __init__(self):
        super().__init__()
        self._run = 0
        self._cancel: CancelToken | None = None
        self._keep_missing = False
        self.report = None  # the last finished run's IndexReport

    def compose(self) -> ComposeResult:
        folders = self.app.overview.folders if self.app.overview else []
        with VerticalScroll(id="index"):
            yield Label("Folder with screenshots or memes (enter starts)")
            yield Input(value=folders[0] if folders else "", placeholder="/path/to/pictures", id="folder")
            for key, label in self.SWITCHES:
                with Horizontal(classes="switch-row"):
                    yield Switch(id=key, disabled=key == "all" and not folders)
                    yield Label(label if key != "all" or not folders else f"{label} ({len(folders)})")
            with Horizontal(classes="buttons"):
                yield Button("Start", id="start", variant="primary")
                yield Button("Cancel", id="cancel", disabled=True)
            yield ProgressBar(total=100, id="bar", show_eta=False)  # empty until a run starts, not "busy"
            yield PlainStatic("", id="current")
            yield PlainStatic("", id="summary")
        yield from self.compose_status()

    def on_mount(self):
        self.query_one("#folder", Input).focus()  # type a path and press enter

    def indexing(self) -> bool:
        """A run is in progress. (Not `is_running`: Textual uses that name to decide whether
        a screen's message loop has started.)"""
        return self._cancel is not None

    def _switch(self, key: str) -> bool:
        return self.query_one(f"#{key}", Switch).value

    def _set_running(self, running: bool):
        self.query_one("#start", Button).disabled = running
        self.query_one("#cancel", Button).disabled = not running

    def on_input_submitted(self, event: Input.Submitted):
        self.start()

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "start":
            self.start()
        else:
            self.action_cancel()

    def start(self):
        if self.indexing():
            return
        all_folders = self._switch("all")
        folder = self.query_one("#folder", Input).value.strip()
        summary = self.query_one("#summary", Static)
        if not folder and not all_folders:
            summary.update("Choose a folder first.")
            return
        keep_missing = self._switch("keep")
        opts = IndexOptions(paths=[] if all_folders else [folder], keep_missing=keep_missing,
                            retry_errors=self._switch("retry"), redo_ocr=self._switch("redo"))
        dry_run, cancel = self._switch("dry"), CancelToken()
        fn = functools.partial(run_index, self.core, opts, dry_run=dry_run,
                               remember=self._switch("remember") and not all_folders, cancel=cancel)
        if not self.run_task("index", self._run + 1, fn, with_progress=True,
                             write=None if dry_run else "indexing"):
            return
        self._run += 1
        self._cancel, self._keep_missing = cancel, keep_missing
        self._set_running(True)
        summary.update("")
        self.query_one("#bar", ProgressBar).update(total=None, progress=0)
        self.query_one("#current", Static).update("Scanning…")

    def action_cancel(self):
        if self._cancel is not None:  # indexing
            self._cancel.cancel()
            self.query_one("#cancel", Button).disabled = True
            self.query_one("#current", Static).update("Cancelling…")

    def action_back(self):
        if self.indexing():
            self.action_cancel()  # first escape stops the run; the next one leaves
        else:
            self.dismiss()

    def on_unmount(self):
        if self._cancel is not None:
            self._cancel.cancel()

    def on_task_progress(self, message: TaskProgress):
        if message.request != self._run or self._cancel is None:  # not indexing
            return
        event = message.event
        self.app.index_progressed(event)
        bar = self.query_one("#bar", ProgressBar)
        if event.stage is Stage.ANALYSE:
            bar.update(total=max(event.total, 1), progress=event.current)
        else:
            bar.update(total=None)
        if not self._cancel.cancelled:
            self.query_one("#current", Static).update(progress_text(event))

    def _finish(self, text: str, complete: bool):
        self._cancel = None
        self._set_running(False)
        bar = self.query_one("#bar", ProgressBar)
        if complete:
            bar.update(total=100, progress=100)
        elif bar.total is None:
            bar.update(total=100, progress=0)
        self.query_one("#current", Static).update("")
        self.query_one("#summary", Static).update(text)

    def on_task_finished(self, message: TaskFinished):
        if message.request != self._run:
            return
        self.report = report = message.result
        self._finish(summarize_index(report, self._keep_missing), complete=not report.cancelled)

    def on_task_failed(self, message: TaskFailed):
        if message.request == self._run:
            self._finish(f"Indexing failed: {message.error}", complete=False)


# --------------------------------------------------------------------------- #
# categories
# --------------------------------------------------------------------------- #

class CategoriesScreen(SubScreen):
    """Edit the category list as text, preview what recategorizing would do, then apply."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+p", "preview", "Preview (dry run)"),
        Binding("ctrl+s", "apply", "Apply"),
    ]

    def __init__(self):
        super().__init__()
        self._request = 0
        self._cancel: CancelToken | None = None
        self.busy = False

    def compose(self) -> ComposeResult:
        note = ""
        try:
            categories = self.core.categories()
        except ShotsearchError as e:  # an unusable categories.json: start from the built-in list
            categories, note = dict(DEFAULT_CATEGORIES), f"{e}\nShowing the built-in categories instead."
        if names := names_not_editable_as_text(categories):
            note = (f"{', '.join(f'“{n}”' for n in names)}: a name with “: ” in it cannot be edited here; "
                    "saving would split it at the “: ”. Rename it in the GUI or in categories.json first.")
        yield Label("One category per line as “name: prompt”. A prompt is a short description of what the image looks like.")
        yield TextArea(categories_to_text(categories), id="categories")
        yield PlainStatic(note, id="outcome")
        yield from self.compose_status()

    def on_mount(self):
        self.query_one("#categories", TextArea).focus()

    def _start(self, kind: str, fn, message: str, write: str | None = None) -> bool:
        if self.busy:
            return False
        outcome = self.query_one("#outcome", Static)
        try:
            categories = categories_from_text(self.query_one("#categories", TextArea).text)
        except ValueError as e:
            outcome.update(str(e))
            return False
        if not self.run_task(kind, self._request + 1, functools.partial(fn, self.core, categories), write=write):
            return False
        self._request += 1
        self.busy = True
        outcome.update(message)
        return True

    def action_preview(self):
        self._start("preview", preview_categories, "Working out what would change…")

    def action_apply(self):
        cancel = CancelToken()
        if self._start("apply", functools.partial(apply_categories, cancel=cancel),
                       "Writing categories and re-labelling images…", write="re-labelling images"):
            self._cancel = cancel

    def on_unmount(self):
        if self._cancel is not None:
            self._cancel.cancel()

    def on_task_finished(self, message: TaskFinished):
        if message.request != self._request:
            return
        self.busy = False
        self.query_one("#outcome", Static).update(describe_categories(message.result))
        if message.kind == "apply":
            self._cancel = None  # the app refreshes what depends on the index (WriteDone)

    def on_task_failed(self, message: TaskFailed):
        if message.request == self._request:
            self.busy = False
            self.query_one("#outcome", Static).update(f"That did not work: {message.error}")


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #

def redo_ocr_options() -> IndexOptions:
    """An index run of the profile's folders that redoes text read with other OCR settings. It keeps
    the entries of files that are gone: this action is about text, not about cleaning up."""
    return IndexOptions(redo_ocr=True, keep_missing=True)


def describe_redo_ocr_preview(plan) -> tuple[str, bool]:
    """(what a redo-OCR run would do, whether there is anything to run)."""
    redo = sum(1 for it in plan.analyse if it.row_id is not None)
    new = len(plan.analyse) - redo
    if not plan.analyse:
        return "Nothing to redo: no image in this profile's folders has text from other OCR settings.", False
    lines = ["Preview: nothing has been written.",
             f"{redo} image(s) would be read again with the current OCR settings (or because they changed)."]
    if new:
        lines.append(f"{new} new image(s) in this profile's folders would be indexed as well.")
    if plan.moved or plan.duplicates or plan.touched:
        lines.append(f"{len(plan.moved)} moved, {plan.duplicates} duplicate and {len(plan.touched)} touched "
                     "file(s) would be updated without analysing them.")
    if plan.missing or plan.held_back:
        gone = len(plan.missing) + sum(len(h.entries) for h in plan.held_back)
        lines.append(f"{gone} entr(y/ies) whose file is gone would be kept"
                     + ("." if plan.excluded else "; nothing is removed here."))
    if plan.excluded:
        lines.append(f"{len(plan.excluded)} entr(y/ies) in excluded folders would be removed from the index.")
    lines += ["", "Press enter to run it."]
    return "\n".join(lines), True


def load_models(core: ShotSearch):
    return core.settings(), core.pending(), [str(f) for f in core.folders()], [str(f) for f in core.excluded()]


class ModelsScreen(SubScreen):
    """The models in use (read-only; change them in config.json or the GUI) and the two
    operations that bring the index up to date with them, each behind a dry-run preview."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "preview('reembed')", "Re-embed: preview"),
        Binding("o", "preview('ocr')", "Redo OCR text: preview"),
        Binding("enter", "run", "Run what was previewed"),
        Binding("ctrl+x", "cancel", "Cancel run"),
    ]

    def __init__(self):
        super().__init__()
        self._request = 0
        self._cancel: CancelToken | None = None
        self.armed: str | None = None  # the action whose preview is on screen and can be run
        self.busy = False

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="models"):
            yield PlainStatic("Loading…", id="models-info")
            yield ProgressBar(total=100, id="bar", show_eta=False)  # empty until a run starts, not "busy"
            yield PlainStatic("r: preview switching the index to the configured embedding model\n"
                              "o: preview redoing the text of images read with other OCR settings", id="outcome")
        yield from self.compose_status()

    def on_mount(self):
        self.run_task("load", 0, functools.partial(load_models, self.core))

    def _show_info(self, settings, pending, folders, excluded):
        import json
        lines = [
            f"Settings file     {self.core.settings_path}",
            f"Embedding model   {settings.embedding_model or '(not set: the index decides)'}",
            f"  the index uses  {pending.index_model or '(no embeddings yet)'}",
            f"Device            {settings.device}",
            f"OCR               {json.dumps(settings.ocr, ensure_ascii=False) if settings.ocr else '(RapidOCR defaults)'}",
            f"Folders           {', '.join(folders) if folders else '(none listed)'}",
            f"Excluded          {', '.join(excluded) if excluded else '(none)'}",
            "",
            "Model change pending: press r" if pending.model_change else "The index uses the configured embedding model.",
            (f"{pending.stale_ocr} image(s) have text from other OCR settings: press o" if pending.stale_ocr
             else "All text was read with the current OCR settings."),
        ]
        self.query_one("#models-info", Static).update("\n".join(lines))

    def action_preview(self, what: str):
        if self.busy:
            return
        self._request += 1
        self.busy, self.armed = True, None
        self.query_one("#outcome", Static).update("Working out what would change…")
        if what == "reembed":
            fn = functools.partial(self.core.reembed, dry_run=True)
        else:
            fn = functools.partial(self.core.index, redo_ocr_options(), dry_run=True)
        self.run_task(f"preview-{what}", self._request, fn)

    def action_run(self):
        if self.busy or self.armed is None:
            return
        what, cancel = self.armed, CancelToken()
        if what == "reembed":
            fn, doing = functools.partial(self.core.reembed, jobs=default_jobs(), cancel=cancel), "re-embedding"
        else:
            fn, doing = functools.partial(self.core.index, redo_ocr_options(), cancel=cancel), "redoing OCR text"
        if not self.run_task(f"run-{what}", self._request + 1, fn, with_progress=True, write=doing):
            return  # the preview stays armed: enter again once the other write is done
        self.armed = None
        self._request += 1
        self.busy = True
        self._cancel = cancel
        self.query_one("#bar", ProgressBar).update(total=None, progress=0)
        self.query_one("#outcome", Static).update("Running…")

    def action_cancel(self):
        if self._cancel is not None:
            self._cancel.cancel()
            self.query_one("#outcome", Static).update("Cancelling…")

    def on_unmount(self):
        if self._cancel is not None:
            self._cancel.cancel()

    def on_task_progress(self, message: TaskProgress):
        if message.request != self._request:
            return
        event = message.event
        self.app.index_progressed(event)  # redoing OCR text is an index run
        bar = self.query_one("#bar", ProgressBar)
        if event.stage in (Stage.ANALYSE, Stage.REEMBED):
            bar.update(total=max(event.total, 1), progress=event.current)
        if self._cancel is not None and not self._cancel.cancelled:
            self.query_one("#outcome", Static).update(progress_text(event))

    def on_task_finished(self, message: TaskFinished):
        if message.kind == "load":
            self._show_info(*message.result)
            return
        if message.request != self._request:
            return
        self.busy = False
        outcome = self.query_one("#outcome", Static)
        kind, result = message.kind, message.result
        if kind == "preview-reembed":
            lines = describe_reembed(result)
            if lines:
                self.armed = "reembed"
                outcome.update("Preview: nothing has been written.\n" + "\n".join(lines) + "\n\nPress enter to run it.")
            else:
                outcome.update("Nothing to re-embed: the index already uses the configured model "
                               "(or has no embeddings yet).")
        elif kind == "preview-ocr":
            text, runnable = describe_redo_ocr_preview(result.plan)
            self.armed = "ocr" if runnable else None
            outcome.update(text)
        else:
            self._cancel = None
            if kind == "run-reembed":
                outcome.update(
                    "\n".join(describe_reembed(result))
                    or "Nothing to re-embed: the index already uses the configured model.")
            else:
                outcome.update(summarize_index(result, keep_missing=True))
            self.query_one("#bar", ProgressBar).update(total=100, progress=0 if result.cancelled else 100)
            self.run_task("load", 0, functools.partial(load_models, self.core))

    def on_task_failed(self, message: TaskFailed):
        if message.kind == "load":
            self.query_one("#models-info", Static).update(str(message.error))
            return
        if message.request != self._request:
            return
        self.busy, self._cancel = False, None
        if isinstance(message.error, NoFoldersError):
            text = ("This profile lists no folders, so there is nothing to go through. Add \"folders\" to "
                    f"{message.error.settings_path}, or use the index screen (i) with “Redo text”.")
        else:
            text = f"That did not work: {message.error}"
        self.query_one("#outcome", Static).update(text)


# --------------------------------------------------------------------------- #
# profiles
# --------------------------------------------------------------------------- #

def describe_profiles(current: ShotSearch) -> list[tuple[str, str]]:
    """(name, one line about it) for every profile. Opens each index read-only for its size."""
    rows = []
    for name in (DEFAULT_PROFILE, *list_profiles()):
        try:
            other = current if name == current.profile.label else ShotSearch(
                models=current.models, profile=resolve_profile(name))
            try:
                rows.append((name, f"{other.stats().total} images  {other.db_path}"))
            finally:
                if other is not current:
                    other.close()
        except ShotsearchError as e:
            rows.append((name, str(e)))
    return rows


class ProfilesScreen(SubScreen):
    """Pick the profile to work in, or make a new one."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("n", "new", "New profile")]

    def compose(self) -> ComposeResult:
        yield Label("Profiles (enter switches; n makes a new one)")
        yield OptionList(id="profiles")
        yield Input(placeholder="Name of the new profile (letters, digits, . _ -), then enter", id="new-profile")
        yield from self.compose_status()

    def on_mount(self):
        self.query_one("#profiles", OptionList).focus()
        self.run_task("profiles", 0, functools.partial(describe_profiles, self.core))

    def on_task_finished(self, message: TaskFinished):
        options = self.query_one("#profiles", OptionList)
        options.clear_options()
        current = self.core.profile.label
        for name, about in message.result:
            options.add_option(Option(Content(plain(f"{'*' if name == current else ' '} {name:<16} {about}")), id=name))
        names = [name for name, _ in message.result]
        if current in names:
            options.highlighted = names.index(current)

    def action_new(self):
        self.query_one("#new-profile", Input).focus()

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected):
        if await self.app.switch_profile(event.option.id):
            self.dismiss()

    async def on_input_submitted(self, event: Input.Submitted):
        name = event.value.strip()
        if not name or self.app.refuse_while_writing("switching profile"):
            return
        try:
            create_profile(name)
        except ShotsearchError as e:
            self.notify(str(e), severity="error", markup=False)
            return
        if await self.app.switch_profile(name):
            self.dismiss()


# --------------------------------------------------------------------------- #
# messages
# --------------------------------------------------------------------------- #

class MessagesScreen(SubScreen):
    """What was printed or warned about while the TUI ran (it never reaches the terminal itself)."""

    def compose(self) -> ComposeResult:
        note = f" ({self.app.images_note})" if self.app.images_note else ""
        yield PlainStatic(f"Images: {self.app.images}{note}", id="images-note")
        text = "\n".join(self.app.captured) or "Nothing has been printed or warned about."
        yield TextArea(plain(text), read_only=True, id="messages")
        yield from self.compose_status()
