"""The Textual application: the main screen (search, results, preview) and what every screen shares."""
from __future__ import annotations

import functools
import os
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, cast

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.reactive import reactive
from textual.screen import Screen
from textual.widgets import Checkbox, Footer, Input, Select, Static

from shotsearch.common.overview import Overview, OverviewPacer, load_overview, lookup
from shotsearch.common.text import (
    DEFAULT_LIMIT,
    MODES,
    category_label,
    match_label,
    model_status_text,
    stats_text,
)
from shotsearch.core import (
    EmptyQueryError,
    ModelManager,
    ProgressEvent,
    SearchMode,
    SearchQuery,
    SearchResult,
    ShotSearch,
    ShotsearchError,
    resolve_profile,
)
from shotsearch.tui.images import RENDERERS, BaseImage, choose_renderer, decode_preview, ensure_full_colour
from shotsearch.tui.plain import PlainStatic, plain
from shotsearch.tui.results import ResultsList
from shotsearch.tui.screens import (
    CategoriesScreen,
    DetailScreen,
    IndexScreen,
    MessagesScreen,
    ModelsScreen,
    ProfilesScreen,
    StatusBar,
    open_folder,
)
from shotsearch.tui.workers import ModelStatusChanged, TaskEnded, TaskFailed, TaskFinished, Tasks, WriteDone

ALL_CATEGORIES = ""  # the category filter's "no filter" value
OpenProfile = Callable[[str | None], ShotSearch]


def load_preview(core: ShotSearch, path: str):
    return path, lookup(core, path), decode_preview(path, 900)


class MainScreen(Tasks, Screen):
    """Search bar on top, the results on the left, a preview of the highlighted one on the right."""

    BINDINGS: ClassVar[list[BindingType]] = [
        # priority: the app runs it before handing the following keys to whatever has focus, so
        # "/nixos" typed fast or pasted lands in the field (otherwise "i" would open the index screen)
        Binding("slash", "focus_search", "Search", key_display="/", priority=True),
        Binding("escape", "focus_results", "Results", show=False),
        Binding("y", "copy_path", "Copy path"),
        Binding("o", "open_folder", "Open folder"),
        Binding("i", "open('index')", "Index"),
        Binding("c", "open('categories')", "Categories"),
        Binding("m", "open('models')", "Models"),
        Binding("p", "open('profiles')", "Profiles"),
    ]

    def __init__(self):
        super().__init__()
        self._search_request = 0   # newest search; results of older ones are dropped
        self._preview_request = 0
        self._filling = False      # the filters are being filled by the program, not chosen by the user
        self._built = False        # on_mount has run: every widget below, down to the Select's own parts, exists
        self._early_categories: list[str] | None = None  # arrived before that; filled in on_mount

    def compose(self) -> ComposeResult:
        with Horizontal(id="searchbar"):
            yield Input(placeholder="Search text in images, or describe what they show", id="query")
            yield Select([(label, mode) for label, mode, _ in MODES], value=SearchMode.HYBRID, allow_blank=False,
                         id="mode")
            yield Checkbox("Whole words", id="whole-words",
                           tooltip="Match text only where each word of the query is a whole word. "
                                   "Otherwise Text also finds parts of words, Hybrid the starts of words.")
            yield Select([("All categories", ALL_CATEGORIES)], value=ALL_CATEGORIES, allow_blank=False, id="category")
            yield Input(value=str(DEFAULT_LIMIT), type="integer", id="limit")
        yield PlainStatic("", id="hits")
        with Horizontal(id="body"):
            yield ResultsList(self.app.images, id="results")
            with Vertical(id="preview"):
                yield RENDERERS[self.app.images](id="preview-image")
                yield PlainStatic("", id="preview-info")
        yield StatusBar("")
        yield Footer()

    def on_mount(self):
        # Start in the search field: typing searches at once. The one-letter keys (i, c, m, p, q, ...)
        # are text there; Esc moves to the list, where they work.
        self.query_one("#query", Input).focus()
        self._built = True
        if self._early_categories is not None:
            self._fill_categories(self._early_categories)
            self._early_categories = None

    @property
    def results(self) -> ResultsList:
        return self.query_one("#results", ResultsList)

    # -- the search bar ------------------------------------------------------- #

    def current_query(self) -> SearchQuery:
        limit = self.query_one("#limit", Input).value
        mode = self.query_one("#mode", Select).value
        category = self.query_one("#category", Select).value
        return SearchQuery(text=self.query_one("#query", Input).value.strip(),
                           mode=mode if isinstance(mode, SearchMode) else SearchMode.HYBRID,
                           category=category if isinstance(category, str) and category else None,
                           limit=max(1, int(limit)) if limit.strip().lstrip("-").isdigit() else DEFAULT_LIMIT,
                           whole_words=self.query_one("#whole-words", Checkbox).value)

    def set_categories(self, categories: list[str]):
        """Refill the filter (after indexing or recategorizing), keeping the choice if it still exists.

        The first overview can arrive while this screen is still being built: the Select may exist
        before its own parts do, and filling it then fails. Until on_mount has run, keep the list."""
        if not self._built:
            self._early_categories = categories
            return
        self._fill_categories(categories)

    def _fill_categories(self, categories: list[str]):
        select = self.query_one("#category", Select)
        current = select.value if isinstance(select.value, str) else ALL_CATEGORIES
        self._filling = True
        # category names come from categories.json: shown as they are, never read as markup, control
        # characters made visible (the value stays the real name)
        select.set_options([("All categories", ALL_CATEGORIES), *((Content(plain(name)), name) for name in categories)])
        select.value = current if current in categories else ALL_CATEGORIES
        self.call_after_refresh(self._filled)

    def _filled(self):
        self._filling = False

    def search(self):
        query = self.current_query()
        self._search_request += 1
        self.query_one("#hits", Static).update("Searching…")
        self.run_task("search", self._search_request, functools.partial(self.app.core.search, query))

    def has_query(self) -> bool:
        query = self.current_query()
        return bool(query.text or query.category)

    def on_input_submitted(self, event: Input.Submitted):
        self.search()
        self.results.focus()

    def on_select_changed(self, event: Select.Changed):
        if event.select.id == "mode":  # description search has no text to match
            self.query_one("#whole-words", Checkbox).disabled = event.value is SearchMode.SEMANTIC
        if not self._filling and self.has_query():  # the user picked another mode or category
            self.search()

    def on_checkbox_changed(self, event: Checkbox.Changed):
        if self.has_query():
            self.search()

    def profile_changed(self):
        """The app is on another index: nothing of the old one stays on screen."""
        self._search_request += 1
        self._preview_request += 1
        self.results.set_results([])
        self.results.invalidate_thumbnails()
        self.set_categories([])
        self.query_one("#hits", Static).update("")

    # -- results and preview -------------------------------------------------- #

    def on_task_finished(self, message: TaskFinished):
        if message.kind == "search":
            if message.request != self._search_request:
                return  # a newer search was started while this one ran
            results: list[SearchResult] = message.result
            self.results.set_results(results)
            self.query_one("#hits", Static).update(f"{len(results)} result(s)" if results else "No matches")
        elif message.kind == "preview":
            if message.request != self._preview_request:
                return  # another result was highlighted meanwhile
            path, record, image = message.result
            current = self.results.current
            if current is None or current.path != path:
                return
            self.query_one("#preview-image", BaseImage).image = image
            self.query_one("#preview-info", Static).update(self._preview_text(current, record, image is None))

    def on_task_failed(self, message: TaskFailed):
        if message.kind != "search" or message.request != self._search_request:
            return
        error = message.error
        if isinstance(error, EmptyQueryError):
            text = "Type a query or choose a category"
        elif isinstance(error, ShotsearchError):
            text = str(error)
        else:
            text = f"Search failed: {type(error).__name__}: {error}"
        self.query_one("#hits", Static).update(text)

    @staticmethod
    def _preview_text(result: SearchResult, record, unreadable: bool) -> str:
        lines = [result.path, f"{category_label(result)}  {match_label(result)}"]
        if unreadable:
            lines.append("The file is missing or cannot be read")
        if record is None:
            lines.append("No longer in the index")
        elif record.ocr_text:
            lines += ["", *record.ocr_text.splitlines()[:12]]
        return "\n".join(lines)

    def on_results_list_highlighted(self, message: ResultsList.Highlighted):
        self._preview_request += 1
        result = message.result
        if result is None:
            self.query_one("#preview-image", BaseImage).image = None
            self.query_one("#preview-info", Static).update("")
            return
        self.query_one("#preview-info", Static).update(self._preview_text(result, None, False).replace(
            "\nNo longer in the index", ""))
        self.run_task("preview", self._preview_request, functools.partial(load_preview, self.app.core, result.path))

    def on_results_list_activated(self, message: ResultsList.Activated):
        self.app.push_screen(DetailScreen(message.result))

    # -- actions -------------------------------------------------------------- #

    def action_focus_search(self):
        query = self.query_one("#query", Input)
        if query.has_focus:  # a "/" typed in the search text itself (the binding sees it first)
            query.insert_text_at_cursor("/")
            return
        self.set_focus(query)  # at once: the keys right behind it must already go to the field
        query.action_end()

    def action_focus_results(self):
        self.results.focus()

    def action_copy_path(self):
        result = self.results.current
        if result is not None:
            self.app.copy_to_clipboard(result.path)
            self.notify("Copied path", markup=False)

    def action_open_folder(self):
        result = self.results.current
        if result is None:
            self.notify("No result highlighted", markup=False)
        else:
            open_folder(self.app, result.path)

    def action_open(self, what: str):
        screens = {"index": IndexScreen, "categories": CategoriesScreen, "models": ModelsScreen,
                   "profiles": ProfilesScreen}
        self.app.push_screen(screens[what]())


class ShotSearchApp(Tasks, App):
    """Holds the index (`core`), the status line's text and what the screens share."""

    ENABLE_COMMAND_PALETTE = False
    CSS_PATH = "app.tcss"
    TITLE = "shotsearch"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "quit", "Quit"),
        Binding("exclamation_mark", "messages", "Messages", key_display="!"),
    ]

    status_text = reactive("")

    def __init__(self, core: ShotSearch, *, open_profile: OpenProfile | None = None, images: str = "auto",
                 images_note: str = ""):
        super().__init__()
        self.core = core
        self.images = images if images in RENDERERS else "auto"
        self.images_note = images_note  # why this renderer: shown on the messages screen
        self.overview: Overview | None = None
        self.captured: list[str] = []          # what was printed or warned about while the app ran
        self._open_profile = open_profile
        self._opened: list[ShotSearch] = []    # cores this app opened itself (profile switches), to close
        self._overview_request = 0
        self.overview_pacer = OverviewPacer()
        self._model_status = core.models.status
        self._unsubscribe: Callable[[], None] | None = None
        self.writing: str | None = None        # what the running write does ("indexing"), None: no write
        self._write_token = 0
        self._task_count = 0
        self._running_tasks: set[int] = set()  # started by run_task, thread not yet done
        self._retiring: list[tuple[set[int], ShotSearch]] = []  # an index switched away from, closed once
                                                                # the tasks that were running then have ended

    def notify(self, message: str, *, title: str = "", markup: bool = False, **kwargs) -> None:
        """Notifications show paths and errors: never markup, control characters made visible (see
        tui.plain). Screens' and widgets' notify() come here too."""
        super().notify(plain(message), title=plain(title), markup=False, **kwargs)

    def get_default_screen(self) -> Screen:
        return MainScreen()

    @property
    def main(self) -> MainScreen:
        return cast(MainScreen, self.screen_stack[0])  # get_default_screen

    def on_mount(self):
        self.begin_capture_print(self)  # prints and warnings must never reach the terminal under the UI
        # the model manager calls back on whichever thread loads a model: re-post it as a message
        self._unsubscribe = self.core.models.subscribe(self._on_model_status)
        self._update_status()
        self.refresh_overview()

    def on_unmount(self):
        if self._unsubscribe is not None:
            self._unsubscribe()
        cores = [*self._opened, *(core for _, core in self._retiring)]
        self._opened.clear()
        self._retiring.clear()
        if self.tasks_left_running():
            return  # see tasks_left_running: the process ending releases them
        for core in cores:
            core.close()

    def tasks_left_running(self) -> bool:
        """A task's thread may still be inside a query. Closing an index then is unsafe: closing a
        connection while another thread is in a query on it is undefined, and crashed Python (a
        segfault at exit). At exit the indexes are then left open, and the process ending releases
        them. Errs on the side of "running": a task that ended just before the app stopped counts."""
        return bool(self._running_tasks)

    def _on_model_status(self, status):
        self.post_message(ModelStatusChanged(status))

    # -- status line ---------------------------------------------------------- #

    def refresh_overview(self):
        """Reload the index stats and the category list (start-up, after indexing or recategorizing)."""
        self._overview_request += 1
        self.run_task("overview", self._overview_request, functools.partial(load_overview, self.core))

    def index_progressed(self, event: ProgressEvent):
        """An index run reports progress (the screens that start one pass it on)."""
        if self.overview_pacer.due(event):
            self.refresh_overview()  # what the run has written so far

    def index_changed(self):
        """A run wrote to the index: files may have changed under the same path."""
        self.main.results.invalidate_thumbnails()
        self.refresh_overview()
        if self.main.has_query():
            self.main.search()

    def _update_status(self):
        parts = [f"profile {self.core.profile.label}"] if not self.core.profile.is_default else []
        parts.append(stats_text(self.overview) if self.overview else "…")
        parts.append(model_status_text(self._model_status))
        if self.writing:
            parts.append(f"{self.writing}…")
        self.status_text = "  │  ".join(parts)

    # -- writes ----------------------------------------------------------------- #

    def begin_write(self, what: str) -> int | None:
        """Take the write slot for `what` ("indexing") and return its token, or say why not and
        return None. One write at a time: two writers would wait on each other's locks and fail
        with "database is locked", or one would miss what the other wrote. Use Tasks.run_task(write=…)."""
        if self.refuse_while_writing(what):
            return None
        self._write_token += 1
        self.writing = what
        self._update_status()
        return self._write_token

    def refuse_while_writing(self, what: str) -> bool:
        """If a write is running, say that `what` has to wait for it and return True."""
        if self.writing is None:
            return False
        self.notify(f"Wait until {self.writing} has finished (or cancel it) before {what}.",
                    severity="warning", markup=False)
        return True

    def on_write_done(self, message: WriteDone):
        """A write's thread has ended. Its screen may be gone by now (leaving it cancels the run,
        which still writes what it has done), so the app refreshes what depends on the index."""
        if message.token == self._write_token:
            self.writing = None
            self._update_status()
        self.index_changed()

    def on_task_finished(self, message: TaskFinished):
        if message.kind == "overview" and message.request == self._overview_request:
            self.overview = message.result
            self.main.set_categories(self.overview.categories)
            self._update_status()

    def on_task_failed(self, message: TaskFailed):
        if message.kind == "overview" and message.request == self._overview_request:
            self.status_text = f"index unreadable: {message.error}"

    def on_model_status_changed(self, message: ModelStatusChanged):
        self._model_status = message.status
        self._update_status()

    def on_print(self, event: events.Print):
        text = event.text.strip()
        if text:
            self.add_message(text, warn=event.stderr)

    def add_message(self, text: str, *, warn: bool = False):
        """Keep `text` for the messages screen; `warn` also shows it briefly."""
        self.captured.append(text)
        del self.captured[:-500]
        if warn:
            self.notify(text[:300], severity="warning", title="Message (see !)", markup=False)

    def opener_finished(self, folder: str, output: str, code: int | None):
        """What xdg-open printed for `folder`, and its exit status (None: still running)."""
        if output:
            self.add_message(f"xdg-open {folder}:\n{output}")
        if code:
            self.notify(f"Could not open {folder}: xdg-open exited with status {code}"
                        + (" (output: see !)" if output else ""), severity="error", markup=False)
        elif output:
            self.notify(f"xdg-open printed something for {folder} (see !)", severity="warning", markup=False)

    def action_messages(self):
        self.push_screen(MessagesScreen())

    # -- profiles ------------------------------------------------------------- #

    def task_started(self) -> int:
        """Tasks.run_task registers each task here, on this thread, before its worker starts."""
        self._task_count += 1
        self._running_tasks.add(self._task_count)
        return self._task_count

    def on_task_ended(self, message: TaskEnded):
        self._running_tasks.discard(message.task_id)
        for entry in list(self._retiring):
            waiting, core = entry
            waiting.discard(message.task_id)
            if not waiting:
                self._retiring.remove(entry)
                core.close()

    async def switch_profile(self, name: str | None) -> bool:
        """Put the app on another profile at once. Work still running on the old index is not waited
        for (a model load takes seconds, minutes when downloaded): its results are dropped by request
        id, and the old index is closed once those tasks have ended. A task whose screen was closed
        before its thread started never reports: that index is then closed when the app ends."""
        if self._open_profile is None:
            self.notify("Profiles cannot be switched in this session", severity="error", markup=False)
            return False
        if self.refuse_while_writing("switching profile"):
            return False  # it would go on writing to the profile being left: finish or cancel it first
        try:
            core = self._open_profile(name)
        except ShotsearchError as e:
            self.notify(str(e), severity="error", markup=False)
            return False
        self._overview_request += 1
        old, self.core = self.core, core
        self._opened.append(core)
        if old in self._opened:
            self._opened.remove(old)
            if self._running_tasks:
                self._retiring.append((set(self._running_tasks), old))
            else:
                old.close()
        self.overview = None
        self.main.profile_changed()
        self._update_status()
        self.refresh_overview()
        return True


def run(db_path: Path | None = None, device: str | None = None, profile: str | None = None,
        images: str | None = None) -> int:
    """Start the TUI. Raises ShotsearchError (before anything is drawn) if the profile cannot be opened."""
    models = ModelManager()  # shared by every profile opened: models stay loaded across a switch

    def open_profile(name: str | None, db: Path | None = None) -> ShotSearch:
        core = ShotSearch(db, models=models, profile=resolve_profile(name))
        models.set_device(device or core.settings().device)
        return core

    core = open_profile(profile, db_path)
    renderer, note = choose_renderer(images or os.environ.get("SHOTSEARCH_TUI_IMAGES") or "auto")
    note += ensure_full_colour(renderer)  # before the app exists: Textual picks its colours then
    app = ShotSearchApp(core, open_profile=open_profile, images=renderer, images_note=note)
    try:
        app.run()
    finally:
        if not app.tasks_left_running():
            core.close()
    return app.return_code or 0
