"""The Textual frontend, driven headless with Pilot and the stub models."""
import asyncio
import os
from pathlib import Path

import pytest
from conftest import StubEmbedder, Stubs, make_image

pytest.importorskip("textual")
pytest.importorskip("textual_image")

from textual.widgets import Input, Static

from shotsearch.core import IndexOptions, SearchMode, SearchQuery, ShotSearch
from shotsearch.tui import ShotSearchApp
from shotsearch.tui.images import BaseImage
from shotsearch.tui.screens import DetailScreen, IndexScreen

SIZE = (140, 45)


def drive(scenario):
    """Run an async test body to completion (no async pytest plugin needed), then wait for the task
    threads it started: the fixtures close the index after the test, which is safe only once no
    thread can be in a query on it (the app itself leaves an index open at exit while tasks run)."""
    asyncio.run(scenario())
    join_task_threads()


def join_task_threads(timeout=10.0):
    import threading
    for thread in threading.enumerate():
        if thread.name.startswith("shotsearch-"):
            thread.join(timeout)
            assert not thread.is_alive(), f"{thread.name} still running"


async def until(pilot, condition, timeout=5.0):
    """Let the app run until `condition()` holds: results arrive from worker threads."""
    waited = 0.0
    while not condition():
        await pilot.pause(0.02)
        waited += 0.02
        assert waited < timeout, "timed out waiting for the app"


def static_text(screen, selector) -> str:
    return str(screen.query_one(selector, Static).content)


@pytest.fixture
def indexed(app, pics):
    """The five pictures, indexed by "an earlier run" with its own models, so this session starts with none loaded."""
    earlier = ShotSearch(app.db_path, models=Stubs().manager(), categories_path=app.categories_path,
                         settings_path=app.settings_path)
    earlier.index(IndexOptions(paths=[pics]))
    earlier.close()
    return app


async def search(pilot, text, mode=None):
    app = pilot.app
    if mode is not None:
        from textual.widgets import Select
        app.main.query_one("#mode", Select).value = mode
        await pilot.pause(0.05)
    await pilot.press("slash")
    query = app.main.query_one("#query", Input)
    query.value = text
    hits = app.main._search_request
    await pilot.press("enter")
    await until(pilot, lambda: app.main._search_request > hits and "Searching" not in static_text(app.main, "#hits"))


def test_search_fills_the_list_and_the_preview_follows_the_cursor(indexed, pics):
    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            assert "5 images" in app.status_text and "Model: not loaded" in app.status_text
            await search(pilot, "red")
            results = app.main.results
            assert len(results.results) == 5 and static_text(app.main, "#hits") == "5 result(s)"
            assert {Path(r.path).name for r in results.results[:3]} == {"red1.png", "red2.png", "red3.png"}
            assert results.has_focus and "Model: ready" in app.status_text
            first = results.current
            assert first is not None
            await until(pilot, lambda: first.path in static_text(app.main, "#preview-info"))
            await pilot.press("down")
            assert results.cursor == 1
            second = results.current
            assert second is not None
            await until(pilot, lambda: second.path in static_text(app.main, "#preview-info")
                        and "picture" in static_text(app.main, "#preview-info"))  # the OCR text arrived too
            await pilot.press("k")
            assert results.cursor == 0
    drive(scenario)


def test_task_threads_close_their_connections_when_done(indexed, pics):
    """Every task runs on a new thread, and the index keeps a connection per thread: a long session
    left one open for each thread that had ever used it (where thread ids are not reused soon)."""
    import threading

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            await search(pilot, "red")
            await until(pilot, lambda: app.main.results.current is not None and app.main.results.current.path
                        in static_text(app.main, "#preview-info"))
            await until(pilot, lambda: not app.tasks_left_running())
            assert {thread for thread, _ in indexed.db._connections} <= {threading.get_ident()}
    drive(scenario)


SCREEN_KEYS = {"i": "IndexScreen", "m": "ModelsScreen", "c": "CategoriesScreen", "p": "ProfilesScreen",
               "exclamation_mark": "MessagesScreen"}


def test_every_screen_opens_and_shows_the_status_line_above_the_footer(indexed):
    """Each screen must start (a pushed screen that never starts hangs the app) and show the
    status line on its own row: Footer is docked to the bottom and would cover a docked status line."""
    from textual.widgets import Footer

    from shotsearch.tui.screens import StatusBar

    def check_bars(app):
        status, footer = app.screen.query_one(StatusBar), app.screen.query_one(Footer)
        assert status.region.height == 1 and footer.region.height == 1
        assert status.region.bottom == footer.region.y  # directly above, not underneath
        assert "4 images" in str(status.content) or "5 images" in str(status.content)

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            check_bars(app)
            await search(pilot, "red")
            await pilot.press("enter")  # details of the highlighted result
            await until(pilot, lambda: isinstance(app.screen, DetailScreen))
            check_bars(app)
            await pilot.press("escape")
            for key, name in SCREEN_KEYS.items():  # straight from the details, as in the reported hang
                await pilot.press(key)
                await until(pilot, lambda name=name: type(app.screen).__name__ == name)
                await pilot.pause(0.05)
                check_bars(app)
                await pilot.press("escape")
                await until(pilot, lambda: app.screen is app.main)
    drive(scenario)


def test_tui_classes_do_not_shadow_textual_attributes():
    """Defining a name Textual already uses on App/Screen/Widget breaks it silently: a screen with an
    `is_running()` method was never started (the app hung), one with `query()` broke focus handling."""
    import ast
    import inspect

    import shotsearch.tui.app
    import shotsearch.tui.results
    import shotsearch.tui.screens
    import shotsearch.tui.workers

    hooks = {"compose", "render", "BINDINGS", "CSS_PATH", "DEFAULT_CSS", "TITLE", "ENABLE_COMMAND_PALETTE",
             "get_default_screen", "__init__",
             "notify"}  # ShotSearchApp.notify: on purpose, makes control characters visible, then calls Textual's
    clashes = []
    for module in (shotsearch.tui.app, shotsearch.tui.results, shotsearch.tui.screens, shotsearch.tui.workers):
        for node in ast.parse(inspect.getsource(module)).body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [b for b in getattr(module, node.name).__mro__[1:] if b.__module__.startswith("textual")]
            if not bases:
                continue

            def on_bases(name, bases=bases):
                return next((vars(b)[name] for b in bases if name in vars(b)), None)

            for item in node.body:
                defined = []
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    defined = [item.name]
                elif isinstance(item, ast.Assign):
                    defined = [t.id for t in item.targets if isinstance(t, ast.Name)]
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    defined = [item.target.id]
                for name in defined:
                    if name not in hooks and not name.startswith(("on_", "action_", "watch_")) and on_bases(name):
                        clashes.append(f"{node.name}.{name}")
                for sub in ast.walk(item):  # self.x = ... is fine only for a settable Textual property
                    if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Store) and \
                            isinstance(sub.value, ast.Name) and sub.value.id == "self":
                        existing = on_bases(sub.attr)
                        if existing is not None and not (isinstance(existing, property) and existing.fset):
                            clashes.append(f"{node.name}.{sub.attr} (assigned)")
    assert clashes == []


# --------------------------------------------------------------------------- #
# details, copy, open
# --------------------------------------------------------------------------- #

def fake_opener(tmp_path, monkeypatch, body: str = "") -> Path:
    """Put a stand-in `xdg-open` first on PATH: it records its argument, then runs `body`.
    Returns the file it records into."""
    folder = tmp_path / "opener"
    folder.mkdir()
    script = folder / "xdg-open"
    script.write_text(f'#!/bin/sh\necho "$1" >> "{folder}/opened"\n{body}\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder / "opened"


def notes(app) -> list[tuple[str, str]]:
    return [(n.message, n.severity) for n in app._notifications]


def stale_ocr(app) -> int | None:
    """Images whose text came from other OCR settings, as the status line knows it; None: not loaded yet."""
    overview = app.overview
    return overview.pending.stale_ocr if overview is not None and overview.pending is not None else None


def test_details_copy_and_open(indexed, pics, tmp_path, monkeypatch):
    opened = fake_opener(tmp_path, monkeypatch)

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await search(pilot, "green picture", SearchMode.TEXT)
            assert [Path(r.path).name for r in app.main.results.results] == ["green.png"]
            await pilot.press("y")  # on the main screen: copies the highlighted result's path
            assert app.clipboard == str(pics / "green.png")
            await pilot.press("o")
            await until(pilot, lambda: opened.exists())
            assert opened.read_text() == f"{pics}\n"  # the folder, not the file

            await pilot.press("enter")
            await until(pilot, lambda: isinstance(app.screen, DetailScreen))
            screen = app.screen
            assert isinstance(screen, DetailScreen)
            await until(pilot, lambda: screen.text == "green picture")
            from textual.widgets import TextArea
            assert screen.query_one("#detail-text", TextArea).text == "green picture"
            assert screen.query_one("#detail-text", TextArea).read_only
            info = static_text(screen, "#detail-info")
            assert str(pics / "green.png") in info and "Category: greenish 1.00" in info and "8×8" in info
            await until(pilot, lambda: screen.query_one("#detail-image", BaseImage).image is not None)
            await pilot.press("t")
            assert app.clipboard == "green picture"
            await pilot.press("y")
            assert app.clipboard == str(pics / "green.png")
            await pilot.press("o")
            await until(pilot, lambda: opened.read_text().count("\n") == 2)
            assert opened.read_text() == f"{pics}\n{pics}\n"
            await pilot.press("escape")
            assert app.screen is app.main
    drive(scenario)


def test_open_folder_says_what_happens(indexed, pics, tmp_path, monkeypatch):
    """xdg-open exits 0 even when the program it starts fails, so `o` says at once that it is
    opening the folder, and what the opener prints goes to the messages screen (!)."""
    from textual.widgets import TextArea

    opened = fake_opener(tmp_path, monkeypatch, 'echo "no handler for $1" >&2\nexit 4')

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("escape", "o")  # from the search field to the list; nothing searched yet
            assert notes(app)[-1] == ("No result highlighted", "information")

            await search(pilot, "green picture", SearchMode.TEXT)
            await pilot.press("o")
            assert (f"Opening {pics}", "information") in notes(app)
            await until(pilot, lambda: notes(app)[-1][1] == "error")
            assert notes(app)[-1][0] == f"Could not open {pics}: xdg-open exited with status 4 (output: see !)"
            assert app.captured[-1] == f"xdg-open {pics}:\nno handler for {pics}"
            screen = await open_screen(pilot, "exclamation_mark", "MessagesScreen")
            assert f"no handler for {pics}" in screen.query_one("#messages", TextArea).text
            await pilot.press("escape")

            monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))  # no xdg-open at all
            await pilot.press("o")
            assert notes(app)[-1][1] == "error"
            assert notes(app)[-1][0].startswith("Could not run xdg-open:")
        assert opened.read_text() == f"{pics}\n"
    drive(scenario)


def test_a_quiet_opener_that_keeps_running_does_not_hold_up_the_tui(indexed, pics, tmp_path, monkeypatch):
    """A file manager (or kitty) that stays open: the TUI only says it is opening the folder."""
    import time

    opened = fake_opener(tmp_path, monkeypatch, "sleep 3")
    monkeypatch.setattr("shotsearch.tui.screens.OPENER_WATCH_SECONDS", 0.5)

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await search(pilot, "green picture", SearchMode.TEXT)
            start = time.monotonic()
            await pilot.press("o")
            assert time.monotonic() - start < 1
            await until(pilot, lambda: opened.exists())
            await pilot.pause(1.0)  # past the watch time: nothing printed, nothing to report
            assert notes(app)[-1] == (f"Opening {pics}", "information")
            assert app.captured == []
    drive(scenario)


def test_categories_that_arrive_before_the_main_screen_is_built_are_kept(indexed, monkeypatch):
    """The first overview is loaded from the app's on_mount, on a worker thread, while the main
    screen is still being built. If it arrived before the category filter was complete, filling
    the filter failed (NoMatches); now the list is kept and filled in once the screen is built."""
    from textual.widgets import Select

    original = ShotSearchApp.on_mount

    def overview_at_once(self):
        original(self)
        self.main.set_categories(["early"])  # the overview "arrives" before the screen is built

    monkeypatch.setattr(ShotSearchApp, "on_mount", overview_at_once)
    monkeypatch.setattr(ShotSearchApp, "refresh_overview", lambda self: None)  # only the early one

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.1)
            select = app.main.query_one("#category", Select)
            assert [value for _, value in select._options] == ["", "early"]
    drive(scenario)


def test_search_modes_categories_and_errors(indexed):
    from textual.widgets import Select

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            category = app.main.query_one("#category", Select)
            assert [o[1] for o in category._options] == ["", "bluish", "greenish", "reddish"]
            app.main.query_one("#mode", Select).value = SearchMode.TEXT
            await search(pilot, "nomatchhere")
            assert static_text(app.main, "#hits") == "No matches" and app.main.results.results == []
            assert "Model: not loaded" in app.status_text  # text search needs no model

            await search(pilot, "")
            assert static_text(app.main, "#hits") == "Type a query or choose a category"
            category.value = "bluish"  # picking a category searches at once
            await until(pilot, lambda: [Path(r.path).name for r in app.main.results.results] == ["blue.png"])
    drive(scenario)


def test_whole_words_searches_again_and_is_off_for_description_search(indexed):
    from textual.widgets import Checkbox, Select

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            box = app.main.query_one("#whole-words", Checkbox)
            await search(pilot, "pict", SearchMode.TEXT)  # inside "picture"
            assert len(app.main.results.results) == 5
            await pilot.click("#whole-words")  # searches at once
            await until(pilot, lambda: static_text(app.main, "#hits") == "No matches")
            assert box.value and app.main.current_query().whole_words
            app.main.query_one("#mode", Select).value = SearchMode.SEMANTIC
            await until(pilot, lambda: box.disabled)  # description search has no text to match
            app.main.query_one("#mode", Select).value = SearchMode.HYBRID
            await until(pilot, lambda: not box.disabled)
    drive(scenario)


def test_a_stale_search_result_is_ignored(indexed):
    from shotsearch.tui.workers import TaskFinished

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await search(pilot, "green picture", SearchMode.TEXT)
            older = app.main._search_request - 1
            app.main.on_task_finished(TaskFinished("search", older, indexed.search(SearchQuery("red"))))
            assert [Path(r.path).name for r in app.main.results.results] == ["green.png"]
    drive(scenario)


def test_refilling_the_category_filter_does_not_search_again(indexed):
    """The filter is refilled whenever the stats reload; only the user changing it may start a search."""
    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            await search(pilot, "green picture", SearchMode.TEXT)
            requests = app.main._search_request
            for _ in range(3):
                app.refresh_overview()
                await pilot.pause(0.2)
            assert app.main._search_request == requests
            assert [Path(r.path).name for r in app.main.results.results] == ["green.png"]
    drive(scenario)


# --------------------------------------------------------------------------- #
# many results
# --------------------------------------------------------------------------- #

def test_only_visible_rows_get_thumbnails(app, tmp_path):
    from shotsearch.core import SearchResult

    folder = tmp_path / "many"
    results = [SearchResult(i, str(make_image(folder / f"{i:03}.png", "red", (4 + i % 30, 4 + i // 30))),
                            "reddish", 0.9, 0.01, None, "") for i in range(500)]

    async def scenario():
        tui = ShotSearchApp(app)
        async with tui.run_test(size=SIZE) as pilot:
            listing = tui.main.results
            listing.set_results(results)
            listing.focus()
            await pilot.pause(0.2)
            rows = listing.visible_rows
            assert 0 < rows < 20 and listing.thumbnail_requests == rows  # a screenful, not 500
            await pilot.press("pagedown")
            await pilot.pause(0.1)
            assert listing.thumbnail_requests <= 2 * rows + 1
            await pilot.press("end")
            await pilot.pause(0.1)
            assert listing.cursor == 499 and listing.top == 500 - rows
            assert listing.thumbnail_requests <= 3 * rows + 1
            for _ in range(rows + 2):  # scrolling back up one row at a time reuses the cached ones
                await pilot.press("up")
            before = listing.thumbnail_requests
            await pilot.press("end")
            await pilot.pause(0.1)
            assert listing.thumbnail_requests == before
            assert len(listing.children) == rows  # row widgets are reused, never one per result
    drive(scenario)


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #

async def open_screen(pilot, key, cls_name):
    app = pilot.app
    if app.screen is app.main and app.focused is app.main.query_one("#query", Input):
        await pilot.press("escape")  # the letter keys are text in the search field: to the list first
    await pilot.press(key)
    await until(pilot, lambda: type(pilot.app.screen).__name__ == cls_name)
    await pilot.pause(0.05)
    return pilot.app.screen


def test_dry_run_index_shows_progress_and_a_summary_and_writes_nothing(app, tmp_path, monkeypatch):
    from textual.widgets import Input, ProgressBar, Switch

    seen = []
    original = IndexScreen.on_task_progress  # Textual finds handlers on the class

    def recording(self, message):
        seen.append(message.event)
        original(self, message)

    monkeypatch.setattr(IndexScreen, "on_task_progress", recording)

    folder = tmp_path / "shots"
    for i in range(120):  # the scan reports progress every 50 files
        make_image(folder / f"{i:03}.png", "red", (4 + i % 12, 4 + i // 12))

    async def scenario():
        tui = ShotSearchApp(app)
        async with tui.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "i", "IndexScreen")
            assert screen.query_one("#bar", ProgressBar).total == 100  # idle: empty, not "busy"
            assert pilot.app.focused is screen.query_one("#folder", Input)
            screen.query_one("#folder", Input).value = str(folder)
            screen.query_one("#dry", Switch).value = True
            await pilot.click("#start")
            await until(pilot, lambda: screen.report is not None)
            assert screen.report.dry_run and len(screen.report.plan.analyse) == 120
            assert [e.current for e in seen] == [50, 100]
            summary = static_text(screen, "#summary")
            assert summary.startswith("Dry run") and "   120 to analyse (new or changed)" in summary
            assert "     0 excluded folders skipped" in summary  # shown even when there are none
            assert not screen.indexing() and not screen.query_one("#start").disabled
            assert not app.db_path.exists()  # nothing written, not even an empty index
    drive(scenario)


def test_index_run_and_cancel(app, pics, stubs, tmp_path):
    import threading as _threading

    from textual.widgets import Input

    folder = tmp_path / "shots"
    for i in range(12):
        make_image(folder / f"{i:02}.png", "red", (4 + i, 4))
    started, release = _threading.Event(), _threading.Event()

    def slow_ocr(self, image):
        started.set()
        release.wait(5)
        return "text", 0.9

    async def scenario():
        tui = ShotSearchApp(app)
        async with tui.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "i", "IndexScreen")
            screen.query_one("#folder", Input).value = str(pics)
            await pilot.press("enter")  # enter in the folder field starts
            await until(pilot, lambda: screen.report is not None)
            assert screen.report.analysed == 5 and static_text(screen, "#summary").startswith("Done. Analysed 5")
            await until(pilot, lambda: "5 images" in tui.status_text)  # the status line followed

            stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})
            previous = screen.report
            screen.query_one("#folder", Input).value = str(folder)
            await pilot.click("#start")
            await until(pilot, started.is_set)
            await pilot.press("ctrl+x")
            assert static_text(screen, "#current") == "Cancelling…" and screen.query_one("#cancel").disabled
            release.set()
            await until(pilot, lambda: screen.report is not previous)
            assert screen.report.cancelled and screen.report.analysed == 0
            assert static_text(screen, "#summary").startswith("Cancelled. 0 of 12 image(s)")
            assert app.stats().total == 5
    drive(scenario)


def test_status_line_and_categories_follow_an_index_run_as_it_goes(app, monkeypatch, tmp_path):
    import threading as _threading

    from textual.widgets import Select

    folder = tmp_path / "shots"
    for i in range(20):  # two batches
        make_image(folder / f"{i:02}.png", ("red", "green", "blue")[i % 3], (4 + i, 4))
    real, calls, release = StubEmbedder.images, [], _threading.Event()

    def images(self, ims):
        calls.append(1)
        if len(calls) == 2:  # the second batch, its text read: the first one is written by now
            release.wait(5)
        return real(self, ims)

    monkeypatch.setattr(StubEmbedder, "images", images)

    async def scenario():
        tui = ShotSearchApp(app)
        tui.overview_pacer.seconds = 0  # not every few seconds: on every image
        async with tui.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "i", "IndexScreen")
            screen.query_one("#folder", Input).value = str(folder)
            await pilot.press("enter")
            await until(pilot, lambda: "16 images" in tui.status_text)
            assert screen.indexing()
            assert len(tui.main.query_one("#category", Select)._options) == 4
            release.set()
            await until(pilot, lambda: screen.report is not None)
            await until(pilot, lambda: "20 images" in tui.status_text)
    drive(scenario)


def test_leaving_the_index_screen_cancels_a_run(app, stubs, tmp_path):
    import threading as _threading

    from textual.widgets import Input

    folder = tmp_path / "shots"
    for i in range(20):
        make_image(folder / f"{i:02}.png", "red", (4 + i, 4))
    started, release, calls = _threading.Event(), _threading.Event(), []

    def slow_ocr(self, image):
        calls.append(1)
        started.set()
        release.wait(5)
        return "text", 0.9

    stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})

    async def scenario():
        tui = ShotSearchApp(app)
        async with tui.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "i", "IndexScreen")
            screen.query_one("#folder", Input).value = str(folder)
            await pilot.click("#start")
            await until(pilot, started.is_set)
            await pilot.press("escape")  # first escape cancels the run
            assert screen._cancel is not None and screen._cancel.cancelled and tui.screen is screen
            release.set()
            await until(pilot, lambda: not screen.indexing())
            await pilot.press("escape")  # the second leaves
            await until(pilot, lambda: tui.screen is tui.main)
            done = len(calls)
            await pilot.pause(0.2)
            assert len(calls) == done < 20
    drive(scenario)


# --------------------------------------------------------------------------- #
# categories, models, profiles
# --------------------------------------------------------------------------- #

def test_category_names_with_colons_survive_the_text_editor():
    from shotsearch.common.categories import (
        categories_from_text,
        categories_to_text,
        names_not_editable_as_text,
    )

    categories = {"type:meme": "a meme: text over a picture", "a:": "x", "plain": "a: b: c"}
    assert categories_from_text(categories_to_text(categories)) == categories
    assert categories_from_text("name:prompt\nother : spaced") == {"name": "prompt", "other": "spaced"}
    assert names_not_editable_as_text(categories) == []
    assert names_not_editable_as_text({"a: b": "x", "c:d": "y"}) == ["a: b"]


def test_the_categories_screen_says_which_names_it_cannot_edit(indexed):
    import json

    indexed.categories_path.write_text(json.dumps({"memes: cats": "a cat meme", "other": "anything else"}))

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "c", "CategoriesScreen")
            assert static_text(screen, "#outcome").startswith(
                "“memes: cats”: a name with “: ” in it cannot be edited here")
    drive(scenario)


def test_categories_preview_is_a_dry_run_then_apply(indexed):
    import json

    from textual.widgets import TextArea

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            screen = await open_screen(pilot, "c", "CategoriesScreen")
            editor = screen.query_one("#categories", TextArea)
            assert editor.text == "reddish: a red picture\ngreenish: a green picture\nbluish: a blue picture"
            original = indexed.categories_path.read_text()
            editor.load_text("warm: a red picture\ngreenish: a green picture\nbluish: a blue picture")
            await pilot.press("ctrl+p")
            await until(pilot, lambda: "would change category" in static_text(screen, "#outcome"))
            text = static_text(screen, "#outcome")
            assert text.startswith("Preview: nothing has been written.") and "  reddish -> warm: 3" in text
            assert indexed.categories_path.read_text() == original

            editor.load_text("broken line without a colon")
            await pilot.press("ctrl+p")
            assert static_text(screen, "#outcome") == "Line 1 needs the form “name: prompt”."

            editor.load_text("warm: a red picture\ngreenish: a green picture\nbluish: a blue picture")
            await pilot.press("ctrl+s")
            await until(pilot, lambda: "changed category" in static_text(screen, "#outcome"))
            assert "3 of 5 image(s) changed category." in static_text(screen, "#outcome")
            assert json.loads(indexed.categories_path.read_text())["warm"] == "a red picture"
            await until(pilot, lambda: app.overview is not None and "warm" in app.overview.categories)
    drive(scenario)


def test_models_screen_shows_settings_and_previews_before_running(indexed, stubs):
    from shotsearch.core import Settings

    v2 = "stub/model-v2"

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await until(pilot, lambda: "Embedding model" in static_text(screen, "#models-info"))
            info = static_text(screen, "#models-info")
            assert "(not set: the index decides)" in info and "the index uses  google/siglip2-large-patch16-256" in info
            assert "The index uses the configured embedding model." in info
            assert "Excluded          (none)" in info
            await pilot.press("escape")

            indexed.write_settings(Settings(embedding_model=v2, ocr={"Rec.lang_type": "korean"},
                                            exclude=("raw",)))
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await until(pilot, lambda: "Model change pending" in static_text(screen, "#models-info"))
            assert "5 image(s) have text from other OCR settings" in static_text(screen, "#models-info")
            assert f"Excluded          {indexed.settings_path.parent / 'raw'}" in static_text(screen, "#models-info")

            await pilot.press("enter")  # nothing previewed yet: nothing runs
            assert screen.armed is None and not screen.busy
            await pilot.press("r")
            await until(pilot, lambda: screen.armed == "reembed")
            assert f"to {v2}: 5 image(s) to embed again" in static_text(screen, "#outcome")
            assert indexed.stats().model == "google/siglip2-large-patch16-256"  # the preview wrote nothing
            await pilot.press("enter")
            await until(pilot, lambda: indexed.stats().model == v2 and not screen.busy)
            assert f"The index now uses {v2}: embedded 5 image(s)." in static_text(screen, "#outcome")

            await pilot.press("o")  # redo OCR: the profile lists no folders
            await until(pilot, lambda: not screen.busy and "folders" in static_text(screen, "#outcome"))
            assert screen.armed is None
    drive(scenario)


def test_models_screen_noop_reembed_shows_message(indexed):
    """If another process completes the re-embed between preview (`r`) and run (`Enter`), the
    outcome must explain that nothing needed re-embedding rather than going blank."""
    from shotsearch.core import Settings
    v2 = "stub/model-v2"

    async def scenario():
        indexed.write_settings(Settings(embedding_model=v2))
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("r")
            await until(pilot, lambda: screen.armed == "reembed")
            indexed.reembed(v2)  # already completed out-of-band before the user presses Enter
            await pilot.press("enter")
            await until(pilot, lambda: not screen.busy and static_text(screen, "#outcome") != "Running…")
            assert "Nothing to re-embed" in static_text(screen, "#outcome")
    drive(scenario)


def test_models_screen_redo_ocr_preview_then_run(indexed, pics, stubs):
    from shotsearch.core import Settings

    async def scenario():
        indexed.write_settings(Settings(ocr={"Rec.lang_type": "korean"}, folders=(str(pics),)))
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("o")
            await until(pilot, lambda: screen.armed == "ocr")
            assert "5 image(s) would be read again with the current OCR settings" in static_text(screen, "#outcome")
            assert indexed.pending().stale_ocr == 5
            await pilot.press("enter")
            await until(pilot, lambda: not screen.busy and "Done." in static_text(screen, "#outcome"))
            assert indexed.pending().stale_ocr == 0 and stubs.ocr.params == {"Rec.lang_type": "korean"}
    drive(scenario)


def test_a_write_left_running_blocks_other_writes_until_it_ends(indexed, stubs, tmp_path, monkeypatch):
    """Leaving the models screen only cancels its re-embed, which finishes its current batch first.
    An index run started meanwhile is refused (two writers would fail on each other's locks)."""
    import threading as _threading

    from conftest import StubEmbedder
    from textual.widgets import Input

    from shotsearch.core import Settings

    started, release = _threading.Event(), _threading.Event()
    original = StubEmbedder.images

    def gated(self, images):
        started.set()
        release.wait(10)
        return original(self, images)

    monkeypatch.setattr(StubEmbedder, "images", gated)
    folder = tmp_path / "new"
    make_image(folder / "new.png", "red", (13, 7))  # not a copy of one of the five
    indexed.write_settings(Settings(embedding_model="stub/model-v2"))

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("r")
            await until(pilot, lambda: screen.armed == "reembed")
            await pilot.press("enter")
            await until(pilot, started.is_set)
            assert app.writing == "re-embedding" and app.status_text.endswith("re-embedding…")
            await pilot.press("escape")  # cancels the run, which keeps going until its batch is done
            await until(pilot, lambda: app.screen is app.main)
            assert app.writing == "re-embedding"

            screen = await open_screen(pilot, "i", "IndexScreen")
            screen.query_one("#folder", Input).value = str(folder)
            await pilot.press("enter")
            assert notes(app)[-1] == ("Wait until re-embedding has finished (or cancel it) before indexing.",
                                      "warning")
            assert not screen.indexing() and not screen.query_one("#start").disabled
            assert static_text(screen, "#current") == ""

            release.set()
            await until(pilot, lambda: app.writing is None)
            assert "re-embedding" not in app.status_text
            assert indexed.stats().total == 5  # the refused run wrote nothing

            await pilot.press("enter")  # the slot is free again
            await until(pilot, lambda: screen.report is not None)
            assert screen.report.analysed == 1 and indexed.stats().total == 6
    drive(scenario)


def test_categories_cannot_be_applied_while_an_index_run_goes_on(indexed, pics, stubs):
    import threading as _threading

    from textual.widgets import TextArea

    from shotsearch.core import Settings

    started, release = _threading.Event(), _threading.Event()

    def slow_ocr(self, image):
        started.set()
        release.wait(10)
        return "text", 0.9

    async def scenario():
        indexed.write_settings(Settings(ocr={"Rec.lang_type": "korean"}, folders=(str(pics),)))
        original = indexed.categories_path.read_text()
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("o")
            await until(pilot, lambda: screen.armed == "ocr")
            stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})
            await pilot.press("enter")  # redo OCR text: an index run of the profile's folders
            await until(pilot, started.is_set)
            await pilot.press("escape")
            await until(pilot, lambda: app.screen is app.main)
            assert app.status_text.endswith("redoing OCR text…")

            screen = await open_screen(pilot, "c", "CategoriesScreen")
            screen.query_one("#categories", TextArea).load_text("warm: a red picture\ncool: a blue picture")
            await pilot.press("ctrl+s")
            assert notes(app)[-1] == (
                "Wait until redoing OCR text has finished (or cancel it) before re-labelling images.", "warning")
            assert not screen.busy and static_text(screen, "#outcome") == ""
            await pilot.press("ctrl+p")  # a preview writes nothing: not held up
            await until(pilot, lambda: "would change category" in static_text(screen, "#outcome"))

            release.set()
            await until(pilot, lambda: app.writing is None)
            assert indexed.categories_path.read_text() == original
            await pilot.press("ctrl+s")
            await until(pilot, lambda: "changed category" in static_text(screen, "#outcome"))
            assert "warm" in indexed.categories()
    drive(scenario)


def test_a_profile_cannot_be_switched_or_made_while_a_write_runs(indexed, stubs, monkeypatch):
    """Switching would have to wait for the write (the old index is closed after it), leaving the
    profiles screen stuck without a word: it is refused instead, like a second write."""
    import threading as _threading

    from conftest import StubEmbedder
    from textual.widgets import Input as _Input
    from textual.widgets import OptionList

    from shotsearch.core import Settings, create_profile, list_profiles, resolve_profile

    started, release = _threading.Event(), _threading.Event()
    original = StubEmbedder.images

    def gated(self, images):
        started.set()
        release.wait(10)
        return original(self, images)

    monkeypatch.setattr(StubEmbedder, "images", gated)
    create_profile("work")
    indexed.write_settings(Settings(embedding_model="stub/model-v2"))
    opened = []

    def open_profile(name, db=None):
        core = ShotSearch(db, models=indexed.models, profile=resolve_profile(name))
        opened.append(core)
        return core

    async def scenario():
        app = ShotSearchApp(indexed, open_profile=open_profile)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("r")
            await until(pilot, lambda: screen.armed == "reembed")
            await pilot.press("enter")
            await until(pilot, started.is_set)
            await pilot.press("escape")
            await until(pilot, lambda: app.screen is app.main)

            screen = await open_screen(pilot, "p", "ProfilesScreen")
            options = screen.query_one("#profiles", OptionList)
            await until(pilot, lambda: options.option_count == 2)
            options.highlighted = 1
            await pilot.press("enter")
            wait = ("Wait until re-embedding has finished (or cancel it) before switching profile.", "warning")
            assert notes(app)[-1] == wait
            assert app.core is indexed and app.screen is screen

            screen.query_one("#new-profile", _Input).value = "fresh"
            screen.query_one("#new-profile", _Input).focus()
            await pilot.press("enter")
            assert notes(app)[-1] == wait and list_profiles() == ["work"]  # not made either

            release.set()
            await until(pilot, lambda: app.writing is None)
            options.focus()
            options.highlighted = 1
            await pilot.press("enter")
            await until(pilot, lambda: app.core.profile.label == "work")
    try:
        drive(scenario)
    finally:
        for core in opened:
            core.close()


def test_switching_profile_does_not_wait_for_a_model_load(indexed, pics, monkeypatch):
    """A model load cannot be cancelled and takes seconds (minutes when downloaded). The profile switch
    waited for every worker, so the profiles screen sat there without a word. Now it switches at once,
    and the index it left is closed when the tasks that were using it have ended."""
    import threading as _threading
    import time

    from conftest import StubEmbedder

    from shotsearch.core import create_profile, resolve_profile

    create_profile("work")
    earlier = ShotSearch(models=Stubs().manager(), profile=resolve_profile("work"))
    earlier.index(IndexOptions(paths=[pics]))  # with models of its own: the app's are not loaded yet
    earlier.close()
    opened = []

    def open_profile(name, db=None):
        core = ShotSearch(db, models=indexed.models, profile=resolve_profile(name))
        opened.append(core)
        return core

    loading, release = _threading.Event(), _threading.Event()
    original_init = StubEmbedder.__init__

    def slow_init(self, *args, **kwargs):
        loading.set()
        release.wait(5)
        original_init(self, *args, **kwargs)

    async def scenario():
        app = ShotSearchApp(indexed, open_profile=open_profile)
        async with app.run_test(size=SIZE) as pilot:
            assert await app.switch_profile("work")  # one the app opened itself, so it closes it again
            work = app.core
            closed = []
            close = work.close
            monkeypatch.setattr(work, "close", lambda: (closed.append(1), close()))
            monkeypatch.setattr(StubEmbedder, "__init__", slow_init)
            await pilot.press("slash")
            app.main.query_one("#query", Input).value = "something red"
            await pilot.press("enter")  # hybrid search: the first one loads the model
            await until(pilot, loading.is_set)

            start = time.monotonic()
            assert await app.switch_profile(None)
            assert time.monotonic() - start < 1
            assert app.core.profile.is_default and not closed  # the load still runs for the work index

            release.set()
            await until(pilot, lambda: closed == [1])
            assert await app.switch_profile("work")  # and the app carries on, with the model loaded
            await search(pilot, "red", SearchMode.SEMANTIC)
            assert "red1.png" in [Path(r.path).name for r in app.main.results.results]
    try:
        drive(scenario)
    finally:
        for core in opened:
            core.close()


def test_quitting_does_not_wait_for_a_model_load(indexed, monkeypatch):
    """Task threads came from asyncio's default executor, which asyncio.run joins on the way out: after
    `q` the terminal was restored but the shell prompt only came back once the model had loaded."""
    import threading as _threading
    import time

    from conftest import StubEmbedder

    loading, release = _threading.Event(), _threading.Event()
    original_init = StubEmbedder.__init__

    def slow_init(self, *args, **kwargs):
        loading.set()
        release.wait(10)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(StubEmbedder, "__init__", slow_init)
    app = ShotSearchApp(indexed)
    quit_at = []

    def start_search():
        app.main.query_one("#query", Input).value = "something red"
        app.main.search()  # hybrid: the first search loads the model
        app.set_interval(0.02, quit_once_loading)

    def quit_once_loading():
        if loading.is_set() and not quit_at:
            quit_at.append(time.monotonic())
            app.exit()

    app.call_later(lambda: app.set_timer(0.2, start_search))
    try:
        app.run(headless=True, size=SIZE)
        assert quit_at and time.monotonic() - quit_at[0] < 2
        assert app.tasks_left_running()  # so the index was left open for the process ending to release
    finally:
        release.set()
        join_task_threads()


def test_quitting_while_a_task_runs_leaves_its_index_open(indexed, pics, monkeypatch):
    """At exit the app closed its indexes while a worker thread could still be in a query on one.
    Closing a connection under another thread's query is undefined: it crashed Python (segfault).
    Now an index is closed at exit only when no task is running; else the process ending releases it."""
    import threading as _threading

    from shotsearch.core import create_profile, resolve_profile

    create_profile("work")
    opened = []

    def open_profile(name, db=None):
        core = ShotSearch(db, models=indexed.models, profile=resolve_profile(name))
        opened.append(core)
        return core

    def spy_close(core, log):
        close = core.close
        monkeypatch.setattr(core, "close", lambda: (log.append(1), close()))

    entered, release, done = _threading.Event(), _threading.Event(), _threading.Event()
    stats = ShotSearch.stats

    def stats_in_progress(self):
        entered.set()
        release.wait(5)
        try:
            return stats(self)
        finally:
            done.set()

    async def quit_while_a_task_runs():
        app = ShotSearchApp(indexed, open_profile=open_profile)
        async with app.run_test(size=SIZE) as pilot:
            assert await app.switch_profile("work")  # an index the app opened, so it closes it at exit
            await until(pilot, lambda: app.overview is not None and not app.tasks_left_running())
            spy_close(app.core, closed)
            monkeypatch.setattr(ShotSearch, "stats", stats_in_progress)
            app.refresh_overview()  # reads the index stats on a worker thread
            await until(pilot, entered.is_set)
        assert closed == [] and app.tasks_left_running()  # the app has quit; the task is still going
        release.set()  # asyncio.run waits for its worker threads when it ends

    async def quit_when_idle():
        app = ShotSearchApp(indexed, open_profile=open_profile)
        async with app.run_test(size=SIZE) as pilot:
            assert await app.switch_profile("work")
            await until(pilot, lambda: app.overview is not None and not app.tasks_left_running())
            spy_close(app.core, closed)
        assert closed == [1]  # as before: closed at exit

    closed = []
    try:
        drive(quit_while_a_task_runs)
        assert done.wait(5)  # the query finished on an index that was still open
        monkeypatch.setattr(ShotSearch, "stats", stats)
        closed = []
        drive(quit_when_idle)
    finally:
        release.set()
        for core in opened:
            core.close()


def test_a_write_that_ends_after_its_screen_closed_still_refreshes_the_status(indexed, pics, stubs, monkeypatch):
    """Leaving the models screen cancels its run, which still writes the batch it is on. The
    screen is gone when the run ends, so the app refreshes the status line and the results."""
    import threading as _threading

    from shotsearch.core import Settings

    started, release, calls = _threading.Event(), _threading.Event(), []

    def slow_ocr(self, image):  # the first image goes through, the second waits
        calls.append(1)
        if len(calls) > 1:
            started.set()
            release.wait(10)
        return "text", 0.9

    # one image per batch: the first is committed before the second waits (a cancelled batch is dropped)
    monkeypatch.setattr("shotsearch.tui.screens.redo_ocr_options",
                        lambda: IndexOptions(redo_ocr=True, keep_missing=True, batch_size=1))

    async def scenario():
        indexed.write_settings(Settings(ocr={"Rec.lang_type": "korean"}, folders=(str(pics),)))
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None)
            assert stale_ocr(app) == 5
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("o")
            await until(pilot, lambda: screen.armed == "ocr")
            stubs.ocr.__class__ = type("SlowOCR", (type(stubs.ocr),), {"__call__": slow_ocr})
            await pilot.press("enter")
            await until(pilot, started.is_set)
            await pilot.press("escape")
            await until(pilot, lambda: app.screen is app.main)
            release.set()
            await until(pilot, lambda: app.writing is None)
            written = indexed.pending().stale_ocr
            assert written < 5  # the cancelled run wrote what it had done
            await until(pilot, lambda: stale_ocr(app) == written)
            assert f"{written} with text from other OCR settings" in app.status_text
    drive(scenario)


def test_redo_ocr_says_everything_it_will_do_and_removes_nothing(indexed, pics, stubs):
    """Before the fix the preview counted new files as "analysed again" and the run, a normal index
    run, also deleted the entries of files that were gone, which the preview never mentioned."""
    from shotsearch.core import Settings

    async def scenario():
        indexed.write_settings(Settings(ocr={"Rec.lang_type": "korean"}, folders=(str(pics),)))
        make_image(pics / "new.png", "blue", (44, 44))
        (pics / "green.png").unlink()  # its folder still has other pictures: a real deletion
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "m", "ModelsScreen")
            await pilot.press("o")
            await until(pilot, lambda: screen.armed == "ocr")
            text = static_text(screen, "#outcome")
            assert "4 image(s) would be read again with the current OCR settings" in text
            assert "1 new image(s) in this profile's folders would be indexed as well." in text
            assert "1 entr(y/ies) whose file is gone would be kept; nothing is removed here." in text
            await pilot.press("enter")
            await until(pilot, lambda: not screen.busy and "Done." in static_text(screen, "#outcome"))
            assert "kept" in static_text(screen, "#outcome")
            assert indexed.get_image(pics / "new.png").ocr_text  # the new file was indexed
            assert indexed.stats().total == 6  # green.png's entry is still there
            assert indexed.pending().stale_ocr == 1  # that kept entry: its file is gone, its text cannot be redone
    drive(scenario)


def test_profile_picker_switches_the_index(stubs, pics):
    from textual.widgets import Input as _Input
    from textual.widgets import OptionList

    from shotsearch.core import create_profile, list_profiles, resolve_profile

    create_profile("work")
    earlier = ShotSearch(models=Stubs().manager(), profile=resolve_profile("work"))
    earlier.index(IndexOptions(paths=[pics]))
    earlier.close()
    models = stubs.manager()
    opened = []

    def open_profile(name, db=None):
        core = ShotSearch(db, models=models, profile=resolve_profile(name))
        opened.append(core)
        return core

    async def scenario():
        app = ShotSearchApp(open_profile(None), open_profile=open_profile)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: app.overview is not None and app.overview.stats.total == 0)
            screen = await open_screen(pilot, "p", "ProfilesScreen")
            options = screen.query_one("#profiles", OptionList)
            await until(pilot, lambda: options.option_count == 2)
            assert options.get_option_at_index(0).id == "default" and "*" in str(options.get_option_at_index(0).prompt)
            options.highlighted = 1
            await pilot.press("enter")
            await until(pilot, lambda: app.screen is app.main and app.core.profile.label == "work")
            await until(pilot, lambda: app.overview is not None and app.overview.stats.total == 5)
            assert "profile work" in app.status_text
            await search(pilot, "green picture", SearchMode.TEXT)
            assert [Path(r.path).name for r in app.main.results.results] == ["green.png"]

            screen = await open_screen(pilot, "p", "ProfilesScreen")
            await pilot.press("n")
            screen.query_one("#new-profile", _Input).value = "fresh"
            await pilot.press("enter")
            await until(pilot, lambda: app.core.profile.label == "fresh")
            assert list_profiles() == ["fresh", "work"] and app.main.results.results == []
            await until(pilot, lambda: app.overview is not None and app.overview.stats.total == 0)
    try:
        drive(scenario)
    finally:
        for core in opened:
            core.close()


# --------------------------------------------------------------------------- #
# nothing reaches the terminal
# --------------------------------------------------------------------------- #

def test_prints_go_to_the_messages_screen(indexed):
    """While the TUI runs, Textual stands in for stdout/stderr (a stray print would draw over the UI);
    the app keeps what arrives, says so for stderr, and shows it all on the messages screen.
    (Headless, Textual also echoes it to the real stream; in a terminal it does not.)"""
    import sys

    from textual.widgets import TextArea

    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            print("plain output from a library")
            print("a complaint on stderr", file=sys.stderr)
            await until(pilot, lambda: len(app.captured) >= 2)
            assert app.captured == ["plain output from a library", "a complaint on stderr"]
            screen = await open_screen(pilot, "exclamation_mark", "MessagesScreen")
            assert screen.query_one("#messages", TextArea).text == "plain output from a library\na complaint on stderr"
            assert static_text(screen, "#images-note") == "Images: auto"  # which renderer is in use
    drive(scenario)


def test_starts_in_the_search_field_and_esc_reaches_the_letter_keys(indexed):
    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            query = app.main.query_one("#query", Input)
            assert app.focused is query
            await until(pilot, lambda: app.overview is not None)  # filling the category filter keeps the focus
            await pilot.pause(0.05)
            assert app.focused is query
            await pilot.press("i", "q")  # in the search field, letters are text
            assert query.value == "iq" and app.is_running and app.screen is app.main
            await pilot.press("escape")
            assert app.focused is app.main.results
            await pilot.press("i")
            await until(pilot, lambda: type(app.screen).__name__ == "IndexScreen")
            await pilot.press("escape")
            await until(pilot, lambda: app.screen is app.main)
            assert app.focused is app.main.results  # back where it was, not in the search field again
            await pilot.press("slash")
            assert app.focused is query
    drive(scenario)


def test_slash_then_fast_typing_lands_in_the_search_field(indexed):
    """Keys that arrive together (fast typing, a paste) go where the cursor is after `/`."""
    async def scenario():
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            from textual import events
            await pilot.press("escape")  # start from the list, where "/" jumps to the field
            driver = app._driver
            assert driver is not None
            for key, char in [("slash", "/"), *((c, c) for c in "nixos")]:  # all queued at once, as a
                event = events.Key(key, char)                             # terminal delivers a paste
                event.set_sender(app)
                driver.send_message(event)
            await pilot.pause(0.2)
            assert app.screen is app.main and app.main.query_one("#query", Input).value == "nixos"
            await pilot.press("slash", "o", "s")  # a "/" in the search text is just text
            assert app.main.query_one("#query", Input).value == "nixos/os"
    drive(scenario)


class FakeTmux:
    """Answers tmux's display-message / list-clients / show-options as a tmux in some outer terminal would."""

    def __init__(self, termname="xterm-kitty", features="bpaste,clipboard,RGB,sync", passthrough="off",
                 fail=False, in_pane=True):
        client = f"{termname}\t{features}"
        self.answers = {"display-message": client if in_pane else "", "list-clients": client,
                        "show-options": passthrough}
        self.fail = fail

    def __call__(self, cmd, **kw):
        import subprocess
        if self.fail:
            raise FileNotFoundError("tmux")
        return subprocess.CompletedProcess(cmd, 0, stdout=self.answers[cmd[1]] + "\n")


IN_TMUX = {"TMUX": "/tmp/tmux-1000/default,1,0"}


@pytest.mark.parametrize(("env", "tmux", "expected"), [
    ({}, FakeTmux(), "auto"),                                     # not in tmux: the terminal's own answer
    (IN_TMUX, FakeTmux(passthrough="off"), "halfcell"),           # kitty, no passthrough
    (IN_TMUX, FakeTmux(passthrough="on"), "kitty"),               # kitty with passthrough
    (IN_TMUX, FakeTmux(passthrough="all"), "kitty"),
    (IN_TMUX, FakeTmux("foot", "RGB,sixel,sync"), "sixel"),      # tmux says the outer one does Sixel
    (IN_TMUX, FakeTmux("xterm-256color", "RGB"), "halfcell"),
    (IN_TMUX, FakeTmux(fail=True), "halfcell"),                   # cannot ask tmux
    ({"TERM": "tmux-256color"}, FakeTmux(passthrough="on", in_pane=False), "kitty"),  # e.g. under systemd-run
])
def test_auto_renderer_inside_tmux_asks_tmux_about_the_outer_terminal(env, tmux, expected):
    from shotsearch.tui.images import choose_renderer
    marked, waited = [], []
    renderer, note = choose_renderer("auto", env, tmux, swallow=lambda t: waited.append(t),
                                     mark_tmux=lambda: marked.append(True))
    assert renderer == expected and note
    if expected == "halfcell" and "kitty" in tmux.answers["list-clients"] and not tmux.fail:
        assert "allow-passthrough on" in note  # says how to get real images
    assert marked == ([True] if "TMUX" not in env and env else [])  # textual-image told to wrap for tmux
    # the late reply is waited for when textual-image's check could have reached the outer terminal
    if not env:
        assert waited == []
    elif tmux.fail:
        assert waited == [0.5]  # passthrough unknown: a short wait, just in case
    else:
        assert waited == ([1.5] if tmux.answers["show-options"] in ("on", "all") else [])
    assert choose_renderer("unicode", env, tmux, swallow=lambda t: None, mark_tmux=lambda: None)[0] == "unicode"


def test_an_explicit_renderer_still_swallows_the_late_reply():
    from shotsearch.tui.images import choose_renderer
    waited = []
    renderer, note = choose_renderer("kitty", IN_TMUX, FakeTmux(passthrough="on"),
                                     swallow=lambda t: waited.append(t) or True, mark_tmux=lambda: None)
    assert renderer == "kitty" and waited == [1.5] and "swallowed the terminal's late reply" in note


@pytest.mark.parametrize(("reply", "expected"), [
    (b"\x1b_Gi=2912575990;OK\x1b\\", True),
    (b"\x1b_Gi=7;ENOENT:no such image\x1b\\", False),
    (b"", None),
])
def test_the_late_reply_is_read_off_the_terminal(reply, expected):
    """A real terminal (a pty): the reply arrives after a delay, is consumed, and nothing is echoed."""
    import os
    import select
    import threading
    import time

    from shotsearch.tui.images import swallow_late_reply

    controller, terminal = os.openpty()
    try:
        if reply:
            threading.Timer(0.05, os.write, (controller, reply)).start()  # the terminal's answer, late
        started = time.monotonic()
        assert swallow_late_reply(0.5 if reply else 0.15, terminal) is expected
        assert time.monotonic() - started < (0.4 if reply else 0.3)  # stops as soon as the reply is in
        assert select.select([terminal], [], [], 0.05)[0] == []  # nothing left for Textual to take as keys
        assert select.select([controller], [], [], 0.05)[0] == []  # and nothing was echoed to the screen
    finally:
        os.close(controller)
        os.close(terminal)


def test_swallowing_needs_a_terminal():
    import os

    from shotsearch.tui.images import swallow_late_reply
    reader, writer = os.pipe()
    try:
        assert swallow_late_reply(1.0, reader) is None
    finally:
        os.close(reader)
        os.close(writer)


def test_tmux_found_by_term_alone():
    from shotsearch.tui.images import inside_tmux
    assert inside_tmux({"TMUX": "/tmp/t,1,0", "TERM": "tmux-256color"}) == "TMUX"
    assert inside_tmux({"TERM": "tmux-256color"}) == "TERM"
    assert inside_tmux({"TERM": "screen-256color"}) is None  # could be GNU screen: do not guess
    assert inside_tmux({"TERM": "xterm-kitty"}) is None


@pytest.mark.parametrize(("env", "renderer", "set_it"), [
    ({"TERM": "xterm-kitty"}, "auto", True),                      # kitty, COLORTERM lost (systemd-run)
    ({"TERM": "tmux-256color"}, "kitty", True),                   # kitty images chosen
    ({"TERM": "xterm-kitty", "COLORTERM": "24bit"}, "kitty", False),  # already said: left alone
    ({"TERM": "xterm-256color"}, "halfcell", False),              # nothing to do with kitty
])
def test_kitty_images_get_full_colour(env, renderer, set_it):
    from shotsearch.tui.images import ensure_full_colour
    env = dict(env)
    before = env.get("COLORTERM")
    note = ensure_full_colour(renderer, env)
    assert env.get("COLORTERM") == ("truecolor" if set_it else before) and bool(note) == set_it


MARKUP_LIKE = "[/home 79%] [bold]not bold[/] [link=x]y[/link] [@click=app.quit]q[/]"


def test_text_that_looks_like_markup_is_shown_as_it_is(app, pics, stubs):
    """Reported crash: an OCR text with "[/home 79%]" in it was read as a closing markup tag."""
    import json

    from textual.widgets import Select

    stubs.ocr.texts[(8, 8)] = MARKUP_LIKE  # red1, green, blue
    app.categories_path.write_text(json.dumps({"[reddish]": "a red picture", "greenish": "a green picture",
                                               "bluish": "a blue picture"}))
    app.index(IndexOptions(paths=[pics]))

    async def scenario():
        tui = ShotSearchApp(app)
        async with tui.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: tui.overview is not None)
            await search(pilot, "home", SearchMode.TEXT)  # the reported search: matches the bracketed text
            assert len(tui.main.results.results) == 3 and tui.is_running
            await until(pilot, lambda: MARKUP_LIKE in static_text(tui.main, "#preview-info"))
            row_text = str(tui.main.results._rows[0]._text.content)
            assert "[/home 79%]" in row_text and "[bold]" in row_text
            category = tui.main.query_one("#category", Select)
            assert "[reddish]" in [o[1] for o in category._options]
            category.value = "[reddish]"  # picking it searches ("home" within it); the name is shown, not parsed
            await until(pilot, lambda: [Path(r.path).name for r in tui.main.results.results] == ["red1.png"])
            await pilot.press("enter")
            await until(pilot, lambda: isinstance(tui.screen, DetailScreen) and tui.screen.text == MARKUP_LIKE)
            assert "[reddish]" in static_text(tui.screen, "#detail-info")
            await pilot.press("escape")
            await pilot.press("p")  # the profile list: its lines hold paths, shown as they are
            await until(pilot, lambda: type(tui.screen).__name__ == "ProfilesScreen")
            await pilot.pause(0.2)
            assert tui.is_running
    drive(scenario)


def drawn(screen) -> str:
    """Every character the screen draws, toasts included (not the style codes Textual adds around them)."""
    return "\n".join("".join(segment.text for segment in strip) for strip in screen._compositor.render_strips())


CONTROL = ("\x1b", "\x07", "\x9b")  # ESC, BEL, CSI (C1)


@pytest.mark.skipif(os.name == "nt", reason="Windows file names cannot hold control characters")
def test_control_characters_in_data_are_shown_not_sent_to_the_terminal(app, stubs, tmp_path, monkeypatch):
    """Textual sends a Static's text to the terminal as it is, also with markup=False. A file name, an
    OCR text or a category name can hold escape sequences that write the clipboard (OSC 52), retitle
    or clear the terminal: every screen shows them as visible \\xNN."""
    import json

    from textual.widgets import Select

    folder = tmp_path / "pics" / "dir\x1b]0;TITLE\x07"
    make_image(folder / "x\x1b[2J\x9b5m.png", "red", (12, 12))
    stubs.ocr.texts[(12, 12)] = "sweet \x1b]52;c;aGk=\x07 home"
    app.categories_path.write_text(json.dumps({"\x1b[31mred": "a red picture", "greenish": "a green picture"}))
    app.index(IndexOptions(paths=[tmp_path / "pics"]))
    fake_opener(tmp_path, monkeypatch, 'echo "no handler for $1" >&2\nexit 4')

    def assert_plain(screen):
        text = drawn(screen)
        assert not [c for c in CONTROL if c in text] and "\\x1b" in text

    async def scenario():
        tui = ShotSearchApp(app)
        async with tui.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: tui.overview is not None)
            category = tui.main.query_one("#category", Select)
            assert "\x1b[31mred" in [o[1] for o in category._options]  # chosen by its real name
            await search(pilot, "sweet", SearchMode.TEXT)
            assert len(tui.main.results.results) == 1
            await until(pilot, lambda: "sweet" in static_text(tui.main, "#preview-info"))
            await pilot.pause(0.1)
            assert_plain(tui.main)
            await pilot.press("o")  # "Opening <folder>", then the opener's failure with its output
            await until(pilot, lambda: notes(tui)[-1][1] == "error")
            await pilot.pause(0.1)
            assert_plain(tui.main)
            await pilot.press("enter")
            await until(pilot, lambda: isinstance(tui.screen, DetailScreen) and "sweet" in tui.screen.text)
            await pilot.pause(0.1)
            detail = tui.screen
            assert isinstance(detail, DetailScreen)
            assert_plain(detail)
            assert detail.text == "sweet \x1b]52;c;aGk=\x07 home"  # what `t` copies: the text itself
            await pilot.press("escape")
            screen = await open_screen(pilot, "exclamation_mark", "MessagesScreen")  # the opener's output
            await pilot.pause(0.1)
            assert_plain(screen)
    drive(scenario)


def test_every_static_in_the_tui_shows_plain_text():
    """Any Static the TUI creates shows data (paths, OCR text, errors): it is a PlainStatic, which
    parses no markup and shows control characters as visible \\xNN."""
    import ast
    import inspect

    import shotsearch.tui.app
    import shotsearch.tui.results
    import shotsearch.tui.screens

    missing = []
    for module in (shotsearch.tui.app, shotsearch.tui.results, shotsearch.tui.screens):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            plain = isinstance(node, ast.Call) and any(
                k.arg == "markup" and getattr(k.value, "value", True) is False for k in node.keywords)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Static":
                missing.append(f"{module.__name__}:{node.lineno}")  # a PlainStatic instead
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "notify" and not plain:
                missing.append(f"{module.__name__}:{node.lineno} notify")  # notifications show paths and errors
    assert missing == []


def test_an_unreadable_categories_file_can_be_repaired(indexed):
    from textual.widgets import TextArea

    async def scenario():
        indexed.categories_path.write_text("{oops")
        app = ShotSearchApp(indexed)
        async with app.run_test(size=SIZE) as pilot:
            screen = await open_screen(pilot, "c", "CategoriesScreen")
            assert "Showing the built-in categories instead." in static_text(screen, "#outcome")
            screen.query_one("#categories", TextArea).load_text("reddish: a red picture\nother: a blue picture")
            await pilot.press("ctrl+s")
            await until(pilot, lambda: "changed category" in static_text(screen, "#outcome"))
            assert "could not be read" in static_text(screen, "#outcome") and "kept as" in static_text(screen, "#outcome")
            assert indexed.categories() == {"reddish": "a red picture", "other": "a blue picture"}
    drive(scenario)
