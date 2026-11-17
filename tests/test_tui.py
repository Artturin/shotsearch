"""The Textual frontend, driven headless with Pilot and the stub models."""
import asyncio
from pathlib import Path

import pytest
from conftest import Stubs

pytest.importorskip("textual")
pytest.importorskip("textual_image")

from textual.widgets import Input, Static

from shotsearch.core import IndexOptions, ShotSearch
from shotsearch.tui import ShotSearchApp
from shotsearch.tui.screens import DetailScreen

SIZE = (140, 45)


def drive(scenario):
    """Run an async test body to completion (no async pytest plugin needed)."""
    asyncio.run(scenario())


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


async def search(pilot, text):
    app = pilot.app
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
            await until(pilot, lambda: first.path in static_text(app.main, "#preview-info"))
            await pilot.press("down")
            assert results.cursor == 1
            second = results.current
            await until(pilot, lambda: second.path in static_text(app.main, "#preview-info")
                        and "picture" in static_text(app.main, "#preview-info"))  # the OCR text arrived too
            await pilot.press("k")
            assert results.cursor == 0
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
             "get_default_screen", "__init__"}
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
