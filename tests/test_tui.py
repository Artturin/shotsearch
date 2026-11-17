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
