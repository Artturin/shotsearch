# shotsearch

The README is a short guide for people. How each feature behaves in detail (search ranking, incremental
indexing, profiles, config keys, packaging, Windows, the TUI under tmux) is in `docs/ai/reference.md`:
read the relevant part before changing behaviour, and update it with the change. Keep the README short.
Personal notes: `CLAUDE.local.md`. Taking/updating README screenshots: `.agents/skills/take-screenshots/SKILL.md`.

## Code layout

```
src/shotsearch/
  core/   indexing, search, categories, models, SQLite. No printing, no argument
          parsing, no UI imports: returns dataclasses, raises ShotsearchError
          subclasses, reports progress through a callback, stops on a CancelToken.
  common/ what the frontends share without being core logic: wording, the
          preview/apply workflows, the status line's data, an LRU cache. No UI imports.
  cli/    the command line: arguments in, text out
  gui/    the Qt 6 (PySide6) interface
  tui/    the terminal interface (Textual); no Qt
```

All three frontends hold one `shotsearch.core.ShotSearch` and call the same methods. Long operations
report through a progress callback and stop on a `CancelToken`; the GUI turns those into Qt signals, the
TUI into Textual messages. Every operation that changes something (`index`, `prune`, `recategorize`,
`reembed`, writing categories or settings) takes `dry_run` and then returns the same plan object without
writing. Tests check the boundaries: the core and `common/` import no UI, the TUI no Qt, the GUI no
Textual.

## Conventions

- Test with `uv run pytest`, lint with `uv run ruff check src tests`, and type-check with
  `uv run ty check --python-platform linux` and
  `uv run ty check --python-platform win32 --exclude src/shotsearch/tui/ --exclude tests/test_tui.py`.
- One commit per fix, with a test that fails without the fix; confirm that by running it on the old code.
- Run the tests, linter and type checks as separate steps and read each exit code before committing.
  A commit that changes only Markdown files (`README.md`, `docs/`, `CLAUDE.md`) needs none of them:
  nothing reads them.
- After a change to threads, timers or closing an index, run the GUI and TUI test files several times,
  also under load.
- CI also runs the tests on Windows. In tests, compare paths as `Path` objects, or as the exact object
  handed to the API (a `QUrl`, an argument list). Don't compare a string from Qt (`toLocalFile()`,
  `QDir`) with `str(Path)`: on Windows Qt writes forward slashes, `str(Path)` backslashes.

## Principles the code relies on

- Index writes run one at a time.
- The UI thread never waits for background work: a model load can take minutes.
- A SQLite connection is closed only when no other thread can be in a query on it.
- Code that only reads an index works on one that was never migrated.
- Text from the index or from files is shown as plain text, never as markup or rich text.
- Code that looks odd but has a comment explaining why is deliberate; ask before changing it.
