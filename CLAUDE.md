# shotsearch

The README covers setup, usage and the code layout. Personal notes: `CLAUDE.local.md`.

## Conventions

- Test with `uv run pytest`, lint with `uv run ruff check src tests`.
- One commit per fix, with a test that fails without the fix; confirm that by running it on the old code.
- Run the tests and the linter as separate steps and read each exit code before committing.
- After a change to threads, timers or closing an index, run the GUI and TUI test files several times,
  also under load.

## Principles the code relies on

- Index writes run one at a time.
- The UI thread never waits for background work: a model load can take minutes.
- A SQLite connection is closed only when no other thread can be in a query on it.
- Code that only reads an index works on one that was never migrated.
- Text from the index or from files is shown as plain text, never as markup or rich text.
- Code that looks odd but has a comment explaining why is deliberate; ask before changing it.
