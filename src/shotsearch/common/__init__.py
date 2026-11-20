"""What the frontends share that is not core logic: wording, small workflows, a cache.

Nothing here imports a UI library, so the GUI (Qt) and the TUI (Textual) can both
use it and neither needs the other installed.

    text.py       labels, summaries and messages shown to the user
    escape.py     control characters in data made visible for a terminal (CLI and TUI)
    actions.py    preview/apply workflows over the core (categories, settings, indexing)
    overview.py   what a status line shows about an index
    categories.py turning edited rows or text into a category list
    cache.py      a least-recently-used cache with a byte budget
"""
