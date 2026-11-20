"""The terminal frontend (Textual). Importing this package needs the `tui` extra.

    ShotSearchApp, MainScreen   app.py       search bar, results, preview; status line; profiles
    ResultsList                 results.py   thousands of results through a screenful of row widgets
    DetailScreen, IndexScreen, CategoriesScreen, ModelsScreen, ProfilesScreen, MessagesScreen
                                screens.py
    Tasks and its messages      workers.py   core calls on thread workers; callbacks -> messages
    image widgets and decoding  images.py    textual-image (kitty graphics, Sixel, Unicode), PIL
    PlainStatic, plain          plain.py     data shown as text: no markup, control characters visible

It uses shotsearch.core and shotsearch.common only: no Qt.
"""
# Before any app runs: textual-image asks the terminal what graphics it supports on import.
from shotsearch.tui import images as _images  # noqa: F401
from shotsearch.tui.app import ShotSearchApp, run

__all__ = ["ShotSearchApp", "run"]
