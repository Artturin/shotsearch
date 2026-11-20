"""Showing data (paths, OCR text, errors) as text in the terminal: never as markup, and never with
the control characters in it.

Textual hands a Static's text to the terminal as it is, escape sequences included, also with
markup=False: a file named "x\\x1b]52;c;….png" would write the clipboard (OSC 52), another one
retitle or clear the terminal. `plain` shows them as visible \\xNN instead, as the CLI does.
"""
from __future__ import annotations

from textual.visual import VisualType
from textual.widgets import Static

from shotsearch.common.escape import shown


def plain(text: str) -> str:
    """`text` with its control characters, except line breaks, as visible \\xNN."""
    return shown(text, newlines=True)


class PlainStatic(Static):
    """A Static that shows its text as it is: no markup, control characters made visible."""

    def __init__(self, content: str = "", **kwargs):
        super().__init__(plain(content), markup=False, **kwargs)

    def update(self, content: VisualType = "", *, layout: bool = True) -> None:
        super().update(plain(content) if isinstance(content, str) else content, layout=layout)
