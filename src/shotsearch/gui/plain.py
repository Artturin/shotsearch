"""Showing data (paths, OCR text, errors) as text, never as HTML.

Qt renders a label's or tool tip's text as rich text when it merely looks like HTML, so a file
named "<b>x</b>.png" would show in bold, or not at all.
"""
from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QWidget


def plain_label(parent: QWidget) -> QLabel:
    """A label that shows its text as it is."""
    label = QLabel(parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


def plain_tooltip(text: str) -> str:
    """Tool tips have no plain-text switch: escape the text, keeping its line breaks."""
    return f"<p style='white-space:pre-wrap'>{html.escape(text)}</p>" if text else ""
