"""Images in the terminal: which textual-image widget to use, and PIL helpers for it.

Importing textual_image.widget asks the terminal what it supports (kitty graphics,
Sixel) and how many pixels a cell has. That only works before the Textual app
starts, which is why this module is imported when the `tui` package is.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from textual_image.widget import HalfcellImage, SixelImage, TGPImage, UnicodeImage
from textual_image.widget import Image as AutoImage

from shotsearch.core import load_thumbnail

RENDERERS = {
    "auto": AutoImage,        # what the terminal reported: kitty graphics, Sixel, or coloured cells
    "kitty": TGPImage,        # kitty graphics protocol
    "sixel": SixelImage,
    "halfcell": HalfcellImage,
    "unicode": UnicodeImage,
}
FALLBACK_CELL = (10, 20)  # pixels per cell when the terminal does not say


def cell_size() -> tuple[int, int]:
    """Pixels per terminal cell (width, height), as probed before the app started."""
    try:
        from textual_image._terminal import get_cell_size
        size = get_cell_size()
    except Exception:  # noqa: BLE001 - no terminal to ask (tests, pipes): a typical size will do
        return FALLBACK_CELL
    return (size.width, size.height) if size.width > 0 and size.height > 0 else FALLBACK_CELL


def decode_boxed(path: str, cells: tuple[int, int], background: tuple[int, int, int] = (24, 24, 24)):
    """The image scaled to fit a box of `cells` (columns, rows) and centred on a canvas of exactly
    that box, so a widget of that size shows it undistorted. None if the file cannot be read."""
    cw, ch = cell_size()
    box = (max(1, cells[0] * cw), max(1, cells[1] * ch))
    try:
        im = load_thumbnail(Path(path), box)
    except Exception:  # noqa: BLE001 - missing or broken file: the row shows a placeholder
        return None
    canvas = PILImage.new("RGB", box, background)
    canvas.paste(im, ((box[0] - im.width) // 2, (box[1] - im.height) // 2))
    return canvas


def decode_preview(path: str, max_px: int = 1280):
    """The image at up to `max_px` on its longer side, for a large view. None if unreadable."""
    try:
        return load_thumbnail(Path(path), (max_px, max_px))
    except Exception:  # noqa: BLE001
        return None
