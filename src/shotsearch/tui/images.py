"""Images in the terminal: which textual-image widget to use, and PIL helpers for it.

Importing textual_image.widget asks the terminal what it supports (kitty graphics,
Sixel) and how many pixels a cell has. That only works before the Textual app
starts, which is why this module is imported when the `tui` package is.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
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


def _tmux(*args: str, run: Callable = subprocess.run) -> str:
    try:
        return run(["tmux", *args], capture_output=True, text=True, timeout=2, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def choose_renderer(requested: str = "auto", environ: Mapping[str, str] = os.environ,
                    run: Callable = subprocess.run) -> tuple[str, str]:
    """Which image renderer to use, and why (shown on the messages screen).

    Outside tmux, "auto" is textual-image's own choice from what the terminal answered. Inside
    tmux that answer comes from tmux, not from the terminal around it: a tmux built with Sixel
    says yes even in kitty, which cannot draw Sixel, and kitty graphics are never detected
    because tmux does not pass the reply back. So inside tmux ask tmux about the outer terminal.
    """
    if requested != "auto":
        return requested, "chosen with --images (or SHOTSEARCH_TUI_IMAGES)"
    if not environ.get("TMUX"):
        return "auto", "what the terminal reported"
    client = _tmux("display-message", "-p", "#{client_termname}\t#{client_termfeatures}", run=run)
    termname, _, features = client.partition("\t")
    passthrough = _tmux("show-options", "-Apv", "allow-passthrough", run=run)
    if "kitty" in termname and passthrough in ("on", "all"):
        return "kitty", f"inside tmux, in {termname}, with allow-passthrough {passthrough}"
    if "sixel" in features.split(","):
        return "sixel", f"inside tmux, which reports Sixel support for {termname}"
    hint = " (set -g allow-passthrough on for kitty images)" if "kitty" in termname else ""
    return "halfcell", f"inside tmux, in {termname or 'an unknown terminal'}{hint}"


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
