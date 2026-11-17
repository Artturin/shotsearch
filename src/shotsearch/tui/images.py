"""Images in the terminal: which textual-image widget to use, and PIL helpers for it.

Importing textual_image.widget asks the terminal what it supports (kitty graphics,
Sixel) and how many pixels a cell has. That only works before the Textual app
starts, which is why this module is imported when the `tui` package is.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import textual_image._tmux
from PIL import Image as PILImage


def inside_tmux(environ: Mapping[str, str] = os.environ) -> str | None:
    """How we know we run inside tmux: "TMUX" ($TMUX is set), "TERM" ($TERM starts with "tmux": the
    variable got lost, e.g. under systemd-run, which does not pass the environment on), or None."""
    if environ.get("TMUX"):
        return "TMUX"
    if environ.get("TERM", "").startswith("tmux"):
        return "TERM"
    return None


# textual-image wraps what it sends for tmux only when $TMUX is set. Tell it before the import below:
# that import already sends its start-up check, and tmux takes an unwrapped one for a pane title.
if inside_tmux() == "TERM":
    textual_image._tmux.IS_TMUX = True

from textual_image.widget import BaseImage, HalfcellImage, SixelImage, TGPImage, UnicodeImage
from textual_image.widget import Image as AutoImage

from shotsearch.core import load_thumbnail

RENDERERS: dict[str, type[BaseImage]] = {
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


# kitty's reply to a graphics command: ESC _ G <keys>;<message> ESC \
_GRAPHICS_REPLY = re.compile(rb"\x1b_G[^\x1b]*\x1b\\")
# Terminals that answer kitty graphics queries, and whose late answer is worth waiting for.
_ANSWERS_GRAPHICS = ("kitty", "ghostty", "wezterm", "konsole")


def swallow_late_reply(timeout: float, fd: int | None = None) -> bool | None:
    """Read and discard the outer terminal's reply to textual-image's start-up graphics query.

    Inside tmux that reply comes back only after textual-image has stopped listening (tmux
    answers the query that ends its check at once, the outer terminal is a round trip away).
    Left unread, Textual would take it for typed text. Reads until the reply has arrived or
    `timeout` seconds have passed; anything else that arrives meanwhile is discarded too.

    Returns True if the terminal answered OK, False if it answered with an error, None if
    nothing came (or stdin is not a terminal).
    """
    import select
    import termios
    import time

    fd = sys.stdin.fileno() if fd is None else fd
    try:
        if not os.isatty(fd):
            return None
        saved = termios.tcgetattr(fd)
    except (OSError, ValueError, termios.error):
        return None
    quiet = termios.tcgetattr(fd)
    quiet[3] &= ~(termios.ICANON | termios.ECHO)  # byte by byte, not echoed onto the screen
    quiet[6][termios.VMIN], quiet[6][termios.VTIME] = 0, 0
    termios.tcsetattr(fd, termios.TCSANOW, quiet)
    data = b""
    try:
        deadline = time.monotonic() + timeout
        while (left := deadline - time.monotonic()) > 0:
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            data += chunk
            if match := _GRAPHICS_REPLY.search(data):
                return match.group(0).endswith(b";OK\x1b\\")
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def _mark_inside_tmux():
    """Make textual-image wrap its commands for tmux although $TMUX is not set."""
    import textual_image._tmux
    textual_image._tmux.IS_TMUX = True


def choose_renderer(requested: str = "auto", environ: Mapping[str, str] = os.environ,
                    run: Callable = subprocess.run, swallow: Callable = swallow_late_reply,
                    mark_tmux: Callable = _mark_inside_tmux) -> tuple[str, str]:
    """Which image renderer to use, and why (shown on the messages screen). Call it after
    textual-image has been imported and before the app starts: it may read from the terminal.

    Outside tmux, "auto" is textual-image's own choice from what the terminal answered. Inside
    tmux that answer comes from tmux, not from the terminal around it: a tmux built with Sixel
    says yes even in kitty, which cannot draw Sixel, and the kitty graphics reply arrives too
    late to count. So inside tmux ask tmux about the outer terminal, and swallow the late reply.

    Inside tmux means $TMUX is set, or $TERM starts with "tmux" (the variable gets lost when the
    TUI is started through something that does not pass the environment on, like systemd-run).
    """
    explicit = requested != "auto"
    how = inside_tmux(environ)
    if how == "TMUX":
        where = "inside tmux"
    elif how == "TERM":
        where = "inside tmux (by $TERM; $TMUX is not set)"
        mark_tmux()  # normally done at import already
    else:
        if explicit:
            return requested, "chosen with --images (or SHOTSEARCH_TUI_IMAGES)"
        return "auto", "what the terminal reported"

    fmt = "#{client_termname}\t#{client_termfeatures}"
    client = (_tmux("display-message", "-p", fmt, run=run)
              or _tmux("list-clients", "-F", fmt, run=run).partition("\n")[0])  # outside a pane
    termname, _, features = client.partition("\t")
    passthrough = (_tmux("show-options", "-Apv", "allow-passthrough", run=run)
                   or _tmux("show-options", "-gwv", "allow-passthrough", run=run))
    passes = passthrough in ("on", "all")

    swallowed = ""
    if passes or not passthrough:  # the start-up check reached the outer terminal (or may have)
        timeout = 1.5 if any(name in termname for name in _ANSWERS_GRAPHICS) else 0.5
        if swallow(timeout) is not None:
            swallowed = "; swallowed the terminal's late reply to the start-up check"

    in_terminal = f"in {termname or 'an unknown terminal'}"
    if explicit:
        return requested, f"chosen with --images (or SHOTSEARCH_TUI_IMAGES), {where} {in_terminal}{swallowed}"
    if "kitty" in termname and passes:
        return "kitty", f"{where}, {in_terminal}, with allow-passthrough {passthrough}{swallowed}"
    if "sixel" in features.split(","):
        return "sixel", f"{where}, which reports Sixel support {in_terminal}{swallowed}"
    hint = " (set -g allow-passthrough on for kitty images)" if "kitty" in termname else ""
    return "halfcell", f"{where}, {in_terminal}{hint}{swallowed}"


def ensure_full_colour(renderer: str, environ=os.environ) -> str:
    """kitty images are drawn as placeholder characters whose colour carries the image's number, so
    they need 24-bit colour. Textual uses that only when $COLORTERM says so, and things that start
    the TUI with a clean environment (systemd-run) drop it. Set it when it is missing and the
    terminal is kitty or kitty images were chosen. Returns a note for the messages screen."""
    if environ.get("COLORTERM") or not (renderer == "kitty" or "kitty" in environ.get("TERM", "")):
        return ""
    environ["COLORTERM"] = "truecolor"
    return "; set COLORTERM=truecolor (it was missing; kitty images need 24-bit colour)"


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
