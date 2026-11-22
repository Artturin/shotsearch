"""Terminal output for the CLI: colours, the progress line, the index plan."""
from __future__ import annotations

import io
import os
import shutil
import sys
import time
import unicodedata
from pathlib import Path

from shotsearch.common.escape import shown
from shotsearch.core import PROG, IndexPlan

EXIT_ERROR = 2  # as grep: 1 means "nothing found" (search, pick); argparse's usage errors are 2 too


def on_windows() -> bool:
    return sys.platform == "win32"


def use_utf8(stdout, stderr):
    """Windows: write UTF-8 also where the output is redirected to a file or a pipe. Python writes
    there in the ANSI code page (cp1252 and the like), which cannot hold most OCR text or file
    names: `search --json x > out.json` would fail at the first CJK character. The console gets
    UTF-8 already, and Python 3.15 makes it the default everywhere. A message that still cannot be
    written (a lone surrogate) shows as \\x escapes instead of hiding the error it reports."""
    if isinstance(stdout, io.TextIOWrapper):  # None without a console (pythonw)
        stdout.reconfigure(encoding="utf-8")
    if isinstance(stderr, io.TextIOWrapper):
        stderr.reconfigure(encoding="utf-8", errors="backslashreplace")


def enable_vt(stream) -> bool:
    """Windows: turn on escape codes (colours) for the console `stream` writes to. Windows Terminal
    has them on already, the old console window only once asked. False if `stream` is not a
    console or the console cannot."""
    if sys.platform != "win32":
        return False
    import ctypes
    import msvcrt
    from ctypes import wintypes
    enable_virtual_terminal_processing = 0x0004
    try:
        handle = msvcrt.get_osfhandle(stream.fileno())
    except (OSError, ValueError, AttributeError):
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mode = wintypes.DWORD()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    if mode.value & enable_virtual_terminal_processing:
        return True
    return bool(kernel32.SetConsoleMode(handle, mode.value | enable_virtual_terminal_processing))


def die(msg: str, code: int = EXIT_ERROR):
    print(f"{PROG}: error: {shown(msg, newlines=True)}", file=sys.stderr)
    sys.exit(code)


def warn(msg: str):
    print(f"{PROG}: warning: {shown(msg, newlines=True)}", file=sys.stderr)


def print_paths(paths, null: bool = False):
    """Paths for another program (`search --paths`, `pick`): exact, one per line, or each ended by a
    NUL with `null` (-0, for xargs -0). On a terminal they are for reading: control characters shown
    escaped. A path with a line break would be read as two paths downstream (`| xargs rm`): left out
    with a warning, unless -0."""
    if null:
        sys.stdout.write("".join(f"{p}\0" for p in paths))
        return
    tty = sys.stdout.isatty()
    for p in paths:
        if tty:
            print(shown(p))
        elif "\n" in p:
            warn(f"{shown(p)}: left out, its name holds a line break; use -0 to get every path")
        else:
            print(p)


def tilde(p: str, platform: str = sys.platform) -> str:
    """A path for display: ~ for the home folder, control characters shown escaped (see `shown`).
    Not on Windows, where cmd.exe, Explorer and the Run dialog don't expand ~."""
    if platform == "win32":
        return shown(p)
    home = str(Path.home())
    return shown("~" + p[len(home):] if p == home or p.startswith(home + os.sep) else p)


class Style:
    def __init__(self, enabled: bool):
        """Colours if `enabled` (stdout is a terminal), unless NO_COLOR is set or the console can't."""
        on = enabled and not os.environ.get("NO_COLOR") and (not on_windows() or enable_vt(sys.stdout))
        self.b = "\033[1m" if on else ""
        self.d = "\033[2m" if on else ""
        self.c = "\033[36m" if on else ""
        self.y = "\033[33m" if on else ""
        self.m = "\033[35m" if on else ""
        self.hl = "\033[1;33m" if on else "["
        self.hl_end = "\033[0m" if on else "]"
        self.r = "\033[0m" if on else ""


def cells(ch: str) -> int:
    """Terminal cells one character takes: 2 for wide (CJK) ones, 0 for combining marks."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def fit(text: str, width: int) -> str:
    """`text` cut and padded to exactly `width` terminal cells (no control characters in it)."""
    out, used = [], 0
    for ch in text:
        n = cells(ch)
        if used + n > width:
            break
        out.append(ch)
        used += n
    return "".join(out) + " " * (width - used)


class Progress:
    def __init__(self, total: int, label: str):
        self.total, self.label, self.n = total, label, 0
        self.tty = sys.stderr.isatty()
        self.start = time.monotonic()

    def step(self, what: str = ""):
        self.advance(self.n + 1, what)

    def advance(self, n: int, what: str = ""):
        """`n` done so far (`total` may have changed meanwhile)."""
        self.n = n
        if self.tty:
            rate = self.n / max(time.monotonic() - self.start, 1e-6)
            line = f"{self.label} {self.n}/{self.total} ({rate:.1f}/s) {tilde(what)}"
            cols = shutil.get_terminal_size((100, 20)).columns
            print("\r" + fit(line, cols - 1), end="", file=sys.stderr, flush=True)
        elif self.n % 100 == 0 or self.n == self.total:
            print(f"{self.label} {self.n}/{self.total}", file=sys.stderr)

    def done(self):
        if self.tty and self.n:
            print(file=sys.stderr)


def held_back_lines(held_back) -> list[str]:
    return [f"{len(h.entries):6} missing but kept: {tilde(h.folder)} is empty (drive not mounted?)"
            for h in held_back]


def print_plan(plan: IndexPlan, dry_run: bool, keep_missing: bool, verbose: bool):
    s = Style(sys.stdout.isatty())
    prefix = f"{s.y}[dry-run]{s.r} " if dry_run else ""
    remove = "kept (--keep-missing)" if keep_missing else "removed from index"
    lines = [
        f"{len(plan.analyse):6} to analyse (new or changed)",
        f"{len(plan.moved):6} moved/renamed (analysis reused)",
        f"{plan.duplicates:6} duplicates (analysis copied)",
        f"{len(plan.touched):6} touched (same content, new mtime)",
        f"{len(plan.missing):6} missing from disk ({remove})",
        *([f"{len(plan.excluded):6} in excluded folders (removed from index)"] if plan.excluded else []),
        f"{len(plan.excluded_dirs):6} excluded folders skipped",
        f"{plan.unchanged:6} unchanged",
    ]
    lines += held_back_lines(plan.held_back)
    print(prefix + "index plan:")
    for line in lines:
        print("  " + line)
    if dry_run and verbose:
        for it in plan.analyse:
            print(f"  analyse  {tilde(str(it.path))}")
        for _, old, it in plan.moved:
            print(f"  move     {tilde(old)} -> {tilde(str(it.path))}")
        for _, it in plan.copies + plan.copies_after:
            print(f"  copy     {tilde(str(it.path))}")
        for _, path in plan.missing:
            print(f"  missing  {tilde(path)}")
        for _, path in plan.excluded:
            print(f"  excluded {tilde(path)}")
        for folder in plan.excluded_dirs:
            print(f"  skipped  {tilde(folder)}")
        for h in plan.held_back:
            for _, path in h.entries:
                print(f"  kept     {tilde(path)}")
