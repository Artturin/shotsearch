"""Text from files or the index as a terminal should show it. No imports: the CLI uses it too."""
from __future__ import annotations

# C0 and C1 control characters and DEL, as visible escapes
_CONTROL = {c: f"\\x{c:02x}" for c in (*range(0x20), 0x7F, *range(0x80, 0xA0))}
_CONTROL_KEEP_NEWLINES = {c: e for c, e in _CONTROL.items() if c != 0x0A}


def shown(text: str, *, newlines: bool = False, keep: str = "") -> str:
    """Text from files or the index (paths, OCR text, error messages) as the terminal should show
    it: control characters as visible \\xNN, never sent as they are. A file name can hold escape
    sequences that retitle or clear the terminal, or (OSC 52) write the clipboard."""
    table = _CONTROL_KEEP_NEWLINES if newlines else _CONTROL
    if keep:
        table = {c: e for c, e in table.items() if chr(c) not in keep}
    return text.translate(table)
