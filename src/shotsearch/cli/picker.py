"""`shotsearch pick`: choose among search results interactively in fzf, with image previews."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from shotsearch.cli.render import die, print_paths
from shotsearch.core import SearchResult


def fzf_available() -> bool:
    return shutil.which("fzf") is not None


def pick(results: list[SearchResult], db_path: Path, null: bool = False) -> int:
    """Show the results in fzf, print the chosen paths (see `print_paths`), return fzf's exit code.
    Paths go to fzf and come back NUL-separated: a line break in a name cannot split it in two.
    fzf itself draws control characters in them harmlessly (it drops ESC, BEL and C1)."""
    if not fzf_available():
        die("fzf is not installed")
    if shutil.which("chafa"):
        # chafa cannot read videos: their frame comes from `thumbnail`, through a pipe
        chafa = "chafa --size=${FZF_PREVIEW_COLUMNS}x${FZF_PREVIEW_LINES}"
        preview = f"{chafa} {{}} 2>/dev/null || {shlex.quote(sys.executable)} -m shotsearch thumbnail {{}} | {chafa} -"
    else:
        preview = f"{shlex.quote(sys.executable)} -m shotsearch --db {shlex.quote(str(db_path))} show {{}}"
    # fzf runs --preview through $SHELL; our preview uses POSIX sh syntax (${...}, 2>/dev/null, ||)
    env = {**os.environ, "SHELL": shutil.which("sh") or "/bin/sh"}
    proc = subprocess.run(
        ["fzf", "--multi", "--read0", "--print0", "--preview", preview, "--preview-window", "right,60%"],
        input="\0".join(r.path for r in results), text=True, stdout=subprocess.PIPE, check=False, env=env)
    print_paths([p for p in (proc.stdout or "").split("\0") if p], null=null)
    return proc.returncode
