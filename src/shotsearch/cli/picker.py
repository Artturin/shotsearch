"""`shotsearch pick`: choose among search results interactively in fzf, with image previews."""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from shotsearch.cli.render import die
from shotsearch.core import SearchResult


def fzf_available() -> bool:
    return shutil.which("fzf") is not None


def pick(results: list[SearchResult], db_path: Path) -> int:
    """Show the results in fzf, print the chosen paths, return fzf's exit code."""
    if not fzf_available():
        die("fzf is not installed")
    if shutil.which("chafa"):
        preview = "chafa --size=${FZF_PREVIEW_COLUMNS}x${FZF_PREVIEW_LINES} {}"
    else:
        preview = f"{shlex.quote(sys.executable)} -m shotsearch --db {shlex.quote(str(db_path))} show {{}}"
    proc = subprocess.run(
        ["fzf", "--multi", "--preview", preview, "--preview-window", "right,60%"],
        input="\n".join(r.path for r in results), text=True, stdout=subprocess.PIPE, check=False)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    return proc.returncode
