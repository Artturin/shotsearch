"""Each frontend imports only what it needs: the TUI and the shared code never pull in Qt,
the GUI never pulls in Textual (each must work with only its own extra installed)."""
import ast
from pathlib import Path

import pytest

import shotsearch

PACKAGE = Path(shotsearch.__file__).parent


def imported_modules(package: str) -> dict[str, set[str]]:
    out = {}
    for file in sorted((PACKAGE / package).glob("*.py")):
        names = set()
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module)
        out[file.name] = names
    return out


NO_UI = ("argparse", "PySide6", "PyQt6", "textual", "textual_image", "rich", "curses", "tkinter",
         "shotsearch.cli", "shotsearch.gui", "shotsearch.tui")


@pytest.mark.parametrize(("package", "forbidden"), [
    ("core", (*NO_UI, "shotsearch.common")),
    ("common", NO_UI),
    ("tui", ("PySide6", "shotsearch.gui", "shotsearch.cli")),
    ("gui", ("textual", "textual_image", "shotsearch.tui", "shotsearch.cli")),
])
def test_frontends_keep_to_their_own_dependencies(package, forbidden):
    for file, names in imported_modules(package).items():
        bad = [n for n in names if any(n == f or n.startswith(f + ".") for f in forbidden)]
        assert bad == [], f"{package}/{file} imports {bad}"


def test_cli_imports_frontends_only_lazily():
    for file in (PACKAGE / "cli").glob("*.py"):
        for node in ast.parse(file.read_text(encoding="utf-8")).body:  # module level only
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(n.startswith(("shotsearch.gui", "shotsearch.tui", "PySide6", "textual"))
                               for n in names), f"cli/{file.name} imports {names} at module level"
