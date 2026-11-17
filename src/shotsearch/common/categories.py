"""Turning what the user edited into a category list. Raises ValueError with a message for the user."""
from __future__ import annotations


def categories_from_rows(rows: list[tuple[str, str]]) -> dict[str, str]:
    """(name, prompt) rows -> categories. Rows with both parts empty are skipped."""
    categories: dict[str, str] = {}
    for number, (name, prompt) in enumerate(rows, 1):
        name, prompt = name.strip(), prompt.strip()
        if not name and not prompt:
            continue
        if not name or not prompt:
            raise ValueError(f"Row {number} needs both a name and a prompt.")
        if name in categories:
            raise ValueError(f"The name “{name}” is used twice.")
        categories[name] = prompt
    if not categories:
        raise ValueError("At least one category is needed.")
    return categories


def categories_to_text(categories: dict[str, str]) -> str:
    """One `name: prompt` per line, for editing as plain text. A name may contain ":" but not ": "
    (see `names_not_editable_as_text`); a prompt may contain either."""
    return "\n".join(f"{name}: {prompt}" for name, prompt in categories.items())


def names_not_editable_as_text(categories: dict[str, str]) -> list[str]:
    """Names that categories_to_text cannot write so that they read back the same."""
    return [name for name in categories if ": " in name]


def categories_from_text(text: str) -> dict[str, str]:
    """The reverse of categories_to_text: a line splits at its first ": ", or at its first ":" if it
    has no ": " (typed as name:prompt). Blank lines are ignored."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            rows.append(("", ""))
            continue
        name, colon, prompt = line.partition(": ") if ": " in line else line.partition(":")
        if not colon:
            raise ValueError(f"Line {number} needs the form “name: prompt”.")
        rows.append((name, prompt))
    return categories_from_rows(rows)
