"""Wording: how results, runs and changes are described to the user, in any frontend."""
from __future__ import annotations

import json

from shotsearch.common.actions import CategoriesOutcome, SettingsOutcome
from shotsearch.common.overview import Overview
from shotsearch.core import (
    IndexReport,
    ModelState,
    ModelStatus,
    ProgressEvent,
    ReembedReport,
    SearchMode,
    SearchResult,
    Stage,
)

MODES = (
    ("Hybrid", SearchMode.HYBRID, "Text in the image and what it shows, combined"),
    ("Text", SearchMode.TEXT, "Only the text in the image (instant, no model)"),
    ("Description", SearchMode.SEMANTIC, "Only what the image shows"),
)
DEFAULT_LIMIT = 50


def category_label(result: SearchResult) -> str:
    """Category and how clearly it won, e.g. "meme 0.81"."""
    return f"{result.category or '?'} {result.category_score or 0:.2f}"


def match_label(result: SearchResult) -> str:
    """What the search knows about this hit: its fused score and, if any, the cosine similarity."""
    parts = []
    if result.score:
        parts.append(f"score {result.score:.4f}")
    if result.similarity is not None:
        parts.append(f"similarity {result.similarity:.3f}")
    return " · ".join(parts)


def model_status_text(status: ModelStatus) -> str:
    if status.state is ModelState.NOT_LOADED:
        return "Model: not loaded"
    if status.state is ModelState.LOADING:
        return f"Model: {'downloading' if status.downloading else 'loading'} {status.model}…"
    if status.state is ModelState.READY:
        return "Model: ready"
    return "Model: failed"


def stats_text(overview: Overview) -> str:
    """The index in one line: its size and what needs attention."""
    st, pending = overview.stats, overview.pending
    text = f"{st.total} images · {st.with_text} with text"
    if st.errors:
        text += f" · {st.errors} failed"
    if overview.stale:
        text += " · categories changed: recategorize"
    if pending and pending.model_change:
        text += " · model change pending"
    if pending and pending.stale_ocr:
        text += f" · {pending.stale_ocr} with text from other OCR settings"
    if overview.problem:
        text += " · a settings file is not usable"
    return text


def progress_text(event: ProgressEvent) -> str:
    """One line for a progress event of an index or re-embed run."""
    if event.stage is Stage.SCAN:
        return f"Scanning… {event.current} files  {event.path}"
    if event.stage is Stage.MODELS:
        return "Loading models…"
    if event.stage in (Stage.ANALYSE, Stage.REEMBED):
        return f"{event.current}/{event.total}  {event.path}" if event.path else f"0/{event.total}"
    return event.message


def summarize_index(report: IndexReport, keep_missing: bool) -> str:
    """The outcome of an index run in words, for the summary box."""
    plan = report.plan
    if plan is None:
        return "Cancelled while scanning. Nothing was changed."
    missing = "kept" if keep_missing else "removed from the index"
    lines = [
        f"{len(plan.analyse):6} to analyse (new or changed)",
        f"{len(plan.moved):6} moved or renamed (analysis reused)",
        f"{plan.duplicates:6} duplicates (analysis copied)",
        f"{len(plan.touched):6} touched (same content, new date)",
        f"{len(plan.missing):6} missing from disk ({missing})",
        *([f"{len(plan.excluded):6} in excluded folders (removed from the index)"] if plan.excluded else []),
        f"{len(plan.excluded_dirs):6} excluded folders skipped",
        f"{plan.unchanged:6} unchanged",
    ]
    for held in plan.held_back:
        lines.append(f"{len(held.entries):6} missing but kept: {held.folder} is empty (drive not mounted?). "
                     "If they are really gone, delete that empty folder and index again.")
    if report.dry_run:
        head = "Dry run: this is what indexing would do. Nothing was written."
        if plan.analyse:
            lines.append(f"Would load OCR and {plan.model} to analyse {len(plan.analyse)} image(s).")
    elif report.cancelled:
        head = (f"Cancelled. {report.analysed} of {len(plan.analyse)} image(s) were analysed and are kept; "
                "run it again to continue.")
    else:
        head = f"Done. Analysed {report.analysed} image(s)."
    if report.errors:
        lines.append(f"{report.errors} image(s) failed; tick “Retry failed” to try them again.")
    if report.kept:
        lines.append(f"{report.kept} image(s) could not be analysed again and keep their earlier analysis.")
    lines += plan.warnings
    return "\n".join([head, *lines])


def _broken_file(diff) -> list[str]:
    """What happens to a file that cannot be read when it is replaced."""
    if not diff.broken:
        return []
    if diff.dry_run:
        return [f"{diff.path} cannot be read ({diff.broken}); it would be replaced, and kept as a backup."]
    return [f"{diff.path} could not be read ({diff.broken}); the old file was kept as {diff.backup}."]


def describe_categories(outcome: CategoriesOutcome) -> str:
    diff, plan = outcome.diff, outcome.plan
    would = "would be " if diff.dry_run else ""
    lines = ["Preview: nothing has been written." if diff.dry_run else f"Wrote {diff.path}."]
    lines += _broken_file(diff)
    if not diff.existed:
        lines.append(f"{diff.path} {would}created.")
    for name, prompt in diff.added.items():
        lines.append(f"  + {name}: {prompt}")
    for name, prompt in diff.removed.items():
        lines.append(f"  - {name}: {prompt}")
    for name, (old, new) in diff.changed.items():
        lines.append(f"  ~ {name}: {old}  ->  {new}")
    if not (diff.added or diff.removed or diff.changed):
        lines.append("The category list itself is unchanged.")
    if plan is None:
        lines.append("No images are indexed yet, so there is nothing to re-label.")
    elif plan.cancelled:
        lines.append("Cancelled before the images were re-labelled.")
    else:
        verb = "would change" if plan.dry_run else "changed"
        lines.append(f"{plan.changed} of {plan.total} image(s) {verb} category.")
        lines += [f"  {c.old or '-'} -> {c.new}: {c.count}" for c in plan.changes]
    return "\n".join(lines)


def describe_reembed(reembed: ReembedReport) -> list[str]:
    """A re-embed (or its dry run) in words. Empty if the index already uses the model."""
    if not reembed.needed:
        return []
    lines = []
    if reembed.dry_run:
        lines.append(f"The index would switch from {reembed.model_from} to {reembed.model_to}: "
                     f"{reembed.to_embed} image(s) to embed again, the text is kept.")
        if reembed.staged:
            lines.append(f"  {reembed.staged} image(s) are already done from an interrupted run.")
        if reembed.missing:
            lines.append(f"  {len(reembed.missing)} image(s) are missing from disk and would lose their "
                         "embedding (they are still found by text).")
        lines.append("  A model that is not on this computer yet is downloaded first.")
    elif reembed.applied:
        lines.append(f"The index now uses {reembed.model_to}: "
                     f"embedded {reembed.embedded + reembed.staged} image(s).")
        if reembed.caught_up:
            lines.append(f"  {reembed.caught_up} of them were indexed while it ran.")
        if reembed.missing:
            lines.append(f"  {len(reembed.missing)} image(s) are missing from disk and have no embedding now. "
                         "They are listed as failed: if they are only out of reach (a drive that is not "
                         "mounted), indexing with “Retry failed” embeds them once they are back.")
        if reembed.errors:
            lines.append(f"  {reembed.errors} image(s) could not be embedded; they are listed as failed, "
                         "and indexing with “Retry failed” tries them again.")
    elif reembed.unsettled:
        lines.append(f"Not switched yet: images kept being added while it ran. The {reembed.embedded} embedded "
                     f"so far are kept; run it again to finish. Search still uses {reembed.model_from}.")
    else:
        lines.append(f"Cancelled after {reembed.embedded} image(s). They are kept: Apply again to continue. "
                     f"Search still uses {reembed.model_from}.")
    return lines


def describe_settings(outcome: SettingsOutcome) -> str:
    diff, reembed, pending = outcome.diff, outcome.reembed, outcome.pending
    dry = diff.dry_run
    lines = ["Preview: nothing has been written." if dry else f"Wrote {diff.path}."]
    lines += _broken_file(diff)
    for key, (old, new) in diff.changed.items():
        lines.append(f"  {key}: {_show(old)}  ->  {_show(new)}")
    if not diff.changed:
        lines.append("The settings themselves are unchanged.")
    if "db" in diff.changed:
        lines.append("The profile " + ("would be" if dry else "is") + " reopened on that index file. "
                     "The old file stays where it is; nothing is copied.")

    if reembed is not None and reembed.needed:
        lines += describe_reembed(reembed)
    if pending.stale_ocr:
        would = "would have" if dry else "have"
        lines.append(f"{pending.stale_ocr} image(s) {would} text from other OCR settings. To redo them, tick "
                     "“Redo text with the current OCR settings” in the index panel.")
    return "\n".join(lines)


def _show(value) -> str:
    if value is None:
        return "(not set)"
    return json.dumps(value, ensure_ascii=False) if isinstance(value, dict | list) else str(value)
