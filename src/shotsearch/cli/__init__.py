"""shotsearch: OCR + semantic search and categorisation for screenshots and memes.

The command-line frontend: parses arguments, calls shotsearch.core, prints what
comes back. Pipeline per image (see shotsearch.core):
  1. RapidOCR (PP-OCR ONNX models, bundled) -> text, stored in an SQLite FTS5
     trigram index so partial words match (whole words are listed first).
  2. SigLIP 2 image embedding -> stored as float32 blobs; used for searching by
     description ("cat on keyboard") and for zero-shot categories.
  3. Category = the closest prompt from a user-editable category list.

Search fuses full-text and embedding results with reciprocal rank fusion.
Files are tracked by size+mtime and sha256, so moved or duplicated files are
not re-analysed.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import sys
from pathlib import Path

from shotsearch.cli.picker import fzf_available, pick
from shotsearch.cli.render import (
    Progress,
    Style,
    die,
    held_back_lines,
    on_windows,
    print_paths,
    print_plan,
    shown,
    tilde,
    use_utf8,
    warn,
)
from shotsearch.core import (
    DEFAULT_MODEL,
    DEFAULT_PROFILE,
    HL_END,
    HL_START,
    PROG,
    EmptyQueryError,
    IndexOptions,
    MissingDependencyError,
    ModelManager,
    ModelMismatchError,
    ModelStatus,
    NoEmbeddingsError,
    NoFoldersError,
    ProgressEvent,
    SearchMode,
    SearchQuery,
    SearchResult,
    ShotSearch,
    ShotsearchError,
    Stage,
    config_dir,
    create_profile,
    default_db,
    default_jobs,
    list_profiles,
    load_image,
    resolve_profile,
    selected_profile_name,
)

DEVICE_HELP = "torch device: auto, cpu, cuda (default: config.json, else auto)"
GUI_MISSING = ("the GUI needs PySide6, which is not installed. Install the `gui` extra: "
               "`uv sync --extra gui`, or `pip install 'shotsearch[gui]'`")
TUI_MISSING = ("the TUI needs Textual and textual-image, which are not installed. Install the `tui` extra: "
               "`uv sync --extra tui`, or `pip install 'shotsearch[tui]'`")
TUI_IMAGES = ("auto", "kitty", "sixel", "halfcell", "unicode")


def error_message(e: ShotsearchError) -> str:
    """Core errors in the CLI's words (flags and subcommands the core knows nothing about)."""
    if isinstance(e, ModelMismatchError):
        return (f"index was built with {e.stored}; mixing embedding models breaks search. "
                f"Use --model {e.stored}, switch the index with `{PROG} reembed --model {e.requested}`, "
                "or start a new index with --db.")
    if isinstance(e, EmptyQueryError):
        return "give a query, a --category, or both"
    if isinstance(e, NoEmbeddingsError):
        return "index has no embeddings yet; run `index` first"
    if isinstance(e, NoFoldersError):
        return f'give the folders to index, or list them as "folders" in {e.settings_path}'
    if isinstance(e, MissingDependencyError):
        if e.component == "ocr":
            return "rapidocr is not installed (pip install rapidocr onnxruntime)"
        return ("torch and transformers are needed for embeddings: install the `cpu` or `rocm` extra, "
                "e.g. `uv sync --extra cpu` (or use `search -t`)")
    return str(e)


def on_model_status(status: ModelStatus):
    if status.downloading:
        print(f"{PROG}: fetching {shown(str(status.model))} from Hugging Face", file=sys.stderr)


def open_app(args) -> ShotSearch:
    """The index and models for this run. Opens nothing yet, but reads config.json (for the device)."""
    models = ModelManager(download_progress=True)
    models.subscribe(on_model_status)
    # an explicit --db wins; otherwise the profile decides where its index is
    app = ShotSearch(args.db if args.db_given else None, models=models, profile=resolve_profile(args.profile))
    models.set_device(getattr(args, "device", None) or app.settings().device)  # flag, else config.json
    return app


def warn_if_categories_stale(app: ShotSearch):
    if app.categories_stale():
        warn(f"categories have changed since images were labelled; run `{PROG} recategorize`")


def warn_if_pending(app: ShotSearch, ocr_params: dict | None = None, ocr: bool = True):
    """Say what in the index lags behind config.json: the embedding model, the OCR settings."""
    pending = app.pending(ocr_params)
    if pending.model_change:
        warn(f"index uses {pending.index_model} but config.json asks for {pending.wanted_model}; "
             f"run `{PROG} reembed`")
    if ocr and pending.stale_ocr:
        warn(f"{pending.stale_ocr} image(s) have text from other OCR settings; "
             f"redo them with `{PROG} index --redo-ocr`")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

class StageProgress:
    """Turns the core's progress events for one stage into the terminal progress line."""

    def __init__(self, stage: Stage = Stage.ANALYSE, label: str = "analysing"):
        self.stage, self.label = stage, label
        self.progress: Progress | None = None

    def __call__(self, event: ProgressEvent):
        if event.stage is not self.stage:
            return
        if self.progress is None:
            self.progress = Progress(event.total, self.label)
        self.progress.total = event.total  # a re-embed's grows when images are indexed meanwhile
        if event.current > self.progress.n:  # not for an event that only reports the new total
            self.progress.advance(event.current, event.path)

    def done(self):
        if self.progress:
            self.progress.done()


def cmd_index(app: ShotSearch, args):
    opts = IndexOptions(paths=args.paths, exclude=args.exclude or [], keep_missing=args.keep_missing,
                        retry_errors=args.retry_errors, force=args.force, redo_ocr=args.redo_ocr, no_ocr=args.no_ocr, ocr_params=args.ocr_params,
                        model=args.model, batch_size=args.batch_size, jobs=args.jobs,
                        remove_unreachable=args.remove_unreachable)
    plan = app.plan_index(opts, dry_run=args.dry_run)
    warn_if_categories_stale(app)
    warn_if_pending(app, args.ocr_params, ocr=not (args.redo_ocr or args.force))
    for message in plan.warnings:
        warn(message)
    print_plan(plan, args.dry_run, args.keep_missing, args.verbose)
    warn_if_held_back(plan.held_back)
    if args.dry_run:
        if plan.analyse:
            print(f"  would load OCR + {shown(plan.model)} and analyse {len(plan.analyse)} image(s)")
        return 0
    progress = StageProgress()
    report = app.apply_index(plan, opts, progress=progress)
    progress.done()
    if report.errors:
        warn(f"{report.errors} image(s) failed; see `{PROG} stats --errors`, retry with --retry-errors")
    if report.kept:
        warn(f"{report.kept} image(s) could not be analysed again and keep their earlier analysis")
    return 0


def warn_if_held_back(held_back):
    if held_back:
        n = sum(len(h.entries) for h in held_back)
        warn(f"kept {n} entries whose folder is empty, as an unmounted drive's is; "
             "if the files are really gone, use --remove-unreachable")


def cmd_prune(app: ShotSearch, args):
    plan = app.prune(args.paths or None, dry_run=args.dry_run, remove_unreachable=args.remove_unreachable)
    prefix = "[dry-run] " if args.dry_run else ""
    what = "would be removed" if args.dry_run else "removed from index"
    print(f"{prefix}{len(plan.missing)} index entries point to missing files ({what})")
    for line in held_back_lines(plan.held_back):
        print("  " + line)
    if args.dry_run or args.verbose:
        for _, path in plan.missing:
            print(f"  missing  {tilde(path)}")
    warn_if_held_back(plan.held_back)
    return 0


def run_search(app: ShotSearch, args) -> list[SearchResult]:
    mode = SearchMode.TEXT if args.text else SearchMode.SEMANTIC if args.semantic else SearchMode.HYBRID
    return app.search(SearchQuery(text=" ".join(args.query), mode=mode, category=args.category,
                                  limit=args.limit, min_sim=args.min_sim, whole_words=args.whole_words))


def cmd_search(app: ShotSearch, args):
    results = run_search(app, args)
    if args.json:
        print(json.dumps([{"path": r.path, "category": r.category, "category_score": r.category_score,
                           "score": r.score, "similarity": r.similarity, "snippet": r.snippet_plain}
                          for r in results], ensure_ascii=False, indent=2))
    elif args.paths or args.null:
        print_paths([r.path for r in results], null=args.null)
    else:
        s = Style(sys.stdout.isatty())
        if not results:
            print(f"{s.d}no matches{s.r}", file=sys.stderr)
        for i, r in enumerate(results, 1):
            cat = f"{shown(r.category or '?')} {r.category_score or 0:.2f}"
            print(f"{s.d}{i:3}.{s.r} {s.y}{cat:<16}{s.r} {s.b}{tilde(r.path)}{s.r}")
            snip = shown(" ".join(r.snippet.split()), keep=HL_START + HL_END)
            if snip:
                snip = snip.replace(HL_START, s.hl).replace(HL_END, s.hl_end)
                print(f"     {s.d}{snip}{s.r}")
    return 0 if results else 1


def refuse_on_windows(command: str):
    """The TUI and `pick` are not supported on Windows: say so at once instead of failing on the way."""
    if on_windows():
        die(f"`{PROG} {command}` is not supported on Windows; use `{PROG} gui` or `{PROG} search`")


def cmd_pick(app: ShotSearch, args):
    refuse_on_windows("pick")
    if not fzf_available():
        die("fzf is not installed")
    results = run_search(app, args)
    if not results:
        print("no matches", file=sys.stderr)
        return 1
    app.close()  # fzf may stay open for a long time: don't hold the index meanwhile
    return pick(results, app.db_path, null=args.null)


def cmd_show(app: ShotSearch, args):
    r = app.get_image(args.path)
    s = Style(sys.stdout.isatty())
    print(f"{s.b}{tilde(r.path)}{s.r}")
    print(f"  category  {shown(str(r.category))} ({(r.category_score or 0):.2f})")
    print(f"  size      {r.width}x{r.height}, {r.size} bytes")
    if r.ocr_conf is not None:
        print(f"  ocr conf  {r.ocr_conf:.2f}")
    if r.error:
        print(f"  error     {shown(r.error)}")
    if r.description:
        print(f"\n{s.b}Description{s.r}\n{shown(r.description, newlines=True)}")
    print(f"\n{s.b}Text{s.r}\n{shown(r.ocr_text, newlines=True) or s.d + '(none)' + s.r}")
    return 0


def cmd_thumbnail(_app: None, args):
    """The image shotsearch reads from a file, as PNG on stdout: a video's frame (the one Thunar
    shows), an image upright. Opens no index (needs_app=False). `pick` previews videos with it."""
    if sys.stdout is None or sys.stdout.isatty():
        die(f"not writing a PNG to the terminal; redirect it: {PROG} thumbnail PATH > frame.png")
    try:
        im = load_image(Path(args.path))
    except Exception as e:  # noqa: BLE001 - whatever stops it being read, as `index` records it
        die(f"{args.path}: {type(e).__name__}: {e}")
    im.save(sys.stdout.buffer, "PNG", compress_level=1)  # for a pipe: fast rather than small
    sys.stdout.buffer.flush()
    return 0


def cmd_stats(app: ShotSearch, args):
    st = app.stats(with_errors=args.errors)
    print(f"index      {tilde(str(app.db_path))}")
    print(f"model      {shown(st.model or '-')}")
    print(f"images     {st.total} ({st.with_text} with text, {st.errors} errors)")
    print("categories:")
    for c in st.categories:
        print(f"  {shown(c.name or '-'):<16} {c.count:6}   avg score {c.avg_score or 0:.2f}")
    for path, error in st.error_files:
        print(f"  {tilde(path)}: {shown(error)}")
    warn_if_categories_stale(app)
    warn_if_pending(app)
    return 0


def cmd_recategorize(app: ShotSearch, args):
    plan = app.recategorize(dry_run=args.dry_run)
    if not plan.total:
        return 0
    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}{plan.changed} of {plan.total} image(s) change category")
    for c in plan.changes:
        print(f"  {shown(c.old or '-'):>14} -> {shown(c.new):<14} {c.count}")
    return 0


def cmd_categories(app: ShotSearch, args):
    p = app.categories_path
    if args.init:
        app.init_categories(dry_run=args.dry_run)
        if args.dry_run:
            print(f"[dry-run] would write categories to {shown(str(p))}")
        else:
            print(f"wrote {shown(str(p))}; edit it, then run `{PROG} recategorize`")
        return 0
    print(f"categories ({shown(str(app.categories_source() or 'built-in defaults'))}):")
    for name, prompt in app.categories().items():
        print(f"  {shown(name):<14} {shown(prompt)}")
    return 0


def cmd_reembed(app: ShotSearch, args):
    progress = StageProgress(Stage.REEMBED, "embedding")
    report = app.reembed(args.model, dry_run=args.dry_run, batch_size=args.batch_size, jobs=args.jobs,
                         progress=progress)
    progress.done()
    prefix = "[dry-run] " if args.dry_run else ""
    if not report.needed:
        why = (f"the index already uses {shown(report.model_to)}" if report.model_from
               else f"the index has no embeddings yet; the next `index` uses {shown(report.model_to)}")
        print(f"{prefix}nothing to re-embed: {why}")
        return 0
    if args.dry_run:
        print(f"{prefix}re-embed {shown(str(report.model_from))} -> {shown(report.model_to)}:")
        print(f"  {report.to_embed:6} image(s) to embed")
        print(f"  {report.staged:6} already embedded by an interrupted run")
        print(f"  {len(report.missing):6} missing from disk (lose their embedding; still found by text)")
        for path in report.missing:
            print(f"  missing  {tilde(path)}")
        return 0
    if report.unsettled:
        warn(f"images kept being added while it ran, so the index still uses {report.model_from}; "
             f"the {report.embedded} embedded so far are kept: run `{PROG} reembed` again to finish")
        return 1
    reused = f", {report.staged} more from an interrupted run" if report.staged else ""
    late = f" ({report.caught_up} indexed while it ran)" if report.caught_up else ""
    print(f"index now uses {shown(report.model_to)}: embedded {report.embedded} image(s){late}{reused}")
    if report.missing:
        warn(f"{len(report.missing)} image(s) are missing from disk and have no embedding now: "
             f"`{PROG} index` drops those that are gone; for those that are only out of reach (a drive "
             f"that is not mounted), run `{PROG} index --retry-errors` once they are back")
    if report.errors:
        warn(f"{report.errors} image(s) could not be embedded; see `{PROG} stats --errors`, "
             f"retry with `{PROG} index --retry-errors`")
    return 0


def cmd_config(app: ShotSearch, args):
    p = app.settings_path
    if args.init:
        app.init_settings(dry_run=args.dry_run)
        if args.dry_run:
            print(f"[dry-run] would write the current settings to {shown(str(p))}")
        else:
            print(f"wrote {shown(str(p))}; edit it, then see `{PROG} stats` for what needs redoing")
        return 0
    settings = app.settings()
    pending = app.pending()
    src = str(p) if p.exists() else "built-in defaults"
    if not app.profile.is_default:
        base = resolve_profile(None).settings_path
        src = (f"profile {app.profile.label}: {p if p.exists() else 'no config.json of its own'}; "
               f"other keys from {base if base.exists() else 'the built-in defaults'}")
    print(f"settings ({shown(src)}):")
    model = shown(settings.embedding_model) if settings.embedding_model else None
    ocr = shown(json.dumps(settings.ocr, ensure_ascii=False)) if settings.ocr else None
    print(f"  embedding model  {model or f'(not set: the index decides, else {DEFAULT_MODEL})'}")
    print(f"  device           {shown(settings.device)}")
    print(f"  ocr              {ocr or '(RapidOCR defaults)'}")
    for n, folder in enumerate(app.folders()):
        print(f"  {'folders' if n == 0 else '':<16} {tilde(str(folder))}")
    for n, folder in enumerate(app.excluded()):
        print(f"  {'exclude' if n == 0 else '':<16} {tilde(str(folder))}")
    print(f"index ({shown(str(app.db_path))}):")
    print(f"  embedding model  {shown(pending.index_model or '-')}")
    warn_if_pending(app)
    return 0


def cmd_profiles(_app: None, args):
    """Opens no index of its own (needs_app=False): it must work while the selected profile is missing
    or a config.json is broken, to show what there is and to make the profile."""
    if args.create:
        profile = create_profile(args.create, dry_run=args.dry_run)
        if args.dry_run:
            print(f"[dry-run] would create profile {profile.label} in {shown(str(profile.config_dir))}")
        else:
            print(f"created profile {profile.label} ({shown(str(profile.config_dir))}); use it with `{PROG} --profile "
                  f"{profile.label} ...`. It uses the default profile's categories and models until it has its own.")
        return 0
    try:
        current = resolve_profile(args.profile).name
    except ShotsearchError as e:  # e.g. SHOTSEARCH_PROFILE names one that is gone: list them anyway
        warn(error_message(e))
        current = ...  # matches no profile
    models = ModelManager()  # loads nothing: only the sizes are shown
    print(f"profiles ({shown(str(config_dir() / 'profiles'))}):")
    for name in [None, *list_profiles()]:
        mark = "*" if name == current else " "
        label = name or DEFAULT_PROFILE
        try:
            db = args.db if args.db_given and name == current else None  # --db stands in for the current one's
            other = ShotSearch(db, models=models, profile=resolve_profile(name))
            try:
                print(f"{mark} {label:<14} {other.stats().total:6} images  {tilde(str(other.db_path))}")
                for folder in other.folders():
                    print(f"    folder  {tilde(str(folder))}")
                for folder in other.excluded():
                    print(f"    exclude {tilde(str(folder))}")
            finally:
                other.close()
        except ShotsearchError as e:
            print(f"{mark} {label:<14}      ? images  ({shown(str(e))})")
    return 0


def cmd_gui(_app: ShotSearch, args):
    try:
        from shotsearch.gui import run
    except ImportError as e:
        if (e.name or "").split(".")[0] != "PySide6":
            raise
        die(GUI_MISSING)
    return run(db_path=args.db if args.db_given else None, device=args.device, profile=args.profile)


def cmd_tui(_app: ShotSearch, args):
    refuse_on_windows("tui")
    try:
        # importing it asks the terminal what graphics it supports: must happen before the app starts
        from shotsearch.tui import run
    except ImportError as e:
        if (e.name or "").split(".")[0] not in ("textual", "textual_image"):
            raise
        die(TUI_MISSING)
    return run(db_path=args.db if args.db_given else None, device=args.device, profile=args.profile,
               images=args.images)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return n


def json_object(value: str) -> dict:
    try:
        data = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"invalid JSON: {e}") from None
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return data


class StoreDb(argparse.Action):
    """Stores --db and notes that it was given: only then does it override the profile's index."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.db, namespace.db_given = values, True


def build_parser():
    from shotsearch import __version__
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0],
                                 epilog="exit status: 0 done; 1 no matches (search, pick), or a reembed to run again; 2 error")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--db", type=Path, default=default_db(), action=StoreDb,
                    help="index database (default: %(default)s; env SHOTSEARCH_DB)")
    ap.add_argument("--profile", default=selected_profile_name(), metavar="NAME",
                    help="use this profile's index, categories and settings (env SHOTSEARCH_PROFILE; "
                         "see `profiles`)")
    ap.set_defaults(db_given=False, needs_app=True)  # needs_app: open the index (open_app) for the command
    # --db and --profile are also accepted after the subcommand; SUPPRESS keeps an
    # absent one from overwriting the value parsed before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=argparse.SUPPRESS, action=StoreDb,
                        help="index database (may also be given before the command)")
    common.add_argument("--profile", default=argparse.SUPPRESS, metavar="NAME",
                        help="profile to use (may also be given before the command)")

    class CommandParser(argparse.ArgumentParser):  # every command also takes --db and --profile
        def __init__(self, **kwargs):
            super().__init__(parents=[common], **kwargs)

    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=CommandParser)

    p = sub.add_parser("index", help="add/update images (also handles moves, duplicates, deletions)")
    p.add_argument("paths", nargs="*", help="directories or image files (default: \"folders\" in config.json)")
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would change; write nothing")
    p.add_argument("-v", "--verbose", action="store_true", help="with --dry-run, list every file")
    p.add_argument("--exclude", action="append", metavar="DIR",
                   help="skip this folder and everything below it, removing what the index has there "
                        "(repeatable; on top of \"exclude\" in config.json)")
    p.add_argument("--keep-missing", action="store_true", help="don't drop index entries for deleted files")
    p.add_argument("--remove-unreachable", action="store_true",
                   help="also drop entries whose folder is empty (kept by default: the drive may not be mounted)")
    p.add_argument("--retry-errors", action="store_true", help="re-analyse images that failed before")
    p.add_argument("--force", action="store_true",
                   help="re-analyse every image under the paths (e.g. after indexing with --no-ocr)")
    p.add_argument("--redo-ocr", action="store_true",
                   help="re-analyse the images whose text came from other OCR settings than the current ones")
    p.add_argument("--no-ocr", action="store_true", help="skip OCR (embeddings/categories only)")
    p.add_argument("--ocr-params", metavar="JSON", type=json_object,
                   help='extra RapidOCR params, e.g. \'{"Global.max_side_len": 4000}\' '
                        "(on top of \"ocr\" in config.json)")
    p.add_argument("--model", default=None,
                   help=f"embedding model (default: the index's, else config.json, else {DEFAULT_MODEL})")
    p.add_argument("--device", default=None, help=DEVICE_HELP)
    p.add_argument("--batch-size", type=positive_int, default=16, help="images per embedding batch")
    p.add_argument("-j", "--jobs", type=positive_int, default=default_jobs(),
                   help="images loaded and OCR'd in parallel (default: %(default)s)")
    p.set_defaults(func=cmd_index)

    for name, func, hlp in (("search", cmd_search, "search by text in the image and/or description"),
                            ("pick", cmd_pick, "search, then choose results in fzf with previews")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("query", nargs="*")
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("-t", "--text", action="store_true", help="OCR text only (fast, no model load)")
        mode.add_argument("-s", "--semantic", action="store_true", help="description/embedding only")
        p.add_argument("-w", "--whole-words", action="store_true",
                       help="text matches only where each word of the query is a whole word "
                            "(otherwise: text search also finds parts of words, hybrid the starts of words)")
        p.add_argument("-c", "--category", help="only this category")
        p.add_argument("-k", "--limit", type=positive_int, default=20)
        p.add_argument("--min-sim", type=float, metavar="X",
                       help="drop embedding matches with cosine similarity below X "
                            "(see \"similarity\" in --json output to pick a value)")
        p.add_argument("--device", default=None, help=DEVICE_HELP)
        null_help = "each path ended by a NUL instead of a line break, for xargs -0 (none left out)"
        if name == "search":
            out = p.add_mutually_exclusive_group()
            out.add_argument("--paths", action="store_true",
                             help="print paths only (one with a line break in it is left out: see -0)")
            out.add_argument("-0", "--null", action="store_true", help=f"print paths only, {null_help}")
            out.add_argument("--json", action="store_true")
        else:
            p.add_argument("-0", "--null", action="store_true", help=f"print the chosen paths {null_help}")
        p.set_defaults(func=func)

    p = sub.add_parser("show", help="show what is stored for an image")
    p.add_argument("path")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("thumbnail", help="write the image read from a file as PNG to stdout: for a video, "
                                         "the frame it is indexed by")
    p.add_argument("path")
    p.set_defaults(func=cmd_thumbnail, needs_app=False)

    p = sub.add_parser("stats", help="index summary")
    p.add_argument("--errors", action="store_true", help="list images that failed")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("recategorize", help="re-run categories from stored embeddings (fast)")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.add_argument("--device", default=None, help=DEVICE_HELP)
    p.set_defaults(func=cmd_recategorize)

    p = sub.add_parser("categories", help="list categories, or --init a categories.json to edit")
    p.add_argument("--init", action="store_true")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.set_defaults(func=cmd_categories)

    p = sub.add_parser("reembed", help="switch the index to another embedding model, keeping the OCR text")
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would be embedded; write nothing")
    p.add_argument("--model", default=None, help="the model to switch to (default: config.json)")
    p.add_argument("--device", default=None, help=DEVICE_HELP)
    p.add_argument("--batch-size", type=positive_int, default=16, help="images per embedding batch")
    p.add_argument("-j", "--jobs", type=positive_int, default=default_jobs(),
                   help="images loaded in parallel (default: %(default)s)")
    p.set_defaults(func=cmd_reembed)

    p = sub.add_parser("config", help="show the settings (models, device), or --init a config.json to edit")
    p.add_argument("--init", action="store_true")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("profiles", help="list the profiles (separate indexes), or --create one")
    p.add_argument("--create", metavar="NAME", help="make a new profile")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.set_defaults(func=cmd_profiles, needs_app=False)

    p = sub.add_parser("prune", help="drop index entries whose file is gone (index does this too, "
                                     "and also recognises moved files)")
    p.add_argument("paths", nargs="*", help="only entries under these directories (default: all)")
    p.add_argument("--remove-unreachable", action="store_true",
                   help="also drop entries whose folder is empty (kept by default: the drive may not be mounted)")
    p.add_argument("-n", "--dry-run", action="store_true", help="show what would be removed; write nothing")
    p.add_argument("-v", "--verbose", action="store_true", help="list the removed entries")
    p.set_defaults(func=cmd_prune)

    p = sub.add_parser("gui", help="open the graphical interface (needs the `gui` extra)")
    p.add_argument("--device", default=None, help=DEVICE_HELP)
    p.set_defaults(func=cmd_gui, needs_app=False)  # it opens the profile itself

    p = sub.add_parser("tui", help="open the terminal interface (needs the `tui` extra)")
    p.add_argument("--device", default=None, help=DEVICE_HELP)
    p.add_argument("--images", choices=TUI_IMAGES, default=None,
                   help="how to draw images: auto (ask the terminal), kitty (kitty graphics protocol), "
                        "sixel, halfcell or unicode (default: env SHOTSEARCH_TUI_IMAGES, else auto)")
    p.set_defaults(func=cmd_tui, needs_app=False)  # it opens the profile itself
    return ap


def closed_pipe(e: OSError, windows: bool, stdout_tty: bool) -> bool:
    """Whether `e` means that whoever reads stdout has gone, as `head -1` does after one line.
    Windows can say so with EINVAL instead of a BrokenPipeError, but it also gives EINVAL for a file
    name it does not allow: that error names the file, and is a real one."""
    if isinstance(e, BrokenPipeError):
        return True
    return windows and e.errno == errno.EINVAL and e.filename is None and not stdout_tty


def main(argv=None):
    if on_windows():
        use_utf8(sys.stdout, sys.stderr)
    args = build_parser().parse_args(argv)

    app = None
    try:
        if args.needs_app:  # no connection or model yet: those are created on first use
            app = open_app(args)
        return args.func(app, args)
    except ShotsearchError as e:
        die(error_message(e))
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except OSError as e:  # e.g. `shotsearch search --paths x | head -1`
        if not closed_pipe(e, on_windows(), sys.stdout is not None and sys.stdout.isatty()):
            raise
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
        return 141
    finally:
        if app is not None:
            app.close()


if __name__ == "__main__":
    sys.exit(main())
