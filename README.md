# shotsearch

Search your screenshots and memes by the text in them or by what they show, and
sort them into categories. Everything runs locally.

| Stage | Model | Notes |
|---|---|---|
| OCR | RapidOCR (PP-OCRv6 small, bundled ONNX) | no download, CPU is fine |
| Embeddings | SigLIP 2 (`google/siglip2-base-patch16-224`) | downloaded from Hugging Face on first run |
| Categories | zero-shot against prompts in `categories.json` | change them any time, no re-indexing |
| Storage | SQLite: FTS5 trigram index + float32 vectors | `~/.local/share/shotsearch/index.db` (Windows: `%LOCALAPPDATA%\shotsearch`) |

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).
Python 3.12 or newer (textual-image, used by the TUI, needs it).

```sh
nix develop               # NixOS: provides uv, Python and native libs (also Qt's), then runs `uv sync --extra cpu`
SHOTSEARCH_TORCH=rocm nix develop   # ... the same with the ROCm torch (AMD GPUs)
# elsewhere:
uv sync --extra cpu       # creates .venv
uv sync --extra rocm      # ... or with the ROCm torch instead of the CPU one
uv sync --extra cpu --extra heic   # optional HEIC/HEIF support
uv sync --extra cpu --extra gui    # optional: the Qt GUI (PySide6-Essentials)
uv sync --extra cpu --extra tui    # optional: the terminal UI (Textual + textual-image)
uv run shotsearch --help
uv run pytest             # tests (no models, network or display needed)
uv run ty check           # type check (`uv check` does the same with a ty that uv picks)
uv tool install '.[cpu]'      # optional: put `shotsearch` on your PATH
uv tool install '.[cpu,gui]'  # ... or with the GUI (or '.[cpu,tui]', or '.[cpu,gui,tui]'; `rocm` for `cpu`)
```

`uv sync` installs only the extras it is given, so name them all each time.
torch is in exactly one of the `cpu` and `rocm` extras, and they can't be
combined; without either, embeddings (and so indexing and semantic search)
are unavailable.

A plain `uv sync` installs the `dev` group, which includes PySide6, pytest-qt,
Textual and textual-image so the GUI and TUI tests run. `uv sync --no-dev` (or
`uv tool install`) gives the lean CLI without either.

The `cpu` extra takes torch from PyTorch's CPU-only index, which avoids several
GB of GPU libraries (PyPI's default wheel bundles CUDA). The `rocm` extra takes
`torch==2.14.1+rocm7.2`, the newest self-contained ROCm build: the 2.15 ones
depend on the ROCm SDK for every AMD GPU architecture, 15-25 GB. ROCm torch
still calls the GPU `cuda`, so use `--device cuda` (or `auto`) with it.
Switching between the CPU and GPU doesn't need re-indexing.

A GPU build gains little for indexing: OCR is ~95% of the time and most of that
is CPU-side pre- and post-processing. Measured on a Radeon RX 9060 XT with the
ROCm 7.2 build (6.7 GB) and RapidOCR's torch engine on the GPU: 70-76 s instead
of 81-83 s for 65 images.

### Windows

The GUI and every CLI command run on Windows, except `tui` and `pick`, which are
Linux-only and stop with a message saying so. Use the `cpu` extra: `rocm` is
Linux-only as well.

```powershell
uv sync --extra cpu --extra gui
uv run shotsearch gui
uv tool install '.[cpu,gui]'   # optional: put `shotsearch` on your PATH
```

- Settings (`config.json`, `categories.json`, profiles, and the GUI's
  `shotsearch.ini`) live in `%APPDATA%\shotsearch`. The index lives in
  `%LOCALAPPDATA%\shotsearch\index.db`, out of the roaming profile. Where this
  README says `~/.config/shotsearch` or `~/.local/share/shotsearch`, read those.
  `XDG_CONFIG_HOME` and `XDG_DATA_HOME` still take precedence when set.
- Paths in `config.json` are JSON strings: write `"C:/Users/me/Pictures"` or
  `"C:\\Users\\me\\Pictures"`.
- Indexing a whole drive skips hidden and system folders such as `$RECYCLE.BIN`.
- Without Developer Mode, Hugging Face warns on the first model download that it
  cannot create symlinks. That is harmless; its cache just takes more space.
- Profile names that Windows cannot use for a folder (`con`, `nul`, `com1`, ...)
  are refused on every system.

## Usage

```sh
alias ss='uv run shotsearch'   # the examples use this

ss index -n -v ~/Pictures/Screenshots ~/Pictures/Memes   # dry run: what would change
ss index ~/Pictures/Screenshots ~/Pictures/Memes         # first run analyses everything
ss index --exclude ~/Pictures/Memes/raw ~/Pictures/Memes  # skip a folder inside (also: "exclude" in config.json)

ss search "cargo build failed"     # hybrid: OCR text + meaning
ss search -t nixos-unstable        # text only: instant, no model load
ss search -w cat                   # text must be the whole word: not "catch" or "notification"
ss search -s "cat on a keyboard"   # meaning only
ss search -c meme "monday"         # within one category
ss search -c anime                 # everything in a category, best matches first
ss search -k 100 --json "error"    # more results, machine-readable (includes "similarity")
ss search -0 -t receipt | xargs -0 ls -l   # paths for other programs, exact (--paths: one per line)
ss pick "error"                    # choose in fzf with image previews (chafa); not on Windows
ss show ~/Pictures/Screenshots/x.png
ss stats --errors
ss prune -n                        # index entries whose file is gone (index does this too)
ss gui                             # the graphical interface, see below
```

Text search finds parts of words too ("voic" finds "invoice", so OCR'd paths and
identifiers like `qtdeclarative` are found by "declarative"), and lists the
hits where the words are whole words first, then those where they start a word,
then the rest. Hybrid search takes only whole words and word starts from the
text: "cat" inside "notification" is no sign of a cat. With `-w` both take only
whole words.

Exit status, as grep's: 0 when done, 1 when `search` or `pick` finds nothing
(or `reembed` has to be run again), 2 on an error.

Re-running `index` is incremental:
- Unchanged files are skipped by size and mtime.
- Moved, renamed or duplicated files are matched by sha256, and their OCR and
  embeddings are reused.
- Deleted files are dropped from the index. Use `--keep-missing` to keep them.
- Folders listed in `"exclude"` (see Profiles) or given with `--exclude` are
  not walked, with everything below them. What the index already has there is
  removed, even with `--keep-missing`. A path to index that is inside one is
  skipped with a warning.
- `--force` re-analyses everything under the given paths, e.g. to add OCR text
  to images first indexed with `--no-ocr`.

OCR is nearly all of the indexing time. `-j N` sets how many images are loaded
and OCR'd in parallel (default: half the cores, at most 8).

## Categories

```sh
ss categories --init        # writes ~/.config/shotsearch/categories.json
$EDITOR ~/.config/shotsearch/categories.json
ss recategorize -n          # preview what changes
ss recategorize             # apply (uses stored embeddings, takes seconds)
```

Prompts work best as short descriptions of what the image looks like, e.g.
`"terminal": "a screenshot of a terminal window with text"`.

The number shown next to a category is how clearly it won against the other
categories (softmax, 0 to 1). `index` and `stats` warn when `categories.json`
has changed since the images were labelled.

## Configuration

Which models are used is set in `~/.config/shotsearch/config.json`. Every key is
optional, and without the file everything runs on the defaults.

```json
{
  "embedding_model": "google/siglip2-base-patch16-256",
  "device": "auto",
  "ocr": { "Rec.ocr_version": "PP-OCRv5", "Rec.model_type": "mobile", "Rec.lang_type": "korean" }
}
```

```sh
ss config --init            # write a config.json describing what is in use now
ss config                   # show the settings and the model the index was built with
ss reembed -n               # after changing embedding_model: what would be embedded again
ss reembed                  # switch the index to it; the OCR text is kept
ss index --redo-ocr DIR     # after changing ocr: redo only the images with text from other settings
```

- **`embedding_model`**: any SigLIP checkpoint on Hugging Face; it is downloaded
  on first use. An index holds embeddings from one model. If the file asks for
  another, `index` keeps using the index's model and warns until you run
  `reembed`. That recomputes only embeddings and categories (OCR is most of
  indexing time, and is not repeated), keeps search working on the old
  embeddings until it is finished, and continues where it stopped if interrupted.
- **`device`**: `auto`, `cpu`, `cuda`, ... for the embedding model.
- **`ocr`**: RapidOCR parameters as they are. The ones above pick the
  recognition model; the default is PP-OCRv6 small, which is bundled and covers
  Latin scripts, Chinese and Japanese. Other models are downloaded by RapidOCR
  on first use, into its package directory. `stats` and `index` say how many
  images still have text from other settings.
- Flags override the file for one run: `--model`, `--device`, and
  `--ocr-params` (merged over `ocr`).

In the GUI the same settings are under File > Settings (`Ctrl+,`): Preview is a
dry run, Apply writes the file and re-embeds if the model changed.

## Profiles

A profile is a separate index with its own picture folders, and its own
categories and model settings where it wants them. Without `--profile`
everything uses the default profile.

```sh
ss profiles --create memes          # -n to see what it would create
ss profiles                         # list: index file, image count, folders
ss --profile memes index ~/Pictures/Memes
ss --profile memes search "monday"
export SHOTSEARCH_PROFILE=memes     # or select one for the whole shell
```

```
~/.config/shotsearch/
  config.json  categories.json            default profile
  profiles/memes/config.json              {"folders": ["~/Pictures/Memes"], "exclude": ["~/Pictures/Memes/raw"],
                                           "db": "/mnt/big/memes.db"}
  profiles/memes/categories.json          optional
~/.local/share/shotsearch/
  index.db                                default profile
  profiles/memes/index.db                 unless "db" says otherwise
```

- `"folders"` lists a profile's picture folders: `ss index` with no paths goes
  through them. `"exclude"` lists folders inside them that indexing skips.
  `"db"` puts the index file somewhere else. Relative paths are relative to the
  config file. These keys also work in the default profile.
- A profile without a `categories.json` uses the default profile's. Its
  `config.json` is laid over the default profile's key by key, so a profile that
  only lists folders keeps your usual models. `"db"`, `"folders"` and
  `"exclude"` are never inherited.
- Which index: `--db`, else `$SHOTSEARCH_DB` (default profile only), else `"db"`,
  else the standard location.
- A name that does not exist is an error, not a new empty index. To remove a
  profile, delete its two directories.

In the GUI the Profile menu switches the open window to another profile (loaded
models stay loaded) and creates new ones; `ss gui --profile NAME` picks the
starting one, otherwise it opens the one used last. The index panel can index
"all of this profile's folders" and remember a folder in the profile; File >
Settings > Locations edits the index file, the folders and the excluded folders.

## GUI

```sh
uv sync --extra cpu --extra gui
ss gui                      # same --db / SHOTSEARCH_DB as the CLI
```

- Search field (Enter searches), mode (hybrid, text, description), "Whole
  words" (see `-w` above), category filter and result limit; results as a
  thumbnail grid; a detail pane with a larger preview, the OCR text, and
  buttons to copy the path or text and to open the folder in the file manager.
  Double-click opens the image.
- `Ctrl+F` focuses the search field, `Ctrl+I` opens the index panel, `Ctrl+C`
  on a result copies its path.
- Index panel: folder, dry run, progress with the current file, cancel, and a
  summary. A cancelled run keeps what it had committed; run it again to continue.
  "Redo text with the current OCR settings" re-analyses images whose text came
  from other OCR settings.
- File > Edit categories: change `categories.json`, preview the effect (a dry
  run), then apply.
- File > Settings: embedding model, device and OCR model (see Configuration).
- SigLIP is loaded on the first hybrid or description search and stays loaded;
  the status bar shows its state (not loaded, loading, ready) and the index size.
- Window size, splitter positions, search mode, whole words and recent folders
  are kept in `~/.config/shotsearch/shotsearch.ini`
  (`%APPDATA%\shotsearch\shotsearch.ini` on Windows).

It runs natively on Wayland: with `WAYLAND_DISPLAY` set it asks Qt for
`wayland;xcb` (Wayland first, X11/XWayland as the fallback). Set
`QT_QPA_PLATFORM` yourself to override. Thumbnails are rendered for the output's
scale factor, fractional ones included. The PySide6 wheel brings its own Qt; on
NixOS the system libraries it links against come from the flake's dev shell.

## TUI

Linux only: not supported on Windows.

```sh
uv sync --extra cpu --extra tui
ss tui                      # same --db / --profile / SHOTSEARCH_DB as the CLI
ss tui --images kitty       # force how images are drawn (see below)
```

The same features as the GUI, from the keyboard. It starts in the search field,
so you can type a query straight away; `Esc` moves to the results list, where
the one-letter keys below work. The footer lists the keys of the current screen.

| Key | |
|---|---|
| `/` | search field (Enter searches and returns to the list; Esc returns too) |
| `↑` `↓` `j` `k`, PgUp/PgDn, Home/End | move in the results; the preview follows |
| `Enter` | details: large image, OCR text, category and score |
| `y` / `t` / `o` | copy the path / copy the text (details) / open the folder in the file manager |
| `i` | index a folder: dry run, keep missing, retry failed, redo OCR text, all of the profile's folders; progress with the current file; `ctrl+x` cancels |
| `c` | edit the categories as `name: prompt` lines; `ctrl+p` previews (dry run), `ctrl+s` applies |
| `m` | the models in use (read-only) and what is pending; `r` previews a re-embed, `o` previews redoing OCR text, `Enter` runs what was previewed |
| `p` | switch profile, or `n` for a new one |
| `!` | anything that was printed or warned about while the TUI ran |
| `Esc` / `q` | back / quit |

The mode (hybrid, text, description), "Whole words" (see `-w` above), the
category filter and the result limit sit next to the search field (Tab to reach
them). Changing any of the first three searches again.

Images use [textual-image](https://github.com/lnqs/textual-image): the kitty
graphics protocol in kitty, Sixel where the terminal supports it, coloured
half-cells otherwise. What the terminal supports is asked once at start-up.

Inside tmux, the terminal's answer comes from tmux itself, not from the
terminal around it, so the TUI asks tmux about the outer terminal instead:

- kitty graphics if it is kitty and tmux has `set -g allow-passthrough on`;
- Sixel if tmux reports Sixel support for it (kitty has none);
- half-cells otherwise.

Inside tmux, kitty's answer to the start-up check comes back late; the TUI
reads it off the terminal before starting (up to 1.5 s, usually much less), so
it does not end up as typed text.

The TUI (and textual-image) know they are inside tmux from `$TMUX`. Anything
that starts the TUI without passing the environment on, like `systemd-run`,
must pass that variable through: `systemd-run -E TMUX ...`, or `--scope`, which
keeps the environment. Without `$TMUX`, kitty images do not reach the terminal
and "auto" cannot ask tmux about it. As a fallback, a `$TERM` starting with
`tmux` also counts; with `default-terminal` set to anything else
(`xterm-kitty`, `screen-256color`) nothing shows that the TUI is inside tmux.

`COLORTERM` gets lost the same way. kitty images need the 24-bit colour it
announces, so the TUI sets `COLORTERM=truecolor` itself when it is missing and
the terminal is kitty or `--images kitty` was chosen.

`--images auto|kitty|sixel|halfcell|unicode` (or `SHOTSEARCH_TUI_IMAGES`)
overrides the choice; the messages screen (`!`) shows which one is in use and
why. Copying uses OSC 52, which kitty supports; inside tmux it also needs
`set -g set-clipboard on` (tmux's default, `external`, ignores it from programs).

Only the rows on screen exist as widgets and load thumbnails, so a long result
list scrolls as fast as a short one. Nothing is printed over the interface:
output and warnings from libraries end up under `!`.

## Code layout

```
src/shotsearch/
  core/   indexing, search, categories, models, SQLite. No printing, no argument
          parsing, no UI imports: returns dataclasses, raises ShotsearchError
          subclasses, reports progress through a callback, stops on a CancelToken.
  common/ what the frontends share without being core logic: wording, the
          preview/apply workflows, the status line's data, an LRU cache. No UI imports.
  cli/    the command line: arguments in, text out
  gui/    the Qt 6 (PySide6) interface
  tui/    the terminal interface (Textual); no Qt
```

All three frontends hold one `shotsearch.core.ShotSearch` and call the same
methods. Long operations report through a progress callback and stop on a
`CancelToken`; the GUI turns those into Qt signals, the TUI into Textual
messages. Every operation that changes something (`index`, `prune`,
`recategorize`, `reembed`, writing categories or settings) takes `dry_run` and
then returns the same plan object without writing. Tests check the boundaries:
the core and `common/` import no UI, the TUI no Qt, the GUI no Textual.

## Notes and limits

- On the command line, search modes that use embeddings (the default and `-s`)
  load SigLIP on every run, which takes a few seconds. `-t` is instant. The GUI
  loads it once and keeps it.
- Embedding search always has a "closest" image, so it returns results even for
  nonsense queries. `--min-sim X` drops matches below a cosine similarity; there
  is no default because useful values depend on the query (good matches score
  roughly 0.05 to 0.15 with SigLIP 2, but so does gibberish against screenshots).
- Queries and category prompts are lowercased before embedding, as SigLIP expects.
- Very tall scrolling screenshots get scaled down before OCR. Try
  `--ocr-params '{"Global.max_side_len": 4000}'`.
- The index is tied to one embedding model at a time. `reembed` switches it
  (see Configuration); searching with a model other than the index's is not possible.
- The schema and the full-text index already have a `description` column,
  empty so far: room for descriptions written by a vision model, for images
  that are hard to classify.
