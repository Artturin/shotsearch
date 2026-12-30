# shotsearch: detailed behaviour

For AI agents working on the code. The README is the short version for people; this file records the
details it leaves out: how each feature behaves, the rules behind it, and why. Keep it in step with the
code when behaviour changes, and keep the README short.

## Pipeline

| Stage | Model | Notes |
|---|---|---|
| OCR | RapidOCR (PP-OCRv6 small, bundled ONNX) | no download, CPU is fine |
| Embeddings | SigLIP 2 (`google/siglip2-large-patch16-256`) | downloaded from Hugging Face on first run; others in Configuration |
| Categories | zero-shot against prompts in `categories.json` | change them any time, no re-indexing |
| Storage | SQLite: FTS5 trigram index + float32 vectors | `~/.local/share/shotsearch/index.db` (Windows: `%LOCALAPPDATA%\shotsearch`) |

Formats: what Pillow reads (PNG, JPEG, WebP, GIF, BMP, TIFF), HEIC/HEIF through pillow-heif, and AVIF
when Pillow is built with it. Pillow tells a format from the content, not the name, so only these
formats are opened (`images.supported_formats`), whatever the file is called: a JPEG named `.png`
opens, PostScript named `.png` is an error and never reaches Ghostscript, which Pillow would otherwise
run on it.

Videos (`config.VIDEO_EXTS`: `.mp4 .m4v .mov .mkv .webm .avi .wmv .asf .flv .mpg .mpeg .m2ts .mts .3gp
.3g2 .ogv`; not `.ts`, which is usually TypeScript) are indexed by one frame, read with PyAV, whose
wheels bundle FFmpeg (`core/video.py`). It is the frame Thunar shows. Thunar's video thumbnails come
from tumbler's ffmpeg plugin (it outranks the GStreamer one). That plugin has libffmpegthumbnailer
seek to 15% of the duration in whole seconds, after the start time, and take the first keyframe from
there. A video too short for that (under 7 s), or with no keyframe after that point, gives its first
frame, as libffmpegthumbnailer does.
- The frames are pixel for pixel the ones `ffmpegthumbnailer -s 0 -t 15%` writes, without the film
  strip tumbler draws over them, which would be read as text and embedded.
- Speed: a keyframe needs no decoding of the frames before it: 10-45 ms per video, against 90-470 ms
  for the `ffmpegthumbnailer` program.
- Phone videos are turned upright by their display matrix.
- That frame is OCR'd, embedded, categorised, and shown as the preview in the GUI, the TUI and
  `pick`. chafa cannot read videos, so `pick`'s preview pipes `shotsearch thumbnail` into it when it
  fails on the file. `width` and `height` are the frame's size, and the pixel limit for images
  applies to it.
- Like an image, a new or changed video is hashed (sha256) whole, which reads all of a large one.

FFmpeg also tells a format from the content. A video is opened only with the demuxers of those
extensions (`video.DEMUXERS`) and only from local files (`protocol_whitelist=file`). So a concat
script or an HLS playlist named `.mp4` is an error, and FFmpeg never reads the files or URLs it
names. Pillow's own `.mpg` plugin, which cannot decode, is not used either.

A new index file is readable by its owner only (mode 600; SQLite gives its `-wal` and `-shm` files the
same): it holds the text of every screenshot. An existing file keeps its mode.

The schema and the full-text index already have a `description` column, empty so far: room for
descriptions written by a vision model, for images that are hard to classify.

## Packaging and setup

Dependencies are managed with uv (`pyproject.toml` + `uv.lock`). Python 3.12 or newer (textual-image,
used by the TUI, needs it).

```sh
nix build                            # Nix: the package, from nixpkgs' Python packages (see below)
nix build .#shotsearch-uv            # ... or from uv.lock (`.#shotsearch-uv-rocm` with the ROCm torch)
nix develop                          # NixOS: uv, Python, native libs (also Qt's), then `uv sync --extra cpu`
SHOTSEARCH_TORCH=rocm nix develop    # ... the same with the ROCm torch (AMD GPUs)
uv sync --extra cpu                  # elsewhere; creates .venv
uv sync --extra rocm                 # ... or with the ROCm torch instead of the CPU one
uv sync --extra cpu --extra gui      # optional: the Qt GUI (PySide6-Essentials)
uv sync --extra cpu --extra tui      # optional: the terminal UI (Textual + textual-image)
uv run ty check                      # type check (`uv check` does the same with a ty that uv picks)
uv tool install '.[cpu,gui]'         # put `shotsearch` on PATH ('.[cpu,tui]', '.[cpu,gui,tui]'; `rocm` for `cpu`)
```

- `uv sync` installs only the extras it is given, so name them all each time.
- torch is in exactly one of the `cpu` and `rocm` extras, and they can't be combined. Without either,
  embeddings (and so indexing and semantic search) are unavailable.
- A plain `uv sync` installs the `dev` group, which includes PySide6, pytest-qt, Textual and
  textual-image so the GUI and TUI tests run. `uv sync --no-dev` (or `uv tool install`) gives the lean
  CLI without either.
- The tests need no models, network or display.
- The `cpu` extra takes torch from PyTorch's CPU-only index, which avoids several GB of GPU libraries
  (PyPI's default wheel bundles CUDA).
- The `rocm` extra takes `torch==2.14.1+rocm7.2`, the newest self-contained ROCm build: the 2.15 ones
  depend on the ROCm SDK for every AMD GPU architecture, 15-25 GB. ROCm torch still calls the GPU
  `cuda`, so use `--device cuda` (or `auto`) with it. Switching between the CPU and GPU doesn't need
  re-indexing.
- `nix build` / `nix run . -- gui` build `packages.shotsearch` (`package.nix`) from nixpkgs' Python
  packages, not from `uv.lock`, so the versions are the flake's nixpkgs ones. It has the GUI and TUI
  (`.override { withGui = false; withTui = false; }` leaves them out), fzf and chafa for `pick`, and
  runs the test suite during the build. torch is nixpkgs' CPU build;
  `.override { torch = python.pkgs.torchWithRocm; }` gives the ROCm one, compiled from source because
  the binary cache doesn't have it. nixpkgs' rapidocr is older than 3.10, so `package.nix` overrides
  it to 3.10.0: shotsearch reads 3.10's `default_models.yaml`. The models it bundles are the same files.
- `packages.shotsearch-uv` and `shotsearch-uv-rocm` (`package-uv.nix`) are built from `uv.lock` with
  uv2nix: the versions `uv sync` installs, from PyPI's and PyTorch's wheels, with the GUI and TUI. The
  flake reads `uv.lock` itself, so a `uv lock` needs no change to the Nix files. The wheels are
  prebuilt and autoPatchelf links them to nixpkgs' libraries; `package-uv.nix` lists the ones the
  PySide6 wheel's Qt needs, and leaves unlinked the plugins for what shotsearch doesn't use (SQL
  drivers, printing, Qt add-ons, the GTK 3 platform theme: with `QT_QPA_PLATFORMTHEME=gtk3` Qt warns
  and uses its own style). Its tests run in `checks.shotsearch-uv-tests` (`nix flake check`), not in
  the build. Installed sizes: 2.0 GiB with the CPU torch (`package.nix`'s is 5.1 GiB), 15.9 GiB with
  the ROCm one. Building the ROCm one unpacks its 5.8 GiB torch wheel (13.4 GiB) in Nix's build
  directory, so a tmpfs there needs that much free memory.
- A GPU build gains little for indexing: OCR is ~95% of the time and most of that is CPU-side pre- and
  post-processing. Measured on a Radeon RX 9060 XT with the ROCm 7.2 build (6.7 GB) and RapidOCR's
  torch engine on the GPU: 70-76 s instead of 81-83 s for 65 images.

## Windows

The GUI and every CLI command run on Windows, except `tui` and `pick`, which are Linux-only and stop
with a message saying so. `rocm` is Linux-only as well; use `cpu`.

- Settings (`config.json`, `categories.json`, profiles, and the GUI's `shotsearch.ini`) live in
  `%APPDATA%\shotsearch`. The index lives in `%LOCALAPPDATA%\shotsearch\index.db`, out of the roaming
  profile. They stand in for `~/.config/shotsearch` and `~/.local/share/shotsearch` everywhere below.
  `XDG_CONFIG_HOME` and `XDG_DATA_HOME` still take precedence when set.
- Paths in `config.json` are JSON strings: `"C:/Users/me/Pictures"` or `"C:\\Users\\me\\Pictures"`.
- Indexing a whole drive skips hidden and system folders such as `$RECYCLE.BIN`.
- Without Developer Mode, Hugging Face warns on the first model download that it cannot create
  symlinks. That is harmless; its cache just takes more space.
- Profile names that Windows cannot use for a folder (`con`, `nul`, `com1`, ...) are refused on every
  system.

## CLI

```sh
shotsearch index -n -v DIR...                # dry run: what would change
shotsearch index --exclude DIR/raw DIR       # skip a folder inside (also: "exclude" in config.json)
shotsearch search -k 100 --json "error"      # more results, machine-readable (includes "similarity")
shotsearch search -0 -t receipt | xargs -0 ls -l   # paths for other programs, exact (--paths: one per line)
shotsearch pick "error"                      # fzf with image previews (chafa, else `shotsearch show`); not on Windows
shotsearch show PATH
shotsearch thumbnail PATH > frame.png        # the image read from a file: for a video, the frame it is indexed by
shotsearch stats --errors
shotsearch prune -n                          # index entries whose file is gone (index does this too)
```

Exit status, as grep's: 0 when done, 1 when `search` or `pick` finds nothing (or `reembed` has to be
run again), 2 on an error.

Text from files, the index or config files (paths, OCR text, categories, model names, settings) is
printed with its control characters as visible `\xNN`, so that it cannot retitle or clear the terminal.
Output for other programs (`--json`, `--paths`, `-0`) stays exact.

### Search

- Modes: hybrid (default, OCR text + meaning), `-t` text only (instant, no model load), `-s` meaning
  only. `-c NAME` limits to a category; `-c NAME` with no query lists the category, best matches first.
- Text search finds parts of words too ("voic" finds "invoice", so OCR'd paths and identifiers like
  `qtdeclarative` are found by "declarative"). It lists the hits where the words are whole words first,
  then those where they start a word, then the rest.
- Hybrid search takes only whole words and word starts from the text: "cat" inside "notification" is
  no sign of a cat. With `-w` both take only whole words.
- Words under 3 characters cannot use the trigram index. In mixed queries (e.g. `"exit 0"`, `"go
  error"`), text search and `-w` still check every word against the candidates from the longer words;
  plain hybrid search ignores the short words on the text side so stopwords like `"a"` in `"a cat"`
  do not drop text hits. When every word is under 3 characters, search falls back to a literal `LIKE`
  substring match.
- On the command line, modes that use embeddings load SigLIP on every run, a few seconds. The GUI and
  TUI load it once and keep it.
- Embedding search always has a "closest" image, so it returns results even for nonsense queries.
  `--min-sim X` drops matches below a cosine similarity. There is no default because useful values
  depend on the query: good matches score roughly 0.05 to 0.15 with SigLIP 2, but so does gibberish
  against screenshots.
- Queries and category prompts are lowercased before embedding, as SigLIP expects.

### Indexing

Re-running `index` is incremental:

- Unchanged files are skipped by size and mtime.
- Moved, renamed or duplicated files are matched by sha256, and their OCR and embeddings are reused.
  Not where the run asks for that analysis again: a moved file whose analysis failed is analysed again
  at its new place with `--retry-errors`, one with text from other OCR settings with `--redo-ocr`, and
  a new copy of such a file takes the new analysis once it is made.
- Deleted files are dropped from the index. `--keep-missing` keeps them.
- Folders listed in `"exclude"` (see Profiles) or given with `--exclude` are not walked, with
  everything below them. What the index already has there is removed, even with `--keep-missing`. A
  path to index that is inside one is skipped with a warning.
- Only regular files are indexed (symlinks to them too). A FIFO or a device with an image name is
  skipped with a warning: opening a FIFO waits for a writer, `/dev/zero` never ends, and a scan stuck
  there could not be cancelled.
- `--force` re-analyses everything under the given paths, e.g. to add OCR text to images first indexed
  with `--no-ocr`.
- OCR is nearly all of the indexing time. `-j N` sets how many images are loaded and OCR'd in parallel
  (default: half the cores, at most 8).
- Very tall scrolling screenshots get scaled down before OCR; this helps:
  `--ocr-params '{"Global.max_side_len": 4000}'`.

## Categories

```sh
shotsearch categories --init        # writes ~/.config/shotsearch/categories.json
shotsearch recategorize -n          # preview what changes
shotsearch recategorize             # apply (uses stored embeddings, takes seconds)
```

- The built-in defaults are kinds of screenshot (chat, web page, social media post, terminal, code,
  video game, video, map, and `app` for other application windows) and image styles (anime, meme,
  photo, document, diagram, digital art, cartoon). There is no catch-all "screenshot": it took nearly
  every image. An index labelled with older defaults says "categories changed" until `recategorize`.
- Prompts work best as short descriptions of what the image looks like, e.g.
  `"terminal": "a screenshot of a terminal window with text"`. Try a new prompt with
  `recategorize -n`: one prompt can take images from another category (a "still frame from a video"
  took photos).
- `recategorize` reads the embeddings, labels them and writes the labels in one transaction that holds
  the index's write lock (labelling is one matrix product; the model is loaded before it), so an index
  run or a re-embed in another process cannot change embeddings in between. If a re-embed switched the
  index's model meanwhile, it labels with that model.
- The number shown next to a category is how clearly it won against the other categories (softmax,
  0 to 1).
- `index` and `stats` warn when `categories.json` has changed since the images were labelled.
- The category filter in the GUI and the TUI lists the categories that at least one indexed image
  has: an empty index has only "All categories". During an index run, the filter and the status line
  show what the run has written so far (it writes a batch at a time), reloaded at most every 5 seconds.

## Configuration

`~/.config/shotsearch/config.json`. Every key is optional; without the file everything runs on the
defaults.

```json
{
  "embedding_model": "google/siglip2-so400m-patch14-384",
  "device": "auto",
  "ocr": { "Rec.ocr_version": "PP-OCRv5", "Rec.model_type": "mobile", "Rec.lang_type": "korean" }
}
```

```sh
shotsearch config --init            # write a config.json describing what is in use now
shotsearch config                   # show the settings and the model the index was built with
shotsearch reembed -n               # after changing embedding_model: what would be embedded again
shotsearch reembed                  # switch the index to it; the OCR text is kept
shotsearch index --redo-ocr DIR     # after changing ocr: redo only the images with text from other settings
```

- **`embedding_model`**: any SigLIP checkpoint on Hugging Face, downloaded on first use. An index holds
  embeddings from one model. If the file asks for another, `index` keeps using the index's model and
  warns until `reembed` is run. `reembed` recomputes only embeddings and categories (OCR, most of the
  indexing time, is not repeated), keeps search working on the old embeddings until it is finished, and
  continues where it stopped if interrupted. Searching with a model other than the index's is not
  possible. An image whose file is not found loses its embedding (it is still found by text) and is
  recorded as failed: it may only be out of reach, on a drive that is not mounted, and then `index`
  keeps it and, once it is back, counts it as unchanged. `index --retry-errors` embeds it again.
- **`device`**: `auto`, `cpu`, `cuda`, ... for the embedding model.
- **`ocr`**: RapidOCR parameters as they are. The ones above pick the recognition model. The default is
  PP-OCRv6 small, which is bundled and covers Latin scripts, Chinese and Japanese. Other models are
  downloaded by RapidOCR on first use, into its package directory. `stats` and `index` say how many
  images still have text from other settings.
- Flags override the file for one run: `--model`, `--device`, and `--ocr-params` (merged over `ocr`).
- In the GUI the same settings are under File > Settings (`Ctrl+,`): Preview is a dry run, Apply writes
  the file and re-embeds if the model changed.

### Choosing the embedding model

The default for a new index is `google/siglip2-large-patch16-256` (`config.DEFAULT_MODEL`). An index
keeps the model it was built with until `reembed --model` (or `embedding_model` and `reembed`). The
models the GUI offers (`config.KNOWN_MODELS`):

| `google/siglip2-…` | Parameters | Weights, fp32 (≈ RAM) | CPU per image | CPU per query | ImageNet zero-shot | COCO text→image R@1 |
|---|---|---|---|---|---|---|
| `base-patch16-224` | 375M | 1.5 GB | 0.05 s | 32 ms | 78.2 | 52.1 |
| `base-patch16-256` | 375M | 1.5 GB | 0.07 s | 30 ms | 79.1 | 53.2 |
| `base-patch16-384` | 375M | 1.5 GB | 0.17 s | 29 ms | 80.6 | 54.6 |
| `large-patch16-256` (default) | 882M | 3.5 GB | 0.21 s | 106 ms | 82.5 | 54.7 |
| `large-patch16-384` | 882M | 3.5 GB | 0.57 s | 110 ms | 83.1 | 55.3 |
| `so400m-patch14-384` | 1136M | 4.5 GB | 0.92 s | 143 ms | 84.1 | 55.8 |

- Quality: SigLIP 2 paper (arXiv 2502.14786), Table 1. COCO text→image recall is the benchmark closest
  to a search, ImageNet zero-shot the one closest to categorising. The paper has no screenshot benchmark.
- Speed, measured 2026-12-06 on a Ryzen 9 5900X (12 cores) with CPU torch: `get_image_features` in fp32
  on batches of 16 (as `index` embeds), preprocessing included, over 64 screenshots and photos; the
  query is one text embedding. The models were built from their configs with random weights, which
  take the same time. so400m is the median of three runs (0.91 to 0.93 s), the others ran once. OCR of
  the same images with 8 threads (`-j 8`) took 1.27 s per image, so on that CPU base-224 adds about 4%
  to indexing, the default 16%, so400m 73%. OCR time depends on the images, so these shares do too.
- Parameters include the text tower and Gemma's 256k-token embedding table: base's image tower alone is
  86M, large's 303M, so400m's 400M.
- The number after `patch16-` is the side of the square the image is scaled to. Higher keeps more of a
  screenshot's detail, and the time grows with the number of patches (196, 256, 576, 729 for so400m).
- The command line loads the model for every search but `-t`: larger weights take longer to read.

## Profiles

A profile is a separate index with its own picture folders, and its own categories and model settings
where it wants them. Without `--profile` (or `$SHOTSEARCH_PROFILE`) everything uses the default
profile.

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

- `"folders"` lists a profile's picture folders: `shotsearch index` with no paths goes through them.
  `"exclude"` lists folders inside them that indexing skips. `"db"` puts the index file somewhere else.
  Relative paths are relative to the config file. These keys also work in the default profile.
- A profile without a `categories.json` uses the default profile's. Its `config.json` is laid over the
  default profile's key by key, so a profile that only lists folders keeps the usual models. `"db"`,
  `"folders"` and `"exclude"` are never inherited.
- Which index: `--db`, else `$SHOTSEARCH_DB` (default profile only), else `"db"`, else the standard
  location.
- A name that does not exist is an error, not a new empty index. To remove a profile, delete its two
  directories.
- GUI: the Profile menu switches the open window to another profile (loaded models stay loaded) and
  creates new ones. `shotsearch gui --profile NAME` picks the starting one, otherwise it opens the
  one used last. The index panel can index "all of this profile's folders" and remember a folder in
  the profile. File > Settings > Locations edits the index file, the folders and the excluded folders.

## GUI

- Search field (Enter searches), mode (hybrid, text, description), "Whole words", category filter and
  result limit; results as a thumbnail grid; a detail pane with a larger preview, the OCR text, and
  buttons to copy the path or text and to open the folder in the file manager. Double-click opens the
  image.
- Opening a file or folder (`gui/opener.py`): on Linux and the BSDs the GUI runs `xdg-open`, which opens
  the default application from `mimeapps.list`. It does not use `QDesktopServices.openUrl`: Qt 6 hands
  that to the desktop portal whenever one is on the session bus, and the portal shows an app chooser
  for every local file until the same app was picked three times for that file type. Inside Flatpak
  or Snap, on Windows and on macOS, and when `xdg-open` cannot be started, the GUI uses Qt's way.
- `Ctrl+F` focuses the search field, `Ctrl+I` opens the index panel, `Ctrl+,` the settings, `Ctrl+C` on
  a result copies its path.
- Index panel: folder, dry run, progress with the current file, cancel, and a summary. A cancelled run
  keeps what it had committed; running it again continues. "Redo text with the current OCR settings"
  re-analyses images whose text came from other OCR settings.
- File > Edit categories: change `categories.json`, preview the effect (a dry run), then apply.
- SigLIP is loaded on the first hybrid or description search and stays loaded; the status bar shows its
  state (not loaded, loading, ready) and the index size.
- Window size, splitter positions, search mode, whole words, result limit, theme, last profile and
  recent folders are kept in `~/.config/shotsearch/shotsearch.ini`.
- Theme (`gui/theme.py`): `View > Theme` lets the user choose `Follow system` (default), `Dark`, or
  `Light` (persisted as `ui/theme` in `shotsearch.ini`). Both themes use a `Fusion` proxy style,
  matching `QPalette`, and QSS stylesheet so the look is consistent across Linux compositors without
  a Qt platform theme (such as sway) and Windows (where Qt's default `windowsvista` style ignores OS
  dark mode). `Follow system` follows `QStyleHints.colorScheme()` live (light when the OS reports
  `Light`, dark when it reports `Dark` or `Unknown`), and explicit `Dark`/`Light` sets the Qt color
  scheme hint so native Windows 10/11 title bars match.
- Wayland: with `WAYLAND_DISPLAY` set it asks Qt for `wayland;xcb` (Wayland first, X11/XWayland as the
  fallback). A user-set `QT_QPA_PLATFORM` overrides that. Thumbnails are rendered for the output's scale
  factor, fractional ones included. The PySide6 wheel brings its own Qt; on NixOS the system libraries
  it links against come from the flake's dev shell.

## TUI

Linux only. The same features as the GUI, from the keyboard, except that the models screen is
read-only. It starts in the search field; `Esc` moves to the results list, where the one-letter keys
work. The footer lists the keys of the current screen.

| Key | |
|---|---|
| `/` | search field (Enter searches and returns to the list; Esc returns too) |
| `↑` `↓` `j` `k`, PgUp/PgDn, Home/End | move in the results; the preview follows |
| `Enter` | details: large image, OCR text, category and score |
| `y` / `t` / `o` | copy the path / copy the text (details) / open the folder in the file manager |
| `i` | index a folder: dry run, keep missing, retry failed, redo OCR text, all of the profile's folders, remember this folder in the profile; progress with the current file; `ctrl+x` cancels |
| `c` | edit the categories as `name: prompt` lines; `ctrl+p` previews (dry run), `ctrl+s` applies |
| `m` | the models in use (read-only) and what is pending; `r` previews a re-embed, `o` previews redoing OCR text, `Enter` runs what was previewed |
| `p` | switch profile, or `n` for a new one |
| `!` | anything that was printed or warned about while the TUI ran |
| `Esc` / `q` | back / quit |

The mode, "Whole words", the category filter and the result limit sit next to the search field (Tab to
reach them). Changing any of the first three searches again.

Only the rows on screen exist as widgets and load thumbnails, so a long result list scrolls as fast as
a short one. Nothing is printed over the interface: output and warnings from libraries end up under
`!`.

### Images and tmux

Images use textual-image: the kitty graphics protocol in kitty, Sixel where the terminal supports it,
coloured half-cells otherwise. What the terminal supports is asked once at start-up.
`--images auto|kitty|sixel|halfcell|unicode` (or `SHOTSEARCH_TUI_IMAGES`) overrides the choice; the
messages screen (`!`) shows which one is in use and why.

Inside tmux, the terminal's answer comes from tmux itself, not from the terminal around it, so the TUI
asks tmux about the outer terminal instead:

- kitty graphics if it is kitty and tmux has `set -g allow-passthrough on`;
- Sixel if tmux reports Sixel support for it (kitty has none);
- half-cells otherwise.

Inside tmux, kitty's answer to the start-up check comes back late; the TUI reads it off the terminal
before starting (up to 1.5 s, usually much less), so it does not end up as typed text.

The TUI (and textual-image) know they are inside tmux from `$TMUX`. Anything that starts the TUI
without passing the environment on, like `systemd-run`, must pass that variable through:
`systemd-run -E TMUX ...`, or `--scope`, which keeps the environment. Without `$TMUX`, kitty images do
not reach the terminal and "auto" cannot ask tmux about it. As a fallback, a `$TERM` starting with
`tmux` also counts; with `default-terminal` set to anything else (`xterm-kitty`, `screen-256color`)
nothing shows that the TUI is inside tmux.

`COLORTERM` gets lost the same way. kitty images need the 24-bit colour it announces, so the TUI sets
`COLORTERM=truecolor` itself when it is missing and the terminal is kitty or `--images kitty` was
chosen.

Copying uses OSC 52, which kitty supports; inside tmux it also needs `set -g set-clipboard on` (tmux's
default, `external`, ignores it from programs).
