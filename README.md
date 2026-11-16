# shotsearch

Search your screenshots and memes by the text in them or by what they show, and
sort them into categories. Everything runs locally.

| Stage | Model | Notes |
|---|---|---|
| OCR | RapidOCR (PP-OCRv6 small, bundled ONNX) | no download, CPU is fine |
| Embeddings | SigLIP 2 (`google/siglip2-base-patch16-224`) | downloaded from Hugging Face on first run |
| Categories | zero-shot against prompts in `categories.json` | change them any time, no re-indexing |
| Storage | SQLite: FTS5 trigram index + float32 vectors | `~/.local/share/shotsearch/index.db` |

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).

```sh
nix-shell                 # NixOS: provides uv, Python and native libs, then runs `uv sync`
# elsewhere:
uv sync                   # creates .venv; first run: also commit the generated uv.lock
uv sync --extra heic      # optional HEIC/HEIF support
uv run shotsearch --help
uv run pytest             # tests (no models needed)
uv tool install .         # optional: put `shotsearch` on your PATH
```

torch comes from PyTorch's CPU-only index (set in `pyproject.toml`), which
avoids several GB of GPU libraries. A GPU build gains little for indexing: OCR
is ~95% of the time and most of that is CPU-side pre- and post-processing.
Measured on a Radeon RX 9060 XT with the ROCm 7.2 build (6.7 GB) and RapidOCR's
torch engine on the GPU: 70-76 s instead of 81-83 s for 65 images.


```sh
alias ss='uv run shotsearch'
```

## Usage

```sh
ss index -n -v ~/Pictures/Screenshots ~/Pictures/Memes   # dry run: what would change
ss index ~/Pictures/Screenshots ~/Pictures/Memes         # first run analyses everything

ss search "cargo build failed"     # hybrid: OCR text + meaning
ss search -t nixos-unstable        # text only: instant, no model load
ss search -s "cat on a keyboard"   # meaning only
ss search -c meme "monday"         # within one category
ss search -c anime                 # everything in a category, best matches first
ss search -k 100 --json "error"    # more results, machine-readable (includes "similarity")
ss pick "error"                    # choose in fzf with image previews (chafa)
ss show ~/Pictures/Screenshots/x.png
ss stats --errors
```

Re-running `index` is incremental:
- Unchanged files are skipped by size and mtime.
- Moved, renamed or duplicated files are matched by sha256, and their OCR and
  embeddings are reused.
- Deleted files are dropped from the index. Use `--keep-missing` to keep them.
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

## Notes and limits (v1)

- Search modes that use embeddings (the default and `-s`) load SigLIP each time,
  which takes a few seconds. `-t` is instant.
- Embedding search always has a "closest" image, so it returns results even for
  nonsense queries. `--min-sim X` drops matches below a cosine similarity; there
  is no default because useful values depend on the query (good matches score
  roughly 0.05 to 0.15 with SigLIP 2, but so does gibberish against screenshots).
- Queries and category prompts are lowercased before embedding, as SigLIP expects.
- Very tall scrolling screenshots get scaled down before OCR. Try
  `--ocr-params '{"Global.max_side_len": 4000}'`.
- The index is tied to one embedding model. To switch models, start a new index
  with `--db`.
- `description` is already in the schema and full-text index, ready for
  `image-describe` (ollama) output on images that are hard to classify.
