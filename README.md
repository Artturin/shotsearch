# shotsearch

Find that screenshot or meme you know you have somewhere. shotsearch reads the
text in your images and recognises what they show, so you can search for
"cargo build failed" or "cat on a keyboard" and get the picture back. It can
also sort them into categories you choose.

Everything runs on your own computer: your images never leave it.

You can use it from the command line, a desktop app or a terminal app.

![The desktop app: a search for "a cat" shows two cat photos first, then screenshots, with the first photo enlarged on the right](https://raw.githubusercontent.com/Artturin/shotsearch/screenshots/gui-search.png)

## Install

### Linux

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```sh
git clone https://github.com/Artturin/shotsearch && cd shotsearch
uv tool install '.[cpu,gui,tui]'
```

That puts `shotsearch` on your PATH. Leave out `gui` or `tui` if you don't
want the desktop or terminal app.

On NixOS, `nix develop` in the checkout gives you a shell with everything
ready instead, and `nix run . -- gui` runs the packaged app.

### Windows

In PowerShell:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
# open a new PowerShell window, so it finds uv and git
git clone https://github.com/Artturin/shotsearch
cd shotsearch
uv tool install '.[cpu,gui]'
shotsearch gui
```

- Everything works except the terminal app and `pick`.
- In `config.json`, write paths with forward slashes, like
  `"C:/Users/me/Pictures"`, or double the backslashes.
- A warning about symlinks when the image model is first downloaded is
  harmless.

### AMD GPU

On Linux, use `rocm` instead of `cpu` (on NixOS:
`SHOTSEARCH_TORCH=rocm nix develop`, or `nix run .#shotsearch-uv-rocm`). Don't expect much: it makes indexing
only about 10% faster, because reading the text happens mostly on the CPU.

## Getting started

Index your folders, then search:

```sh
shotsearch index ~/Pictures/Screenshots ~/Pictures/Memes
shotsearch search "cargo build failed"
```

The first run downloads the image model from Hugging Face and reads every
image, so it takes a while. After that, run the same `index` command whenever
you like: it only looks at new and changed files, and notices files you moved,
renamed or deleted. Add `-n` to see what it would do without doing it.

Videos are indexed too, by one frame each: the one Thunar shows as their
thumbnail.

## Searching

```sh
shotsearch search "cat on a keyboard"    # by text and by what the image shows
shotsearch search -t receipt             # by text only: instant
shotsearch search -s "sunset over water" # by what it shows only
shotsearch search -w cat                 # whole words only, so not "catch"
shotsearch search -c meme monday         # within one category
shotsearch pick error                    # choose from the results in fzf, with previews
```

![Two searches on the command line: "cat sleeping on a bed" lists the cat photos first; a text search for "slurp" finds a screenshot of a script](https://raw.githubusercontent.com/Artturin/shotsearch/screenshots/cli-search.png)

A few things worth knowing:

- Text search finds parts of words too: "voic" finds "invoice".
- Searching by what an image shows always finds *something*, even for
  nonsense; the best matches come first.
- On the command line, every search that isn't `-t` loads the image model,
  which takes a few seconds. The desktop and terminal apps load it once.

## Desktop and terminal apps

```sh
shotsearch gui
shotsearch tui
```

Both show your results with previews and let you index folders, edit the
categories and switch profiles. The desktop app also changes the settings.

![The terminal app in kitty: a screenshot of a README next to the text read from it](https://raw.githubusercontent.com/Artturin/shotsearch/screenshots/tui-detail.png)

The terminal app shows images in kitty and in terminals with Sixel support,
and coarse coloured blocks elsewhere. The keys are listed at the bottom of the
screen. Inside tmux, add `set -g allow-passthrough on` to your tmux config for
images in kitty, and `set -g set-clipboard on` for copying.

## Categories

```sh
shotsearch categories --init    # writes a categories.json for you to edit
shotsearch recategorize         # applies your changes; takes seconds
```

Each category is a name and a short description of what such an image looks
like, for example `"terminal": "a screenshot of a terminal window with text"`.
Changing them doesn't need indexing again.

## Settings and profiles

`shotsearch config --init` writes a `config.json` you can edit to pick another
image model, an OCR model for another language, or the GPU. After changing the
image model, run `shotsearch reembed`; it keeps the text it already read.

Profiles keep separate indexes, say one for memes and one for work
screenshots, each with its own folders:

```sh
shotsearch profiles --create memes
shotsearch --profile memes index ~/Pictures/Memes
shotsearch --profile memes search monday
```

## Choosing an image model

The image model finds pictures by what they show and sorts them into
categories; searching by text doesn't use it. Bigger models understand
pictures better, but are slower and take more memory:

| Model (`google/siglip2-…`) | Download and memory | Time per image on a CPU | Notes |
|---|---|---|---|
| `base-patch16-224` | 1.5 GB | 0.05 s | fastest, weakest |
| `base-patch16-384` | 1.5 GB | 0.2 s | close to the default at search, weaker at categories and at languages other than English |
| `large-patch16-256` | 3.5 GB | 0.2 s | the default: a good balance |
| `so400m-patch14-384` | 4.5 GB | 0.9 s | the best |

The times are from a 12-core desktop CPU. In the same test, reading the
text took 1.3 s per image whichever model was used, so only the largest
model makes indexing much slower. A GPU makes the image model's share
smaller. The other models the desktop app lists fall in between.

- Keep the default unless you have a reason not to.
- With 8 GB of memory or less, take `base-patch16-384`.
- For the best results, take `so400m-patch14-384`. Without a GPU,
  indexing then takes about one and a half times as long.

An index keeps the model it was built with. `shotsearch config` shows which
one yours uses, and this switches it, keeping the text it already read:

```sh
shotsearch reembed --model google/siglip2-so400m-patch14-384
```

For a new index, set `embedding_model` in `config.json` before indexing. In
the desktop app, both are under File > Settings.

## Where things are kept

| | Linux | Windows |
|---|---|---|
| Settings and categories | `~/.config/shotsearch` | `%APPDATA%\shotsearch` |
| Index | `~/.local/share/shotsearch/index.db` | `%LOCALAPPDATA%\shotsearch\index.db` |

## How it works

[RapidOCR](https://github.com/RapidAI/RapidOCR) reads the text,
[SigLIP 2](https://huggingface.co/google/siglip2-large-patch16-256) works out
what the image shows and which category fits it best, and SQLite stores it all
in one file.

## Development

```sh
uv sync --extra cpu            # also installs what the GUI and TUI tests need
uv run pytest
uv run ruff check src tests
uv run ty check
```

Details on how each feature behaves are in
[`docs/ai/reference.md`](docs/ai/reference.md), written for AI coding agents
but readable by anyone.
