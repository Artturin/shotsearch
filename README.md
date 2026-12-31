# shotsearch screenshots

Images for the [README](https://github.com/Artturin/shotsearch#readme) on `master`, kept on this
branch so that the main history stays free of binary files.

| File | Shows |
|---|---|
| `gui-search.png` | the desktop app, hybrid search for "a cat" |
| `gui-text.png` | the desktop app, a result's text read by OCR |
| `tui-search.png` | the terminal app in kitty, hybrid search for "a cat" |
| `tui-detail.png` | the terminal app's details screen |
| `cli-search.png` | `shotsearch search` in kitty |

## Regenerating

From a `master` checkout that has `.venv/`, `HF/`, and `test-pics/safe-examples/`, check this branch
out into a temporary worktree and run [`scripts/take-screenshots.sh`](scripts/take-screenshots.sh):

```sh
WT="$(mktemp -d "${TMPDIR:-/tmp}/shotsearch-wt.XXXXXXXXXX")"
git worktree add "$WT" screenshots
"$WT/scripts/take-screenshots.sh" --repo "$PWD" --out "$WT"
```

The script runs everything inside a read-only `bubblewrap` sandbox (`--ro-bind / /`, isolated
`tmpfs` `/home` and `/tmp`, `--unshare-net`, with `dbdir/` and `test-pics/` hidden) under a fake
`/home/user` home directory, using `google/siglip2-so400m-patch14-384` and the default categories.
The desktop app runs natively on Wayland in headless `sway` at scale 1 (dark Fusion theme), the
terminal app and CLI run in `kitty` in the same `sway`, `grim` takes the screenshots, and `oxipng`
compresses them.

Last generated on 2026-12-31.
