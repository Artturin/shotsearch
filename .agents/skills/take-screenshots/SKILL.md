---
name: take-screenshots
description: >-
  Generate fresh README screenshots of the shotsearch GUI, TUI, and CLI in an isolated read-only
  sandbox and commit them to the orphan screenshots branch. Use whenever the user asks to take,
  retake, update, or refresh screenshots for the README or the screenshots branch.
---

# Take Screenshots

Regenerate the five README screenshots (`gui-search.png`, `gui-text.png`, `tui-search.png`,
`tui-detail.png`, `cli-search.png`) from the current checkout using the sandboxed generator script
stored on the `screenshots` branch, then commit them to `screenshots` via a temporary git worktree.

## Safety rules (must follow)

- **Never switch branches in the main checkout.** Always use a temporary `git worktree` for
  `screenshots`, and remove it with `git worktree remove "$WT"` (never `rm -rf`).
- **Never touch host data.** Do not read or modify `dbdir/`, real `test-pics/` outside
  `safe-examples/`, or host `$HOME` config/data. The generator script enforces this with a
  read-only `bubblewrap` sandbox (`--ro-bind / /`, `--tmpfs /home`, `--tmpfs /tmp`,
  `--unshare-net`, and `dbdir/` + `test-pics/` hidden).
- **Never run destructive git or filesystem commands** (`rm -rf`, `git clean`, `git reset --hard`,
  `git checkout -f`).
- **Never push** or **amend already-pushed commits** unless the user explicitly asks.
- **Stage named files only** (`git add README.md gui-search.png ...`), never `git add -A`.

## Prerequisites

Verify before running:
1. The main checkout is on the branch you want to screenshot (usually `master`) and contains
   `flake.nix`, `src/shotsearch/`, `.venv/bin/shotsearch`, `test-pics/safe-examples/`, and `HF/hub/`.
   - If the checkout is currently on `screenshots`, **stop and ask the user** before switching branches.
2. The `screenshots` branch exists locally (`git rev-parse --verify screenshots`).

## Steps

1. **Check out `screenshots` in a temporary worktree:**
   ```sh
   WT="$(mktemp -d "${TMPDIR:-/tmp}/shotsearch-wt.XXXXXXXXXX")"
   git worktree add "$WT" screenshots
   ```
2. **Run the sandboxed screenshot script** (pass `--theme dark|light|system` or `--model <hf-id>`
   only if the user asked for a non-default option):
   ```sh
   "$WT/scripts/take-screenshots.sh" --repo "$PWD" --out "$WT"
   ```
   The script indexes the images from `test-pics/safe-examples/` into a temporary `/home/user`
   sandbox, runs the GUI, TUI, and CLI in headless `sway` + `kitty`, captures them with `grim`,
   crops `cli-search.png`, optimizes all five with `oxipng`, validates PNG headers, and writes only
   those five files into `"$WT"`.
3. **Visually inspect all five PNGs in `"$WT"`** (read each image file):
   - Confirm `/home/user/Pictures/Screenshots/...` (or `~` in CLI) — no real host username or path.
   - Confirm layout, theme, thumbnails, and OCR text in `gui-text.png` and `tui-detail.png` look clean
     with no error dialogs, blank frames, or clipped text.
4. **Update `"$WT/README.md"`** date (and theme/model notes if they changed).
5. **Review diff and commit on `screenshots`:**
   ```sh
   git -C "$WT" status --short
   git -C "$WT" add README.md gui-search.png gui-text.png tui-search.png tui-detail.png cli-search.png
   git -C "$WT" commit -m "Update screenshots"
   git -C "$WT" show --stat --oneline HEAD
   ```
   If `git -C "$WT" status --short` shows nothing changed, tell the user and skip committing.
6. **Remove the temporary worktree:**
   ```sh
   git worktree remove "$WT"
   ```
   (If `git worktree remove` fails because of leftover untracked files, inspect first — never
   blindly `rm -rf`.)
7. **Report to the user** which images changed, the new commit hash on `screenshots`, and remind
   them that nothing was pushed yet.
