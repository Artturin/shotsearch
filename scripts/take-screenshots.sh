#!/usr/bin/env bash
# Safely generate all five README screenshots into --out <dir> inside a read-only bubblewrap sandbox.
#
# Safety guarantees:
# - Never modifies git state or switches branches.
# - Mounts the entire host filesystem read-only (--ro-bind / /) inside bwrap.
# - Hides real /home, $REPO/dbdir, and $REPO/test-pics from the sandbox.
# - Disables network access inside the sandbox (--unshare-net + HF_HUB_OFFLINE=1).
# - Only ever writes inside a script-owned mktemp -d directory, then installs the
#   five explicitly named PNGs into --out after validating each file.
set -euo pipefail
IFS=$'\n\t'

EXPECTED_PNGS=(
  "gui-search.png"
  "gui-text.png"
  "tui-search.png"
  "tui-detail.png"
  "cli-search.png"
)

usage() {
  cat <<'EOF'
Usage: take-screenshots.sh --out <dir> [--repo <dir>] [--model <hf-id>] [--theme <system|dark|light>]

Generates gui-search.png, gui-text.png, tui-search.png, tui-detail.png, and cli-search.png
using test-pics/safe-examples/ inside a read-only bubblewrap sandbox with HOME=/home/user.

Options:
  --out <dir>     Existing destination directory for the 5 PNGs (required; cannot be a source checkout root).
  --repo <dir>    Path to the shotsearch checkout with flake.nix, src/, .venv/, HF/, test-pics/ (default: $PWD).
  --model <id>    Cached Hugging Face embedding model (default: google/siglip2-so400m-patch14-384).
  --theme <mode>  GUI theme mode: system, dark, or light (default: system).
  -h, --help      Show this help.
EOF
}

die() {
  printf 'take-screenshots.sh: error: %s\n' "$*" >&2
  exit 1
}

REPO_ARG="$PWD"
OUT_ARG=""
MODEL="google/siglip2-so400m-patch14-384"
THEME="system"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)
      [[ $# -ge 2 ]] || die "--repo requires an argument"
      REPO_ARG="$2"
      shift 2
      ;;
    --out)
      [[ $# -ge 2 ]] || die "--out requires an argument"
      OUT_ARG="$2"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || die "--model requires an argument"
      MODEL="$2"
      shift 2
      ;;
    --theme)
      [[ $# -ge 2 ]] || die "--theme requires an argument"
      THEME="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ -n "$OUT_ARG" ]] || { usage >&2; die "--out <dir> is required"; }
case "$THEME" in
  system|dark|light) ;;
  *) die "--theme must be one of: system, dark, light (got: $THEME)" ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(realpath -e "$REPO_ARG")" || die "--repo does not exist: $REPO_ARG"
OUT_DIR="$(realpath -e "$OUT_ARG")" || die "--out does not exist: $OUT_ARG"

[[ -d "$REPO" ]] || die "--repo is not a directory: $REPO"
[[ -d "$OUT_DIR" && ! -L "$OUT_ARG" ]] || die "--out must be an existing real directory: $OUT_ARG"

# Refuse obviously dangerous output targets.
HOME_REAL="$(realpath -e "${HOME:-/nonexistent}" 2>/dev/null || printf '%s' "${HOME:-}")"
[[ "$OUT_DIR" != "/" ]] || die "refusing to write to /"
[[ -z "$HOME_REAL" || "$OUT_DIR" != "$HOME_REAL" ]] || die "refusing to write directly to HOME ($HOME_REAL)"
[[ "$OUT_DIR" != "$REPO/.git" && "$OUT_DIR" != "$REPO/.git/"* ]] || die "refusing to write inside .git"
if [[ -d "$OUT_DIR/src/shotsearch" && -f "$OUT_DIR/flake.nix" ]]; then
  die "refusing to write screenshots into a source checkout ($OUT_DIR); pass a worktree or staging directory"
fi

# Verify --repo looks like a ready source checkout (not the screenshots orphan branch).
[[ -f "$REPO/flake.nix" && -d "$REPO/src/shotsearch" ]] || \
  die "--repo ($REPO) is missing flake.nix or src/shotsearch (is it checked out on master?)"
[[ -x "$REPO/.venv/bin/shotsearch" && -x "$REPO/.venv/bin/python" ]] || \
  die "--repo ($REPO) is missing .venv/bin/shotsearch or .venv/bin/python"
[[ -d "$REPO/test-pics/safe-examples" ]] || \
  die "--repo ($REPO) is missing test-pics/safe-examples/"
[[ -d "$REPO/HF/hub" ]] || \
  die "--repo ($REPO) is missing offline Hugging Face cache HF/hub/"

MODEL_CACHE_DIR="$REPO/HF/hub/models--${MODEL//\//--}"
[[ -d "$MODEL_CACHE_DIR" ]] || \
  die "cached model not found at $MODEL_CACHE_DIR (pass --model matching a directory in $REPO/HF/hub/)"

# Re-enter once inside nix shell + nix develop so sway, grim, bwrap, oxipng, and dev libs are available.
if [[ "${_SHOTSEARCH_SHOTS_IN_NIX:-0}" != "1" ]]; then
  EXTRA_PKGS=()
  if ! command -v kitty >/dev/null 2>&1; then
    EXTRA_PKGS+=("nixpkgs#kitty")
  fi
  exec env _SHOTSEARCH_SHOTS_IN_NIX=1 \
    nix shell --inputs-from "$REPO" \
      nixpkgs#bubblewrap nixpkgs#sway nixpkgs#grim nixpkgs#oxipng "${EXTRA_PKGS[@]}" \
      --command nix develop "$REPO" \
      --command bash "$SCRIPT_DIR/take-screenshots.sh" \
        --repo "$REPO" --out "$OUT_DIR" --model "$MODEL" --theme "$THEME"
fi

KITTY_BIN="$(realpath -e "$(command -v kitty)")" || die "kitty not found in PATH"
for tool in bwrap sway grim oxipng; do
  command -v "$tool" >/dev/null 2>&1 || die "required tool not found: $tool"
done

# Create a single script-owned temporary directory and guarantee cleanup ONLY touches it.
TMP_BASE="$(realpath -e "${TMPDIR:-/tmp}")"
WORK_ROOT="$(mktemp -d "$TMP_BASE/shotsearch-screenshots.XXXXXXXXXX")"
cleanup() {
  if [[ -n "${WORK_ROOT:-}" \
     && -d "$WORK_ROOT" \
     && ! -L "$WORK_ROOT" \
     && "$WORK_ROOT" == "$TMP_BASE/shotsearch-screenshots."* \
     && "$WORK_ROOT" != "/" \
     && "$WORK_ROOT" != "${HOME_REAL:-}" ]]; then
    rm -rf -- "$WORK_ROOT"
  fi
}
trap cleanup EXIT

SANDBOX_HOME="$WORK_ROOT/home"
STAGE_OUT="$WORK_ROOT/out"
mkdir -m 0700 -p "$SANDBOX_HOME/Pictures/Screenshots" "$SANDBOX_HOME/.config" "$SANDBOX_HOME/.local/share" "$STAGE_OUT"

# Copy only regular files (no symlinks) from test-pics/safe-examples into the fake home.
COPIED=0
while IFS= read -r -d '' src_file; do
  install -m 0644 -- "$src_file" "$SANDBOX_HOME/Pictures/Screenshots/$(basename "$src_file")"
  COPIED=$((COPIED + 1))
done < <(find "$REPO/test-pics/safe-examples" -maxdepth 1 -type f -print0)
[[ "$COPIED" -gt 0 ]] || die "no regular image files found in $REPO/test-pics/safe-examples"

# Optional extra tmpfs overlays to prevent the sandbox from even reading private host data inside $REPO.
HIDE_ARGS=()
for private_dir in "$REPO/dbdir" "$REPO/test-pics"; do
  if [[ -d "$private_dir" ]]; then
    HIDE_ARGS+=(--tmpfs "$private_dir")
  fi
done

run_sandboxed() {
  bwrap \
    --ro-bind / / \
    --dev /dev \
    --proc /proc \
    --tmpfs /tmp \
    --tmpfs /home \
    --ro-bind "$REPO" "$REPO" \
    "${HIDE_ARGS[@]}" \
    --ro-bind "$SCRIPT_DIR" /tmp/scripts \
    --bind "$SANDBOX_HOME" /home/user \
    --bind "$STAGE_OUT" /tmp/out \
    --unshare-net \
    --die-with-parent \
    --setenv HOME /home/user \
    --setenv PYTHONDONTWRITEBYTECODE 1 \
    --setenv HF_HOME "$REPO/HF" \
    --setenv HF_HUB_OFFLINE 1 \
    --setenv SHOTSEARCH_REPO "$REPO" \
    --setenv SHOTSEARCH_MODEL "$MODEL" \
    --setenv SHOTSEARCH_THEME "$THEME" \
    --setenv KITTY_BIN "$KITTY_BIN" \
    --unsetenv XDG_CONFIG_HOME \
    --unsetenv XDG_DATA_HOME \
    --unsetenv XDG_CACHE_HOME \
    --unsetenv XDG_STATE_HOME \
    --unsetenv SHOTSEARCH_DB \
    --unsetenv SHOTSEARCH_PROFILE \
    --unsetenv WAYLAND_DISPLAY \
    --unsetenv DISPLAY \
    --unsetenv SWAYSOCK \
    --unsetenv I3SOCK \
    --unsetenv QT_QPA_PLATFORM \
    --chdir /home/user \
    "$@"
}

echo "[1/5] Indexing $COPIED sample images under sandboxed /home/user ($MODEL)..."
run_sandboxed bash -euo pipefail -c '
R="$SHOTSEARCH_REPO/.venv/bin/shotsearch"
"$R" categories --init >/dev/null
"$R" config --init >/dev/null
"$SHOTSEARCH_REPO/.venv/bin/python" - <<PY
import json, os, pathlib
p = pathlib.Path.home() / ".config/shotsearch/config.json"
c = json.loads(p.read_text())
c["embedding_model"] = os.environ["SHOTSEARCH_MODEL"]
p.write_text(json.dumps(c, indent=2))
PY
"$R" index ~/Pictures/Screenshots >/dev/null
"$R" config | grep -E "index|embedding model" || true
'

echo "[2/5] Capturing GUI screenshots (gui-search.png, gui-text.png; theme=$THEME)..."
run_sandboxed /tmp/scripts/sway_run.sh 1200x760 1 \
  timeout -s KILL 300 "$REPO/.venv/bin/python" /tmp/scripts/gui_shot.py /tmp/out

echo "[3/5] Capturing TUI screenshots (tui-search.png, tui-detail.png)..."
run_sandboxed /tmp/scripts/sway_run.sh 1200x760 1 /tmp/scripts/kitty_shots.sh tui
run_sandboxed /tmp/scripts/sway_run.sh 1200x760 1 /tmp/scripts/kitty_shots.sh tui detail "nix install"

echo "[4/5] Capturing and cropping CLI screenshot (cli-search.png)..."
run_sandboxed /tmp/scripts/sway_run.sh 1000x330 1 /tmp/scripts/kitty_shots.sh cli
run_sandboxed "$REPO/.venv/bin/python" -c '
from PIL import Image
p = "/tmp/out/cli-search.png"
im = Image.open(p)
im.crop((0, 0, im.width, 212)).save(p)
'

echo "[5/5] Optimizing and validating the 5 PNGs..."
PNG_PATHS=()
for name in "${EXPECTED_PNGS[@]}"; do
  p="$STAGE_OUT/$name"
  [[ -f "$p" && -s "$p" ]] || die "expected screenshot was not generated: $name"
  # Verify PNG magic bytes (89 50 4E 47 0D 0A 1A 0A).
  magic="$(od -An -tx1 -N8 "$p" | tr -d ' \n')"
  [[ "$magic" == "89504e470d0a1a0a" ]] || die "invalid PNG header in $name (got $magic)"
  PNG_PATHS+=("$p")
done

oxipng -o 4 --strip safe -q -- "${PNG_PATHS[@]}"

for name in "${EXPECTED_PNGS[@]}"; do
  install -m 0644 -- "$STAGE_OUT/$name" "$OUT_DIR/$name"
done

echo "Done. Wrote 5 screenshots to $OUT_DIR:"
ls -lh -- "${EXPECTED_PNGS[@]/#/$OUT_DIR/}"
