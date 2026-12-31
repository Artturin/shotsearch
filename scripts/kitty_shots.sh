#!/usr/bin/env bash
# Inside sway_run.sh (within bwrap): drive kitty via remote control and capture TUI/CLI shots with grim.
set -euo pipefail

MODE="${1:-}"
SUBMODE="${2:-}"
QUERY="${3:-a cat}"

X="$XDG_RUNTIME_DIR"
LDP="${LD_LIBRARY_PATH:-}"
KITTY="${KITTY_BIN:-$(command -v kitty)}"
VENV_BIN="$SHOTSEARCH_REPO/.venv/bin"
KPID=""
KITTY_LOG="/tmp/kitty-${MODE}.log"

stop_kitty() {
  if [[ -n "$KPID" ]]; then
    kill "$KPID" 2>/dev/null || true
    wait "$KPID" 2>/dev/null || true
    KPID=""
  fi
  rm -f -- "$X/kitty.sock"
}
trap stop_kitty EXIT

start_kitty() {
  local inner_script="$1"
  env -u LD_LIBRARY_PATH LIBGL_ALWAYS_SOFTWARE=1 "$KITTY" \
    --config NONE \
    -o allow_remote_control=yes \
    -o font_size=12 \
    -o remember_window_size=no \
    -o window_padding_width=6 \
    -o enable_audio_bell=no \
    --listen-on "unix:$X/kitty.sock" \
    --class shots \
    bash "$inner_script" > "$KITTY_LOG" 2>&1 &
  KPID=$!
  for _ in $(seq 30); do
    [[ -S "$X/kitty.sock" ]] && break
    sleep 0.2
  done
  if [[ ! -S "$X/kitty.sock" ]]; then
    echo "kitty_shots.sh: kitty socket did not appear" >&2
    cat "$KITTY_LOG" >&2 || true
    exit 1
  fi
  sleep 1
}

K() {
  env -u LD_LIBRARY_PATH "$KITTY" @ --to "unix:$X/kitty.sock" "$@"
}

case "$MODE" in
  tui)
    INNER="/tmp/in-kitty-tui.sh"
    cat > "$INNER" <<IN
export LD_LIBRARY_PATH="$LDP"
exec "$VENV_BIN/shotsearch" tui
IN
    start_kitty "$INNER"
    sleep 2
    K send-text "${QUERY}"$'\r'
    sleep 25
    if [[ "$SUBMODE" == "detail" ]]; then
      K send-key enter
      sleep 3
      grim /tmp/out/tui-detail.png
    else
      grim /tmp/out/tui-search.png
    fi
    K send-key escape
    sleep 1
    K send-text 'q'
    sleep 1
    ;;
  cli)
    INNER="/tmp/in-kitty-cli.sh"
    cat > "$INNER" <<IN
export LD_LIBRARY_PATH="$LDP"
export PS1='\$ '
export PATH="$VENV_BIN:\$PATH"
cd ~
exec bash --norc --noprofile -i
IN
    start_kitty "$INNER"
    K send-text $'clear\r'
    sleep 1
    K send-text $'shotsearch search "cat sleeping on a bed" -k 3\r'
    sleep 25
    K send-text $'shotsearch search -t slurp\r'
    sleep 4
    grim /tmp/out/cli-search.png
    ;;
  *)
    echo "kitty_shots.sh: unknown mode '$MODE' (expected 'tui' or 'cli')" >&2
    exit 1
    ;;
esac
