#!/usr/bin/env bash
# Run a command inside a private headless sway instance (expected to run inside bwrap's tmpfs /tmp).
# Usage: sway_run.sh WIDTHxHEIGHT SCALE COMMAND [ARGS...]
set -euo pipefail

RES="$1"
SCALE="$2"
shift 2

X="$(mktemp -d /tmp/xr.XXXXXX)"
chmod 0700 "$X"
SWAY_CONF="$X/sway.conf"
SWAY_LOG="$X/sway.log"
SWAY_PID=""

cleanup() {
  if [[ -n "$SWAY_PID" ]]; then
    kill "$SWAY_PID" 2>/dev/null || true
    wait "$SWAY_PID" 2>/dev/null || true
  fi
  if [[ -n "$X" && "$X" == /tmp/xr.* ]]; then
    rm -rf -- "$X"
  fi
}
trap cleanup EXIT

export XDG_RUNTIME_DIR="$X"
export SWAYSOCK="$X/s.sock"
export WLR_BACKENDS=headless
export WLR_RENDERER=pixman
export WLR_LIBINPUT_NO_DEVICES=1
unset WAYLAND_DISPLAY DISPLAY I3SOCK QT_QPA_PLATFORM

printf 'output HEADLESS-1 resolution %s scale %s\ndefault_border none\nseat * hide_cursor 100\n' "$RES" "$SCALE" > "$SWAY_CONF"
sway -c "$SWAY_CONF" > "$SWAY_LOG" 2>&1 &
SWAY_PID=$!

SOCK=""
for _ in $(seq 50); do
  for cand in "$X"/wayland-*[0-9]; do
    if [[ -S "$cand" ]]; then
      SOCK="$(basename "$cand")"
      break 2
    fi
  done
  sleep 0.2
done

if [[ -z "$SOCK" ]]; then
  echo "sway_run.sh: headless sway failed to create a Wayland socket" >&2
  cat "$SWAY_LOG" >&2 || true
  exit 1
fi

export WAYLAND_DISPLAY="$SOCK"
"$@"
