#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# Launch Go Board Fellow with Chromium's local SODA Web Speech path disabled.
set -euo pipefail
umask 077

usage() {
  cat <<'USAGE'
Usage: launch_chromium_speech.sh [URL]

Launch Chromium with OnDeviceWebSpeech disabled, using a dedicated persistent
profile so an already-running normal Chromium session cannot swallow the flag.

Defaults:
  URL: http://127.0.0.1:8766/site-play/
  Profile: ${XDG_CONFIG_HOME:-$HOME/.config}/go-board-fellow/chromium-speech-profile

Environment overrides:
  CHROMIUM_BIN           Chromium executable (default: auto-detect)
  GBF_CHROMIUM_PROFILE   Dedicated profile directory
  GBF_URL                Default URL when no positional URL is supplied

This selects Chromium's online speech-recognition path on builds where the
OnDeviceWebSpeech feature controls the local SODA route. Speech audio is sent
to Google's recognition service. This is not an offline/private mode.

The profile is separate from your normal Chromium profile: cookies, permissions,
and site-local saved data are not shared with the normal profile. It persists
between launches of this helper.
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if (( $# > 1 )); then
  usage >&2
  exit 2
fi

url="${1:-${GBF_URL:-http://127.0.0.1:8766/site-play/}}"
case "$url" in
  http://*|https://*) ;;
  *) echo "[Go Board Fellow] URL must start with http:// or https://" >&2; exit 2 ;;
esac

chromium_bin="${CHROMIUM_BIN:-}"
if [[ -z "$chromium_bin" ]]; then
  for candidate in chromium chromium-browser google-chrome-stable google-chrome; do
    if command -v "$candidate" >/dev/null 2>&1; then
      chromium_bin="$(command -v "$candidate")"
      break
    fi
  done
fi
if [[ -z "$chromium_bin" || ! -x "$chromium_bin" ]]; then
  echo "[Go Board Fellow] Could not find an executable Chromium binary." >&2
  echo "Set CHROMIUM_BIN=/path/to/chromium and retry." >&2
  exit 127
fi

config_home="${XDG_CONFIG_HOME:-$HOME/.config}"
profile_dir="${GBF_CHROMIUM_PROFILE:-$config_home/go-board-fellow/chromium-speech-profile}"
mkdir -p "$profile_dir"
chmod 700 "$profile_dir"

printf '[Go Board Fellow] Chromium: %s\n' "$chromium_bin"
printf '[Go Board Fellow] Profile: %s\n' "$profile_dir"
printf '%s\n' '[Go Board Fellow] Note: this profile has separate cookies, permissions and saved site data.'
printf '[Go Board Fellow] URL: %s\n' "$url"
printf '%s\n' '[Go Board Fellow] OnDeviceWebSpeech disabled; online speech audio is sent to Google.'

exec "$chromium_bin" \
  --user-data-dir="$profile_dir" \
  --no-first-run \
  --no-default-browser-check \
  --disable-features=OnDeviceWebSpeech \
  "$url"
