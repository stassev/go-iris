#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# Print actionable status for an incomplete or misconfigured Browser KataGo build.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GO_BOARD_FELLOW_EMSDK_ROOT="${EMSDK_INSTALL_ROOT:-${EMSDK_DIR:-$HOME/emsdk}}"
ENGINE_DIR="$ROOT/site-browser/engine"

say() { printf '[diagnose] %s\n' "$*"; }
section() { printf '\n=== %s ===\n' "$*"; }

section 'Project'
say "Root: $ROOT"
say "Version: $(cat "$ROOT/VERSION" 2>/dev/null || echo unknown)"
say "Setup launcher SHA-256: $(sha256sum "$ROOT/tools/setup_browser_katago.sh" 2>/dev/null | awk '{print $1}' || echo unavailable)"
say "Build script SHA-256: $(sha256sum "$ROOT/tools/build_browser_katago.sh" 2>/dev/null | awk '{print $1}' || echo unavailable)"

section 'Toolchain'
say "EMSDK install root: $GO_BOARD_FELLOW_EMSDK_ROOT"
if [[ -s "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" ]]; then
  # shellcheck disable=SC1090
  source "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" >/dev/null 2>&1 || say 'WARNING: sourcing emsdk_env.sh failed'
else
  say 'MISSING emsdk_env.sh; run ./tools/setup_browser_katago.sh'
fi
for tool in emcc node git python3 cmake ninja; do
  if command -v "$tool" >/dev/null 2>&1; then
    case "$tool" in
      emcc) ver="$(emcc --version 2>&1 | sed -n '1p')" ;;
      node) ver="$(node --version 2>&1)" ;;
      *) ver="$(command -v "$tool")" ;;
    esac
    say "$tool: $ver"
  else
    say "$tool: MISSING"
  fi
done
[[ -d /usr/include/eigen3/Eigen ]] && say 'Eigen headers: present' || say 'Eigen headers: MISSING (/usr/include/eigen3/Eigen; install package eigen)'

section 'Generated engine assets'
for file in engine-assets.json kata-worker.js kataeval-mt.js kataeval-mt.wasm model-b10c128.txt.gz b18c384nbt-humanv0.bin.gz SOURCE-COMMIT.txt UPSTREAM-LICENSE.txt NETWORK-LICENSE-CC0.txt HUMAN-SL-NETWORK-LICENSE.txt; do
  if [[ -s "$ENGINE_DIR/$file" ]]; then
    say "OK $file ($(stat -c '%s bytes' "$ENGINE_DIR/$file" 2>/dev/null || wc -c < "$ENGINE_DIR/$file"))"
  else
    say "MISSING $ENGINE_DIR/$file"
  fi
done

section 'Recent logs'
for pattern in setup-browser-katago-*.log katago-wasm-*.log; do
  latest="$(find "$ROOT/build-logs" -maxdepth 1 -type f -name "$pattern" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n1 | cut -d' ' -f2-)"
  if [[ -n "$latest" ]]; then
    say "Latest $pattern: $latest"
    tail -n 24 "$latest" | sed 's/^/[diagnose] | /'
  else
    say "No log matching $pattern"
  fi
done

section 'Verification'
if [[ -s "$ENGINE_DIR/engine-assets.json" ]]; then
  python3 "$ROOT/tools/verify_browser_katago.py" --site "$ROOT/site-browser"
else
  say 'NOT INSTALLED: setup has not produced engine-assets.json. A source-only ZIP is not an installed engine.'
  say 'Run: DEBUG=1 bash tools/setup_browser_katago.sh'
  exit 2
fi
