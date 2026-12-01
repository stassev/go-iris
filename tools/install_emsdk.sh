#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# Install/activate Emscripten SDK for the KataGo browser build.
set -Eeuo pipefail
GO_BOARD_FELLOW_EMSDK_ROOT="${EMSDK_INSTALL_ROOT:-${EMSDK_DIR:-$HOME/emsdk}}"
export EMSDK_INSTALL_ROOT="$GO_BOARD_FELLOW_EMSDK_ROOT"
EMSDK_VERSION="${EMSDK_VERSION:-6.0.13}"

fail() { echo "[emsdk] ERROR: $*" >&2; exit 2; }
command -v git >/dev/null 2>&1 || fail "git is required (install it with your system package manager)."
command -v python3 >/dev/null 2>&1 || fail "python3 is required to check the Emscripten version."

if [[ ! -f "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk" ]]; then
  if [[ -e "$GO_BOARD_FELLOW_EMSDK_ROOT" ]]; then fail "$GO_BOARD_FELLOW_EMSDK_ROOT exists but is not an Emscripten SDK checkout; set EMSDK_DIR to a different path."; fi
  echo "[emsdk] Cloning https://github.com/emscripten-core/emsdk.git into $GO_BOARD_FELLOW_EMSDK_ROOT"
  git clone --depth 1 https://github.com/emscripten-core/emsdk.git "$GO_BOARD_FELLOW_EMSDK_ROOT"
else
  echo "[emsdk] Updating existing SDK manager checkout (fast-forward only)."
  git -C "$GO_BOARD_FELLOW_EMSDK_ROOT" pull --ff-only
fi

(
  cd "$GO_BOARD_FELLOW_EMSDK_ROOT"
  echo "[emsdk] Installing SDK version: $EMSDK_VERSION"
  ./emsdk install "$EMSDK_VERSION"
  echo "[emsdk] Activating SDK version: $EMSDK_VERSION"
  ./emsdk activate "$EMSDK_VERSION"
)
# shellcheck disable=SC1090
source "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" >/dev/null
command -v emcc >/dev/null 2>&1 || fail "emcc not found after SDK activation."
EMCC_OUTPUT="$(emcc --version)"
EMCC_VERSION="${EMCC_OUTPUT%%$'\n'*}"
MAJOR="$(python3 - "$EMCC_VERSION" <<'PY'
import re,sys
m=re.search(r"(?:emcc|Emscripten)[^0-9]*([0-9]+)\.",sys.argv[1],re.I)
print(m.group(1) if m else "0")
PY
)"
(( MAJOR >= 6 )) || fail "KataGo WebGPU needs Emscripten 6 or newer; detected: $EMCC_VERSION"
echo "[emsdk] Ready: $EMCC_VERSION"
echo "[emsdk] To use in another shell: source '$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh'"
