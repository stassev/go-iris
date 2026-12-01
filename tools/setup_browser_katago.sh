#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# One-command setup: install/activate emsdk, build both KataGo WASM targets,
# download/verify both networks, install deployable assets, and verify the result.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Keep author-maintained browser weight-license notices unchanged across this workflow.
# shellcheck source=tools/preserve_site_browser_weights_licence.sh
source "$ROOT/tools/preserve_site_browser_weights_licence.sh"
GO_BOARD_FELLOW_EMSDK_ROOT="${EMSDK_INSTALL_ROOT:-${EMSDK_DIR:-$HOME/emsdk}}"
# Keep the expected version in a project-private variable: emsdk_env.sh intentionally
# unsets EMSDK_VERSION (and EMSDK_INSTALL_ROOT) when it activates the SDK.
GO_BOARD_FELLOW_EXPECTED_EMSDK_VERSION="${EMSDK_VERSION:-6.0.13}"
export EMSDK_INSTALL_ROOT="$GO_BOARD_FELLOW_EMSDK_ROOT"
export EMSDK_VERSION="$GO_BOARD_FELLOW_EXPECTED_EMSDK_VERSION"
LOG_DIR="$ROOT/build-logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/setup-browser-katago-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG_FILE") 2>&1
CURRENT_STAGE="startup"

on_error() {
  rc=$?
  echo "[setup] ERROR: stage '$CURRENT_STAGE' failed with exit code $rc." >&2
  echo "[setup] Full setup log: $LOG_FILE" >&2
  if [[ "$CURRENT_STAGE" == "building and testing Browser KataGo" ]]; then
    echo "[setup] If the engine build failed during validation, the previous installed WASM assets were intentionally preserved. Standard KataGo can continue when the installed runtime satisfies the standard API checks; Human SL needs the newer dual-evaluator runtime until setup succeeds." >&2
    echo "[setup] Model downloads use resumable HTTP Range requests and a pinned Hugging Face fallback." >&2
    echo "[setup] Rerun this same command to resume any retained .part file; do not delete site-browser/engine/.model-*.part files." >&2
    echo "[setup] To allow slower links, try: KATAGO_MODEL_TIMEOUT=240 KATAGO_MODEL_RETRIES=8 KATAGO_HUMAN_MODEL_TIMEOUT=240 KATAGO_HUMAN_MODEL_RETRIES=8 ./tools/setup_browser_katago.sh" >&2
  fi
  echo "[setup] If emsdk completed, you can bypass the bootstrap and run:" >&2
  echo "        EMSDK_INSTALL_ROOT='$GO_BOARD_FELLOW_EMSDK_ROOT' DEBUG=1 bash '$ROOT/tools/build_browser_katago.sh'" >&2
  exit "$rc"
}
trap on_error ERR

if [[ "${DEBUG:-0}" == "1" ]]; then
  export PS4='+ [${BASH_SOURCE##*/}:${LINENO}] '
  set -x
fi

printf '\n=== Go-Board-Fellow-NN Browser KataGo setup ===\n'
echo "[setup] Project root: $ROOT"
echo "[setup] Emscripten SDK: $GO_BOARD_FELLOW_EMSDK_ROOT"
echo "[setup] Setup log: $LOG_FILE"
echo "[setup] This command will continue beyond Emscripten installation and run the full build."

CURRENT_STAGE="installing Emscripten SDK"
echo "[setup] 1/4: installing/activating Emscripten SDK…"
bash "$ROOT/tools/install_emsdk.sh"

CURRENT_STAGE="activating Emscripten in the setup shell"
[[ -s "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" ]] || { echo "[setup] ERROR: emsdk_env.sh missing after installation: $GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" >&2; exit 2; }
# The installer is a child process, so its PATH changes do not propagate here.
# Re-source the environment explicitly before starting the compiler process.
# shellcheck disable=SC1090
source "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" >/dev/null
command -v emcc >/dev/null 2>&1 || { echo "[setup] ERROR: emcc is still unavailable after sourcing emsdk_env.sh" >&2; exit 2; }
EMCC_OUTPUT="$(emcc --version)"
EMCC_VERSION="${EMCC_OUTPUT%%$'\n'*}"
if [[ "$EMCC_VERSION" =~ ([0-9]+)\. ]]; then
  EMCC_MAJOR="${BASH_REMATCH[1]}"
else
  echo "[setup] ERROR: could not parse Emscripten version: $EMCC_VERSION" >&2
  exit 2
fi
(( EMCC_MAJOR >= 6 )) || { echo "[setup] ERROR: Emscripten 6+ required; detected: $EMCC_VERSION" >&2; exit 2; }
if [[ ! "$EMCC_VERSION" =~ (^|[^0-9])${GO_BOARD_FELLOW_EXPECTED_EMSDK_VERSION//./\.}([^0-9]|$) ]]; then
  echo "[setup] ERROR: this release is validated with Emscripten $GO_BOARD_FELLOW_EXPECTED_EMSDK_VERSION; detected: $EMCC_VERSION. Set EMSDK_VERSION explicitly only after validating another SDK." >&2
  exit 2
fi
echo "[setup] Emscripten ready: $EMCC_VERSION"
echo "[setup] emcc path: $(command -v emcc)"

CURRENT_STAGE="building and testing Browser KataGo"
echo "[setup] 2/4: handing off to full KataGo builder (downloads models, fetches upstream, compiles MT=0 and MT=1, tests)…"
EMSDK_INSTALL_ROOT="$GO_BOARD_FELLOW_EMSDK_ROOT" EMSDK_VERSION="$GO_BOARD_FELLOW_EXPECTED_EMSDK_VERSION" bash "$ROOT/tools/build_browser_katago.sh" "$@"
echo "[setup] Builder returned successfully. Checking installed output files…"

CURRENT_STAGE="checking generated Browser KataGo outputs"
ENGINE_DIR="$ROOT/site-browser/engine"
for file in \
  engine-assets.json \
  kata-worker.js \
  kataeval-mt.js \
  kataeval-mt.wasm \
  model-b10c128.txt.gz \
  b18c384nbt-humanv0.bin.gz \
  SOURCE-COMMIT.txt \
  UPSTREAM-LICENSE.txt \
  NETWORK-LICENSE-CC0.txt \
  HUMAN-SL-NETWORK-LICENSE.txt; do
  if [[ ! -s "$ENGINE_DIR/$file" ]]; then
    echo "[setup] ERROR: builder returned but required output is missing/empty: $ENGINE_DIR/$file" >&2
    echo "[setup] This is not a completed installation. Inspect the latest build log in $LOG_DIR." >&2
    exit 2
  fi
  echo "[setup] OK $file ($(stat -c '%s bytes' "$ENGINE_DIR/$file" 2>/dev/null || wc -c < "$ENGINE_DIR/$file"))"
done

CURRENT_STAGE="checking the separate play site"
[[ -s "$ROOT/site-play/engine/engine-assets.json" ]] || { echo "[setup] ERROR: separate play-site engine assets were not installed." >&2; exit 2; }
echo "[setup] OK separate play site engine assets installed."

CURRENT_STAGE="finalizing verified build"
echo "[setup] 3/4: builder already completed manifest/hash/gzip/license/HTTP verification; confirming setup handoff and installed assets…"
echo "[setup] 4/4: complete. Browser KataGo assets are installed; the builder verification passed."
echo "[setup] Site directory: $ROOT/site-browser"
echo "[setup] Serve locally: python3 tools/serve_browser_site.py --port 8765"
echo "[setup] Smoke page: http://127.0.0.1:8765/katago-smoke.html?cpu=1"
echo "[setup] Separate play site: python3 tools/serve_play_site.py --port 8766"
echo "[setup] Play URL: http://127.0.0.1:8766/"
echo "[setup] Setup log: $LOG_FILE"
