#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${ONNXRUNTIME_WEB_VERSION:-1.31.1}"
DEST="$ROOT/site-browser/vendor/onnxruntime-web"
VENDOR_PARENT="$(dirname "$DEST")"
TMP="$(mktemp -d)"
STAGED="$VENDOR_PARENT/.onnxruntime-web.staging.$$"
BACKUP="$VENDOR_PARENT/.onnxruntime-web.backup.$$"

cleanup() {
  rm -rf "$TMP" "$STAGED"
  if [[ -e "$BACKUP" ]]; then
    if [[ ! -e "$DEST" ]]; then
      mv "$BACKUP" "$DEST"
    else
      rm -rf "$BACKUP"
    fi
  fi
}
trap cleanup EXIT

command -v npm >/dev/null 2>&1 || { echo "npm is required to vendor ONNX Runtime Web." >&2; exit 1; }
mkdir -p "$TMP/pack" "$TMP/unpacked" "$VENDOR_PARENT"
rm -rf "$STAGED" "$BACKUP"
mkdir -p "$STAGED"
(
  cd "$TMP/pack"
  npm pack "onnxruntime-web@${VERSION}" --silent >/dev/null
)
TARBALL="$(find "$TMP/pack" -maxdepth 1 -name 'onnxruntime-web-*.tgz' -print -quit)"
[[ -n "$TARBALL" ]] || { echo "npm pack did not produce the ONNX Runtime Web archive." >&2; exit 1; }
tar -xzf "$TARBALL" -C "$TMP/unpacked"
PACKAGE="$TMP/unpacked/package"

REQUIRED=(
  ort.min.js
  ort-wasm-simd-threaded.jsep.mjs
  ort-wasm-simd-threaded.jsep.wasm
)
for asset in "${REQUIRED[@]}"; do
  [[ -s "$PACKAGE/dist/$asset" ]] || {
    echo "ONNX Runtime Web ${VERSION} is missing required asset: $asset" >&2
    exit 1
  }
  install -m 0644 "$PACKAGE/dist/$asset" "$STAGED/$asset"
done
[[ -s "$PACKAGE/LICENSE" ]] || {
  echo "ONNX Runtime Web ${VERSION} is missing its upstream MIT LICENSE." >&2
  exit 1
}
install -m 0644 "$PACKAGE/LICENSE" "$STAGED/LICENSE"
for asset in "${REQUIRED[@]}" LICENSE; do
  [[ -s "$STAGED/$asset" ]] || {
    echo "Staged ONNX Runtime Web asset is missing or empty: $asset" >&2
    exit 1
  }
done

# Validate the complete runtime before replacing the existing directory.
# A failed download, unpack or validation leaves the current website assets intact.
if [[ -e "$DEST" ]]; then mv "$DEST" "$BACKUP"; fi
if ! mv "$STAGED" "$DEST"; then
  [[ ! -e "$BACKUP" ]] || mv "$BACKUP" "$DEST"
  echo "Could not install the staged ONNX Runtime Web directory." >&2
  exit 1
fi
rm -rf "$BACKUP"

python3 - "$ROOT/site-browser/config.js" <<'PYCONFIG'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
updates = {
    "ortScriptUrl": '"vendor/onnxruntime-web/ort.min.js"',
    "wasmBaseUrl": '"vendor/onnxruntime-web/"',
}
for key, value in updates.items():
    pattern = r"(^[ \t]*" + re.escape(key) + r"[ \t]*:[ \t]*)[^,\n]+(,?)"
    text, count = re.subn(
        pattern,
        lambda match: match.group(1) + value + (match.group(2) or ""),
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise SystemExit(f"Could not safely update {key} in {path}.")
path.write_text(text, encoding="utf-8")
PYCONFIG

echo "Configured site-browser/config.js to use the local ONNX Runtime Web files."
echo "Vendored ONNX Runtime Web ${VERSION} into: site-browser/vendor/onnxruntime-web/"
echo "Installed ort.min.js, the threaded JSEP WASM helper, and the upstream MIT LICENSE."
echo "Unused execution-provider bundles and source maps are not copied."
