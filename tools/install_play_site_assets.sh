#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# Install the locally built KataGo engine assets into site-play.
# The photo-site and Play-site game modules/adapters are intentionally separate:
# site-play/lib/go-game.mjs carries AGA SGF metadata (PL/XAD/XAF) that must not
# be overwritten by the photo-site version.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$ROOT/site-browser/engine"
TARGET="$ROOT/site-play/engine"
PLAY_KATAGO_MODULE="$ROOT/site-play/lib/browser-katago.mjs"
PLAY_GAME_MODULE="$ROOT/site-play/lib/go-game.mjs"
[[ -s "$SOURCE/engine-assets.json" ]] || { echo "[play-install] Missing $SOURCE/engine-assets.json. Build Browser KataGo first: ./tools/setup_browser_katago.sh" >&2; exit 2; }
for f in kata-worker.js kataeval-mt.js kataeval-mt.wasm model-b10c128.txt.gz b18c384nbt-humanv0.bin.gz; do
  [[ -s "$SOURCE/$f" ]] || { echo "[play-install] Required engine asset is missing: $SOURCE/$f" >&2; exit 2; }
done
# site-play/lib/browser-katago.mjs is a Play-specific adapter. It adds the
# ownership ABI/fallback, independent visit budgets, and GPU->CPU recovery used
# by play scoring and analysis. Never replace it with site-browser's photo-site
# adapter: that module has a smaller/different contract despite sharing a name.
[[ -s "$PLAY_GAME_MODULE" ]] || {
  echo "[play-install] Missing the dedicated Play-site game module: $PLAY_GAME_MODULE" >&2
  exit 2
}
grep -Fq 'if (props.PL?.[0] === "B" || props.PL?.[0] === "W") node.nextColor = props.PL[0];' "$PLAY_GAME_MODULE" || {
  echo "[play-install] Play-site SGF importer lacks move-level PL handling; refusing to replace it with the photo-site module." >&2
  exit 2
}
grep -Fq 'if (props.XAD?.includes("1")) node.agaDisputeResumed = true;' "$PLAY_GAME_MODULE" || {
  echo "[play-install] Play-site SGF importer lacks AGA dispute metadata handling (XAD); refusing to replace it." >&2
  exit 2
}
grep -Fq 'if (props.XAF?.includes("1")) node.agaGameFinalized = true;' "$PLAY_GAME_MODULE" || {
  echo "[play-install] Play-site SGF importer lacks AGA finalization metadata handling (XAF); refusing to replace it." >&2
  exit 2
}
[[ -s "$PLAY_KATAGO_MODULE" ]] || {
  echo "[play-install] Missing the dedicated Play-site adapter: $PLAY_KATAGO_MODULE" >&2
  echo "[play-install] Refusing to substitute site-browser/browser-katago.mjs; restore the Play-site module from this release." >&2
  exit 2
}
grep -Fq 'async evaluateOwnership(position)' "$PLAY_KATAGO_MODULE" || {
  echo "[play-install] The Play-site adapter lacks evaluateOwnership(); refusing to install an incompatible photo-site adapter." >&2
  exit 2
}
grep -Fq 'ownershipApiVersion !== "tree-direct-nn-v2"' "$PLAY_KATAGO_MODULE" || {
  echo "[play-install] The Play-site adapter lacks the required tree/direct ownership ABI checks." >&2
  exit 2
}
if command -v node >/dev/null 2>&1; then
  node --check "$PLAY_KATAGO_MODULE"
  node --check "$PLAY_GAME_MODULE"
fi
mkdir -p "$TARGET"
cp -a "$SOURCE/." "$TARGET/"
echo "[play-install] Verified engine assets installed in $ROOT/site-play; preserved its dedicated game module and BrowserKataGo adapter."
