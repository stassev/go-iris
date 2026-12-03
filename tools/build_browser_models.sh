#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Keep author-maintained browser weight-license notices unchanged across this workflow.
# shellcheck source=tools/preserve_site_browser_weights_licence.sh
source "$ROOT/tools/preserve_site_browser_weights_licence.sh"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
GRID="$ROOT/models/grid-19.34.3/best.pt"
STATE9="$ROOT/models/state-9/best.pt"
STATE13="$ROOT/models/state-13/best.pt"
STATE19="$ROOT/models/state-19/best.pt"
for model in "$GRID" "$STATE9" "$STATE13" "$STATE19"; do
  [[ -f "$model" ]] || { echo "Missing checkpoint: $model" >&2; echo "Install the four checkpoints with tools/install_checkpoints.sh first." >&2; exit 1; }
done
"$PYTHON" tools/verify_checkpoints.py
"$PYTHON" tools/export_checkpoints_onnx.py \
  --grid-checkpoint "$GRID" \
  --state-9 "$STATE9" \
  --state-13 "$STATE13" \
  --state-19 "$STATE19" \
  --out "$ROOT/site-browser/models"
"$PYTHON" tools/verify_onnx_browser_exports.py \
  --grid-checkpoint "$GRID" \
  --state-9 "$STATE9" \
  --state-13 "$STATE13" \
  --state-19 "$STATE19"
echo "Browser ONNX model files are ready in $ROOT/site-browser/models/"
echo "Upload site-browser/ (including its models/ folder) to your static host."
