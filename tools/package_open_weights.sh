#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dist/Go-Board-Fellow-NN-open-weights.zip}"
OUT="$(mkdir -p "$(dirname "$OUT")" && cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"

for f in \
  "$ROOT/models/state-9/best.pt" \
  "$ROOT/models/state-13/best.pt" \
  "$ROOT/models/state-19/best.pt" \
  "$ROOT/models/grid-19.34.3/best.pt"; do
  [[ -s "$f" ]] || { echo "Missing checkpoint: $f" >&2; echo "Install all four checkpoints with tools/install_checkpoints.sh first." >&2; exit 1; }
done

"$ROOT/tools/build_browser_models.sh"
python_bin="${PYTHON:-python3}"
"$python_bin" - "$ROOT" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for p in sorted((root / "site-browser" / "models").glob("*.onnx")):
    if not p.is_file() or p.stat().st_size == 0:
        raise SystemExit(f"Missing or empty ONNX export: {p}")
manifest = json.loads((root / "site-browser" / "models" / "manifest.json").read_text())
if manifest.get("weights_license") != "GPL-3.0-or-later":
    raise SystemExit("ONNX manifest does not declare GPL-3.0-or-later weights")
PY

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/Go-Board-Fellow-NN-weights/pytorch" "$stage/Go-Board-Fellow-NN-weights/onnx"
cp "$ROOT/LICENSE" "$ROOT/COPYRIGHT.md" "$ROOT/THIRD-PARTY-NOTICES.md" "$stage/Go-Board-Fellow-NN-weights/"
cp "$ROOT/models/state-9/best.pt" "$stage/Go-Board-Fellow-NN-weights/pytorch/state-9-best.pt"
cp "$ROOT/models/state-13/best.pt" "$stage/Go-Board-Fellow-NN-weights/pytorch/state-13-best.pt"
cp "$ROOT/models/state-19/best.pt" "$stage/Go-Board-Fellow-NN-weights/pytorch/state-19-best.pt"
cp "$ROOT/models/grid-19.34.3/best.pt" "$stage/Go-Board-Fellow-NN-weights/pytorch/grid-19.34.3-best.pt"
cp "$ROOT/site-browser/models/"*.onnx "$ROOT/site-browser/models/manifest.json" "$ROOT/site-browser/models/LICENSE" "$stage/Go-Board-Fellow-NN-weights/onnx/"
weights_license_notice=""
for candidate in \
  "$ROOT/site-browser/models/WEIGHTS-LICENCE.md" \
  "$ROOT/site-browser/models/WEIGHTS-LICENSE.md"; do
  if [[ -f "$candidate" ]]; then
    weights_license_notice="$candidate"
    break
  fi
done
[[ -n "$weights_license_notice" ]] || { echo "Missing WEIGHTS-LICENSE.md or WEIGHTS-LICENCE.md" >&2; exit 1; }
cp "$weights_license_notice" "$stage/Go-Board-Fellow-NN-weights/onnx/"
cat > "$stage/Go-Board-Fellow-NN-weights/README.md" <<'MD'
# Go-Board-Fellow-NN open model weights

Copyright (C) 2026 Svetlin Tassev. The four PyTorch checkpoints and their ONNX exports are distributed under GNU GPL version 3 or any later version (GPL-3.0-or-later). See `LICENSE` and `COPYRIGHT.md`.

`pytorch/` contains the trained 9×9, 13×13 and 19×19 state classifiers and the shared 19.34.3 grid detector. `onnx/` contains the equivalent browser-exported networks and `manifest.json` with architecture metadata and SHA-256 values. The ONNX manifest declares the same model-weight license.

ONNX Runtime Web is a separate third-party runtime under its upstream MIT License and is not included in this weight package.
MD
(
  cd "$stage/Go-Board-Fellow-NN-weights"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
(cd "$stage" && zip -X -qr "$OUT" Go-Board-Fellow-NN-weights)
echo "Created GPL-3.0-or-later PyTorch + ONNX weight package: $OUT"
echo "SHA-256: $(sha256sum "$OUT" | awk '{print $1}')"
