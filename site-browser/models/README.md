<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Browser ONNX models

The four browser model exports are included in this repository:

- `grid-19.34.3.onnx` — shared grid detector for all supported board sizes.
- `state-9.onnx` — 9×9 stone-state classifier.
- `state-13.onnx` — 13×13 stone-state classifier.
- `state-19.onnx` — 19×19 stone-state classifier.
- `manifest.json` — architecture, input metadata, checksums and model license identifiers.

The application loads these models locally through ONNX Runtime Web. Their input preprocessing is declared in the manifest. RGB previews, debug images and geometric scoring remain in RGB; a Lab-trained checkpoint receives a separate normalized CIELAB tensor.

To regenerate the exports after training replacement PyTorch checkpoints, run `./tools/build_browser_models.sh` from the repository root. The script validates the checkpoints, exports the models, compares PyTorch and ONNX outputs, and writes the manifest and hashes.

The model weights produced by this project are Copyright (C) 2026 Svetlin Tassev and licensed under GPL-3.0-or-later. Keep `LICENSE`, `WEIGHTS-LICENSE.md` and the manifest with the ONNX files. ONNX Runtime Web is a separate third-party component under MIT; its files and license are in `../vendor/onnxruntime-web/`.
