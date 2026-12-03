<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Trained PyTorch checkpoints

This directory contains the four trained PyTorch checkpoints used by Python inference and by the browser ONNX exporter:

```text
models/
  state-9/best.pt
  state-13/best.pt
  state-19/best.pt
  grid-19.34.3/best.pt
```

The three stone-state classifiers are board-size-specific. The shared 19.34.3 grid detector serves all supported board sizes. These checkpoints are included in this repository and are licensed under GPL-3.0-or-later; see `LICENSE` and `WEIGHTS-LICENSE.md`.

To train replacement models, follow [the training guide](../training/README.md). When training finishes, use the active checkpoint paths rather than guessing which run directory contains the current model:

```bash
python tools/show_training_paths.py
./tools/install_checkpoints.sh \
  "$(python tools/show_training_paths.py --key state_9_checkpoint)" \
  "$(python tools/show_training_paths.py --key state_13_checkpoint)" \
  "$(python tools/show_training_paths.py --key state_19_checkpoint)" \
  "$(python tools/show_training_paths.py --key grid_checkpoint)"
python tools/verify_checkpoints.py
```

To regenerate the browser ONNX exports, install the optional export dependencies and run:

```bash
python -m pip install -r requirements-browser-export.txt
PYTHON="$PWD/.venv/bin/python" ./tools/build_browser_models.sh
```

This writes the four ONNX files and `manifest.json` under `site-browser/models/`. The browser does not load these PyTorch `.pt` files directly. The ONNX exports and matching manifest are included in this repository as well.

When distributing trained checkpoints or ONNX exports, include the applicable `LICENSE`, `COPYRIGHT.md`, `WEIGHTS-LICENSE.md` or `WEIGHTS-LICENCE.md`, manifest and checksums. `tools/package_open_weights.sh` creates a combined PyTorch-plus-ONNX weights archive.
