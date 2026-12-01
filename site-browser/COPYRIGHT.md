<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Copyright and licensing scope

Copyright (C) 2026 Svetlin Tassev.

Unless a file carries a more specific third-party notice, original Go-Board-Fellow-NN source code, browser code, training code, tests, project documentation, project-created audio, and model weights produced by this project's training pipeline are licensed under the GNU General Public License, version 3 or (at your option) any later version (`GPL-3.0-or-later`). The complete GNU GPL version 3 license text is in `LICENSE`; the grant to use later GPL versions is stated here and in the per-file SPDX identifiers.

The GPL license applies to original project material, not to third-party dependencies merely because the project uses them. Third-party source, binaries, libraries, fonts, models, runtime assets and license texts retain their own copyright and license terms. Do not remove, replace or override those notices. See `THIRD-PARTY-NOTICES.md` and the license file distributed with each third-party component.

## Model weights

The author releases the trained Go-Board-Fellow-NN state-classifier and 19.34.3 grid-detector weights produced by this project under `GPL-3.0-or-later`, Copyright (C) 2026 Svetlin Tassev. When `.pt` checkpoints or their ONNX exports are distributed, include this license, the corresponding weight metadata/manifest and checksums. The model export script writes the license identifier and copyright metadata into `manifest.json`.

This repository includes the four trained PyTorch checkpoints under `models/` and the matching four browser ONNX exports under `site-browser/models/`. These project-produced model weights are Copyright (C) 2026 Svetlin Tassev and licensed under `GPL-3.0-or-later`. The compiled Browser KataGo engine and its upstream networks are generated/downloaded separately; their own licenses and provenance must remain with those files. `tools/package_open_weights.sh` creates a combined PyTorch-plus-ONNX weights archive.

## File notices

Original source, test and documentation files carry an SPDX license identifier and copyright header where the file format supports comments. Files that cannot contain comments (for example JSON fixtures, binary audio, checksum manifests, plain-text metadata and empty deployment marker files) are covered by this document, the applicable adjacent per-asset notice and the root license. Third-party license texts, including `LICENSE` itself, remain unmodified.
