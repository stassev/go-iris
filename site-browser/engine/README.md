<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Browser KataGo engine assets

This is maintained source documentation. `tools/build_browser_katago.sh` must not overwrite it; generated build facts and checksums are recorded in `engine-assets.json` and `SOURCE-COMMIT.txt`.

The source release intentionally does not include generated WASM binaries or the downloaded network. **No manual network download or file placement is required.** Run this from the repository root on a supported build machine:

```bash
sudo pacman -S --needed git python nodejs eigen base-devel cmake ninja
./tools/setup_browser_katago.sh
```

The setup script installs/updates Emscripten SDK 6.0.13, downloads the official g170e 10-block network, verifies its exact byte count, SHA-256 and gzip CRC, stages it under the filename expected by the upstream build, compiles both the evaluator and the threaded full-search worker, and installs the generated worker/JS/WASM/network plus a checksummed manifest here. The engine manifest records the `ownershipApiVersion: tree-direct-nn-v2` contract: both tree-averaged search ownership and the direct `kgeEvalSeqKata` neural owner head are required. The build fails if the pinned upstream C++/worker ownership ABI drifts, and the compiled runtime smoke test exercises the direct owner output buffer.

Do not publish this folder until `engine-assets.json`, `kata-worker.js`, `kataeval-mt.js`, `kataeval-mt.wasm`, `model-b10c128.txt.gz`, and the license/provenance files exist and `tools/verify_browser_katago.py` passes. The build invokes that verifier and an HTTP deployment/header smoke test automatically.
