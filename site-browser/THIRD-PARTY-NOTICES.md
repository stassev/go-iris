<!-- Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later -->

# Third-party components and notices

The original Go-Board-Fellow-NN project is licensed under GPL-3.0-or-later. The notices below apply to external components and are not replaced by the project's GPL license.

## KataGo WebGPU browser engine

- Upstream project: <https://github.com/saigo-online/katago-webgpu>
- License: MIT (upstream `LICENSE` must be copied to `site-browser/engine/UPSTREAM-LICENSE.txt` by the build script).
- Build: `tools/build_browser_katago.sh` fetches upstream source and records the exact commit in `site-browser/engine/SOURCE-COMMIT.txt` and `engine-assets.json`.
- The upstream source is patched by `tools/patch_katago_webgpu.py` to accept explicit SGF root setup stones, validate move replay, reset its search tree when the initial position changes, and verify the downloaded network hash. The patch script is original project code under GPL-3.0-or-later; upstream engine code retains its MIT license.

The generated `.js`/`.wasm` files are upstream-derived build outputs. Do not add a GPL header to those generated files or remove the upstream license. This source package does not contain the compiled engine outputs.

## KataGo network weights

The build defaults to `g170e-b10c128-s1141046784-d204142634.txt.gz`, a 10-block/128-channel g170e-family network. The g170 network family is distributed under CC0 by its network publisher; preserve any provenance accompanying the exact weight file. The build requires a separately available model file and records its identifier and SHA-256 in the generated manifest. No equivalence to the model embedded in BadukAI is claimed because the weight hash was not verified.

## ONNX Runtime Web

- Project: <https://github.com/microsoft/onnxruntime>
- Documentation: <https://onnxruntime.ai/docs/get-started/with-javascript/web.html>
- License: MIT
- Runtime version configured by the browser application: 1.31.1

This repository includes the ONNX Runtime Web 1.31.1 files used by `site-browser/config.js` under `site-browser/vendor/onnxruntime-web/`: `ort.min.js` and the threaded JSEP `.mjs`/`.wasm` companion. The upstream MIT license is kept beside those files as `vendor/onnxruntime-web/LICENSE`. `tools/vendor_onnxruntime_web.sh` refreshes this minimal runtime set. These upstream files retain the MIT license; do not add a project GPL header to third-party runtime JavaScript, WASM, package metadata or license text.

## Online service integration

The browser contains a project-authored OGS OAuth/realtime client. It uses each visitor's own OGS authorization and communicates directly with OGS. The OGS service, terms, privacy policy, API and availability remain under OGS control. The project does not bundle OGS server software or assets.


## Python and browser dependencies

Python packages, ONNX tools, browser automation tools, Blender and system libraries are installed as dependencies; they are not copied into this repository unless a user explicitly vendors them. Each dependency retains its own license. Consult the license metadata supplied by the package distributor before redistributing a bundled dependency.

## Source project relationship

The visual Go-board recognition workflow is related to <https://github.com/stassev/Go-Board-Fellow>. Preserve notices present in source files or upstream components. This file is an attribution guide, not a replacement for upstream notices or license texts.
